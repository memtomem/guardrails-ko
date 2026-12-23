"""LangChain: guard a chain, or an agent through middleware."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig

from ..guard import KoreanGuard
from ..stream import StreamGuard, StreamRestorer
from ..types import BlockedError, Result


def _text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, BaseMessage):
        if isinstance(output.content, str):
            return output.content
        parts = [b if isinstance(b, str) else b.get("text", "") for b in output.content]
        return "".join(p for p in parts if isinstance(p, str))
    raise TypeError(f"cannot guard output of type {type(output).__name__}; end the chain with StrOutputParser()")


class GuardedRunnable(Runnable[str, str]):
    """Checks a string on its way into a runnable, and the reply on its way out.

    Values masked with ``mask_style="token"`` are restored after the reply has
    been checked. Raises :class:`~guardrails_ko.BlockedError`, or returns
    ``refusal`` if one is given. An ``output_guard`` that cannot work on partial
    text makes :meth:`stream` deliver the reply in one piece.
    """

    def __init__(
        self,
        inner: Runnable[Any, Any],
        *,
        input_guard: KoreanGuard | None = None,
        output_guard: KoreanGuard | None = None,
        refusal: str | None = None,
    ) -> None:
        self.inner = inner
        self.input_guard = input_guard or KoreanGuard.for_input()
        self.output_guard = output_guard or KoreanGuard.for_output()
        self.refusal = refusal

    def invoke(self, input: str, config: RunnableConfig | None = None, **kwargs: Any) -> str:
        try:
            checked = self.input_guard.validate(input)
            return self._finish(checked, self.inner.invoke(checked.text, config, **kwargs))
        except BlockedError as exc:
            return self._refuse(exc)

    async def ainvoke(self, input: str, config: RunnableConfig | None = None, **kwargs: Any) -> str:
        try:
            checked = await self.input_guard.acheck(input)
            if checked.blocked:
                raise BlockedError(checked)
            return self._finish(checked, await self.inner.ainvoke(checked.text, config, **kwargs))
        except BlockedError as exc:
            return self._refuse(exc)

    def stream(self, input: str, config: RunnableConfig | None = None, **kwargs: Any) -> Iterator[str]:
        try:
            checked = self.input_guard.validate(input)
            guard, restorer = StreamGuard(self.output_guard), StreamRestorer(checked.vault)
            for chunk in self.inner.stream(checked.text, config, **kwargs):
                if out := restorer.feed(guard.feed(_text(chunk))):
                    yield out
            if out := restorer.feed(guard.close()) + restorer.close():
                yield out
        except BlockedError as exc:
            yield self._refuse(exc)

    async def astream(self, input: str, config: RunnableConfig | None = None, **kwargs: Any) -> AsyncIterator[str]:
        try:
            checked = await self.input_guard.acheck(input)
            if checked.blocked:
                raise BlockedError(checked)
            guard, restorer = StreamGuard(self.output_guard), StreamRestorer(checked.vault)
            async for chunk in self.inner.astream(checked.text, config, **kwargs):
                if out := restorer.feed(guard.feed(_text(chunk))):
                    yield out
            if out := restorer.feed(guard.close()) + restorer.close():
                yield out
        except BlockedError as exc:
            yield self._refuse(exc)

    def _finish(self, checked: Result, output: Any) -> str:
        return checked.restore(self.output_guard.validate(_text(output), stage="output").text)

    def _refuse(self, exc: BlockedError) -> str:
        if self.refusal is None:
            raise exc
        return self.refusal


def _guard_content(content: Any, guard: KoreanGuard) -> Any:
    """Checked copy of message content; raises :class:`BlockedError`.

    Blocks that are not text, such as images, stay in place unchecked.
    """
    blocks: list[Any] = [content] if isinstance(content, str) else list(content)
    at: list[int] = []
    texts: list[str] = []
    for i, block in enumerate(blocks):
        text = block if isinstance(block, str) else block.get("text") if block.get("type") == "text" else None
        if isinstance(text, str):
            at.append(i)
            texts.append(text)
    result, masked = guard.check_parts(texts)
    if result.blocked:
        raise BlockedError(result)
    for i, text in zip(at, masked, strict=True):
        blocks[i] = text if isinstance(blocks[i], str) else {**blocks[i], "text": text}
    return blocks[0] if isinstance(content, str) else blocks


def _guard_arguments(value: Any, guard: KoreanGuard) -> Any:
    if isinstance(value, str):
        return guard.validate(value, stage="output").text
    if isinstance(value, dict):
        return {k: _guard_arguments(v, guard) for k, v in value.items()}
    if isinstance(value, list):
        return [_guard_arguments(v, guard) for v in value]
    return value


def guard_middleware(
    *,
    input_guard: KoreanGuard | None = None,
    output_guard: KoreanGuard | None = None,
    refusal: str = "죄송합니다. 요청하신 내용은 처리할 수 없습니다.",
) -> Any:
    """Middleware for ``langchain.agents.create_agent``.

    Before each model call it checks the messages that arrived since the last
    model turn. Tool results are included, because that is where indirect
    injection enters. After the call it checks the reply and the arguments of
    any tool calls. Masking is one-way here (``[전화번호]``): the agent's state
    must not depend on a vault that lives outside it.

    The reply is checked before it enters the agent's state, so the ``values``
    and ``updates`` streams carry checked messages. ``stream_mode="messages"``
    does not: it emits tokens straight from the model. Structured responses are
    not checked either.
    """
    from langchain.agents.middleware import AgentMiddleware, hook_config

    incoming = input_guard or KoreanGuard.for_input(mask_style="label")
    outgoing = output_guard or KoreanGuard.for_output()
    if any(getattr(d, "mask_style", None) == "token" for g in (incoming, outgoing) for d in g.detectors):
        raise ValueError("agent middleware cannot restore tokens; use mask_style='label' or 'partial'")

    class KoreanGuardMiddleware(AgentMiddleware):
        @hook_config(can_jump_to=["end"])
        def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
            fresh: list[BaseMessage] = []
            for message in reversed(state["messages"]):
                if isinstance(message, AIMessage):
                    break
                if message.type in ("human", "tool"):
                    fresh.append(message)
            changed: list[BaseMessage] = []
            blocked = False
            # Go through all of them even after a block: whatever stays in the
            # state is sent on the next turn.
            for message in reversed(fresh):
                try:
                    content = _guard_content(message.content, incoming)
                except BlockedError:
                    blocked, content = True, "[차단된 내용]"
                if content != message.content:
                    changed.append(message.model_copy(update={"content": content}))
            if blocked:
                return {"messages": [*changed, AIMessage(refusal)], "jump_to": "end"}
            return {"messages": changed} if changed else None

        # Wrapping the call, rather than hooking in after it, keeps the raw reply
        # out of the agent's state and so out of its update stream.
        def wrap_model_call(self, request: Any, handler: Any) -> Any:
            return self._checked(handler(request))

        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            return self._checked(await handler(request))

        def _checked(self, response: Any) -> Any:
            return replace(response, result=[self._check_reply(m) for m in response.result])

        def _check_reply(self, message: BaseMessage) -> BaseMessage:
            if not isinstance(message, AIMessage):
                return message
            try:
                content = _guard_content(message.content, outgoing)
                calls = [{**c, "args": _guard_arguments(c["args"], outgoing)} for c in message.tool_calls]
            except BlockedError:
                return AIMessage(refusal, id=message.id)
            if content == message.content and calls == message.tool_calls:
                return message
            # Build a new message: provider fields may still hold the originals.
            return AIMessage(content, id=message.id, tool_calls=calls, usage_metadata=message.usage_metadata)

    return KoreanGuardMiddleware()
