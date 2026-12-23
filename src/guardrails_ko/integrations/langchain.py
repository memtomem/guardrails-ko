"""LangChain: guard a chain, or an agent through middleware."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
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


_TEXT_BLOCKS = ("text", "input_text", "output_text")
_MEDIA_BLOCKS = ("image", "image_url", "input_image", "audio", "input_audio", "video", "file", "input_file")


def _guard_content(content: Any, guard: KoreanGuard) -> Any:
    """Checked copy of incoming message content; raises :class:`BlockedError`.

    Media blocks stay in place unchecked. Every string in any other kind of
    block is checked, since it is unknown which of them the model will read.
    """
    if isinstance(content, str):
        return guard.validate(content).text
    blocks = list(content)
    at: list[int] = []
    texts: list[str] = []
    for i, block in enumerate(blocks):
        if isinstance(block, str):
            text = block
        elif block.get("type") in _TEXT_BLOCKS and isinstance(block.get("text"), str):
            text = block["text"]
        else:
            if block.get("type") not in _MEDIA_BLOCKS:
                blocks[i] = _guard_arguments(block, guard)
            continue
        at.append(i)
        texts.append(text)
    result, masked = guard.check_parts(texts)
    if result.blocked:
        raise BlockedError(result)
    for i, text in zip(at, masked, strict=True):
        blocks[i] = text if isinstance(blocks[i], str) else {**blocks[i], "text": text}
    return blocks


def _guard_arguments(value: Any, guard: KoreanGuard) -> Any:
    if isinstance(value, str):
        return guard.validate(value).text
    if isinstance(value, dict):
        return {k: _guard_arguments(v, guard) for k, v in value.items()}
    if isinstance(value, list):
        return [_guard_arguments(v, guard) for v in value]
    return value


#: Stands in for a message whose content was blocked.
BLOCKED = "[차단된 내용]"


def _reply_texts(message: AIMessage) -> list[str]:
    if isinstance(message.content, str):
        return [message.content]
    texts = [
        b if isinstance(b, str) else b.get("text") if b.get("type") in _TEXT_BLOCKS else None for b in message.content
    ]
    return [t for t in texts if isinstance(t, str)]


def guard_middleware(
    *,
    input_guard: KoreanGuard | None = None,
    output_guard: KoreanGuard | None = None,
    refusal: str = "죄송합니다. 요청하신 내용은 처리할 수 없습니다.",
) -> Any:
    """Middleware for ``langchain.agents.create_agent``.

    Checks user messages before each model call, tool results before they enter
    the agent's state, and replies with their tool-call arguments before those
    do. A blocked user message ends the run with ``refusal``; a blocked tool
    result is replaced by a notice and the agent carries on without it. Masking
    is one-way (``[전화번호]``), as the state must not depend on an outside vault.

    Replies are rebuilt from checked text and tool calls. Anything else a
    provider attaches, including reasoning blocks and their signatures, is
    dropped, so do not combine this with a model that must have them returned.

    ``stream_mode="messages"`` emits tokens straight from the model, unchecked.
    ``values`` begins with the user's own message as sent. Structured responses
    and tool results returned as ``Command`` are not checked on entry.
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
                    blocked, content = True, BLOCKED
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
                result, pieces = outgoing.check_parts(_reply_texts(message))
                if result.blocked:
                    raise BlockedError(result, "output")
                text = "".join(pieces)
                calls = [{**c, "args": _guard_arguments(c["args"], outgoing)} for c in message.tool_calls]
            except BlockedError:
                text, calls = refusal, []
            # Always a new message made of checked parts only. Provider fields,
            # malformed calls and reasoning can repeat what was just masked.
            return AIMessage(
                text, id=message.id, name=message.name, tool_calls=calls, usage_metadata=message.usage_metadata
            )

        def wrap_tool_call(self, request: Any, handler: Any) -> Any:
            return self._check_tool_result(handler(request))

        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            return self._check_tool_result(await handler(request))

        def _check_tool_result(self, message: Any) -> Any:
            # A Command is applied to the state as it is; before_model sees it.
            if not isinstance(message, ToolMessage):
                return message
            try:
                content = _guard_content(message.content, incoming)
            except BlockedError:
                content = BLOCKED
            return message.model_copy(update={"content": content, "artifact": None})

    return KoreanGuardMiddleware()
