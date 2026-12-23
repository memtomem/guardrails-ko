"""LangChain: guard a chain, or an agent through middleware."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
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


#: Stands in for a message whose content was blocked.
BLOCKED = "[차단된 내용]"


def _checked_content(content: Any, guard: KoreanGuard) -> Any:
    """Content rebuilt from checked parts; raises :class:`BlockedError`.

    Text blocks keep their type and text and nothing else. Media blocks stay as
    they are, unchecked. In any other block every string is checked, since it is
    unknown which of them the model will read.
    """
    if isinstance(content, str):
        return guard.validate(content).text
    blocks = list(content)
    at: list[int] = []
    texts: list[str] = []
    for i, block in enumerate(blocks):
        if isinstance(block, str):
            at.append(i)
            texts.append(block)
        elif block.get("type") in _TEXT_BLOCKS and isinstance(block.get("text"), str):
            at.append(i)
            texts.append(block["text"])
        elif block.get("type") not in _MEDIA_BLOCKS:
            blocks[i] = _checked_value(block, guard)
    result, masked = guard.check_parts(texts)
    if result.blocked:
        raise BlockedError(result)
    for i, text in zip(at, masked, strict=True):
        blocks[i] = text if isinstance(blocks[i], str) else {"type": blocks[i]["type"], "text": text}
    return blocks


def _checked_value(value: Any, guard: KoreanGuard) -> Any:
    """Checked copy of JSON-like data, dictionary keys included."""
    if isinstance(value, str):
        return guard.validate(value).text
    if isinstance(value, dict):
        for key in value:
            # Masking keys could merge entries, so an unsafe key blocks instead.
            if isinstance(key, str) and (result := guard.check(key)).text != key:
                raise BlockedError(result)
        return {k: _checked_value(v, guard) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_checked_value(v, guard) for v in value]
    return value


def _safe_id(value: str | None, guard: KoreanGuard) -> str | None:
    """An identifier, hashed if it carries something the guard would hide.

    Hashing keeps a tool call and its result linked.
    """
    if not value or guard.check(value).text == value:
        return value
    return "id_" + hashlib.sha256(value.encode()).hexdigest()[:24]


def _reply_text(content: Any, guard: KoreanGuard) -> str:
    blocks = [content] if isinstance(content, str) else content
    texts = [b if isinstance(b, str) else b.get("text") if b.get("type") in _TEXT_BLOCKS else None for b in blocks]
    result, pieces = guard.check_parts([t for t in texts if isinstance(t, str)])
    if result.blocked:
        raise BlockedError(result, "output")
    return "".join(pieces)


def guard_middleware(
    *,
    input_guard: KoreanGuard | None = None,
    output_guard: KoreanGuard | None = None,
    refusal: str = "죄송합니다. 요청하신 내용은 처리할 수 없습니다.",
) -> Any:
    """Middleware for ``langchain.agents.create_agent``. Experimental.

    Checks the conversation before each model call, tool results before they
    enter the agent's state, and replies with their tool-call arguments before
    those do. A blocked user message ends the run with ``refusal``; a blocked
    tool result is replaced by a notice and the agent carries on without it.
    Masking is one-way (``[전화번호]``), as the state must not depend on an
    outside vault.

    Messages are rebuilt from checked content, tool calls and identifiers.
    Anything else is dropped: metadata, artifacts, annotations, reasoning blocks
    and their signatures. Do not combine this with a model that must have those
    returned. System messages and media blocks are left alone.

    ``stream_mode="messages"`` emits tokens straight from the model, unchecked.
    ``values`` begins with the user's own message as sent. Structured responses
    and tool results returned as ``Command`` are not checked on entry.
    """
    from langchain.agents.middleware import AgentMiddleware, hook_config

    incoming = input_guard or KoreanGuard.for_input(mask_style="label")
    outgoing = output_guard or KoreanGuard.for_output()
    if any(getattr(d, "mask_style", None) == "token" for g in (incoming, outgoing) for d in g.detectors):
        raise ValueError("agent middleware cannot restore tokens; use mask_style='label' or 'partial'")

    def name_of(message: BaseMessage) -> str | None:
        return message.name if message.name and incoming.check(message.name).text == message.name else None

    # Every message is built anew from checked parts and the few fields named
    # here. Copying one and correcting its content is not enough: metadata,
    # annotations, malformed calls and reasoning can all repeat what was hidden.

    def clean_reply(message: AIMessage, blocked: str) -> AIMessage:
        try:
            text = _reply_text(message.content, outgoing)
            calls = [
                {
                    "name": c["name"],
                    "args": _checked_value(c["args"], outgoing),
                    "id": _safe_id(c.get("id"), outgoing),
                    "type": "tool_call",
                }
                for c in message.tool_calls
            ]
        except BlockedError:
            text, calls = blocked, []
        return AIMessage(
            text, id=message.id, name=name_of(message), tool_calls=calls, usage_metadata=message.usage_metadata
        )

    def clean_tool_result(message: ToolMessage) -> ToolMessage:
        try:
            content = _checked_content(message.content, incoming)
        except BlockedError:
            content = BLOCKED
        return ToolMessage(
            content,
            id=message.id,
            name=name_of(message),
            tool_call_id=_safe_id(message.tool_call_id, outgoing) or "",
            status=message.status,
        )

    def fresh_id(message: BaseMessage) -> BaseMessage:
        """Only for messages new to the state: there an id may still change."""
        return message.model_copy(update={"id": _safe_id(message.id, outgoing)})

    class KoreanGuardMiddleware(AgentMiddleware):
        @hook_config(can_jump_to=["end"])
        def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
            # The whole history, not just what is new: the caller may have
            # supplied earlier turns that never went through this middleware.
            changed: list[BaseMessage] = []
            blocked = False
            for message in state["messages"]:
                clean: BaseMessage
                if isinstance(message, AIMessage):
                    clean = clean_reply(message, BLOCKED)
                elif isinstance(message, ToolMessage):
                    clean = clean_tool_result(message)
                elif isinstance(message, HumanMessage):
                    try:
                        content = _checked_content(message.content, incoming)
                    except BlockedError:
                        blocked, content = True, BLOCKED
                    clean = HumanMessage(content, id=message.id, name=name_of(message))
                else:
                    continue  # system messages are the developer's own
                if clean.model_dump() != message.model_dump():
                    changed.append(clean)
            if blocked:
                return {"messages": [*changed, AIMessage(refusal)], "jump_to": "end"}
            return {"messages": changed} if changed else None

        # Wrapping the calls, rather than hooking in after them, keeps raw
        # replies and results out of the agent's state and its update stream.
        def wrap_model_call(self, request: Any, handler: Any) -> Any:
            return self._checked(handler(request))

        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            return self._checked(await handler(request))

        def _checked(self, response: Any) -> Any:
            result = [fresh_id(clean_reply(m, refusal)) if isinstance(m, AIMessage) else m for m in response.result]
            return replace(response, result=result)

        def wrap_tool_call(self, request: Any, handler: Any) -> Any:
            return self._checked_result(handler(request))

        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            return self._checked_result(await handler(request))

        def _checked_result(self, message: Any) -> Any:
            # A Command is applied to the state as it is; before_model sees it.
            return fresh_id(clean_tool_result(message)) if isinstance(message, ToolMessage) else message

    return KoreanGuardMiddleware()
