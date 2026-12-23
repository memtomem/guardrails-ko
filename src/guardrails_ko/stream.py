"""Guarding a reply while it is still being generated."""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator, Mapping

from .guard import KoreanGuard
from .text import readable
from .types import Action, BlockedError, Finding, Result, restore

_REACH = 120  # letters and digits; see Detector.streamable


class StreamGuard:
    """Checks streamed text and releases only what later text cannot change.

    ``010-1234`` is harmless until ``-5678`` follows. So text is cut only at a
    space, only where no finding is open, and only once 120 more letters or
    digits have arrived, which is further than any streamable detector reaches.
    Symbols and invisible characters do not count, or padding could push a
    number out of reach. An unbroken run without spaces is held until it ends.

    Detectors that judge the text as a whole (injection, tone, language, length,
    and custom ones unless they set ``streamable``) make the guard hold
    everything until :meth:`close`.
    """

    def __init__(self, guard: KoreanGuard) -> None:
        if any(getattr(d, "mask_style", None) == "token" for d in guard.detectors):
            raise ValueError("mask_style='token' is for inputs; use 'label' or 'partial' when streaming")
        self.guard = guard
        self.incremental = all(d.streamable for d in guard.detectors)
        self.findings: list[Finding] = []
        self._text = ""
        self._new: list[str] = []
        self._length = 0
        self._released = 0
        self._next_scan = 0
        self._closed = False

    def feed(self, chunk: str) -> str:
        """Add text and return what is now safe to show."""
        if self._closed:
            raise RuntimeError("stream is closed")
        self._new.append(chunk)
        self._length += len(chunk)
        if self._length > self.guard.max_chars:
            return self.close()  # reports the violation
        if not self.incremental or self._length < self._next_scan:
            return ""
        # Every scan starts from the beginning. Re-reading only recent text would
        # be cheaper, but patterns consume text left to right, so starting midway
        # can pair the same characters differently. Scanning after each growth by
        # a fixed share keeps the total work proportional to the length.
        self._next_scan = self._length + max(24, self._length // 16)
        return self._advance(final=False)

    def close(self) -> str:
        """Check and return the remainder."""
        if self._closed:
            return ""
        self._closed = True
        return self._advance(final=True)

    def _advance(self, *, final: bool) -> str:
        text = self._text = self._text + "".join(self._new)
        self._new.clear()
        cut = len(text) if final else _space_before(text, _REACH)
        if cut <= self._released and not final:
            return ""
        findings = self.guard.find(text)
        if blocked := [f for f in findings if f.action is Action.BLOCK]:
            raise self._block(blocked)
        # Retreat to the start of the run of overlapping findings around the cut.
        run_start = run_end = -1
        for f in findings:  # sorted by start
            if f.start >= cut:
                break
            if f.start >= run_end:
                run_start = f.start
            run_end = max(run_end, f.end)
        if run_end > cut:
            cut = run_start
        if cut <= self._released:
            return ""
        start, self._released = self._released, cut
        ready = [f for f in findings if start <= f.start and f.end <= cut]
        self.findings += ready
        written = self.guard.replacements(text, ready)
        if written is None:
            raise self._block([Finding("guard", "DETECTOR_ERROR", 0, len(text), 1.0, "가림 처리 오류", Action.BLOCK)])
        out: list[str] = []
        for mask_start, mask_end, replacement in written[0]:
            out += (text[start:mask_start], replacement)
            start = mask_end
        return "".join(out) + text[start:cut]

    def _block(self, findings: list[Finding]) -> BlockedError:
        self._closed = True
        return BlockedError(Result(Action.BLOCK, "", tuple(findings)), "output")


def _space_before(text: str, count: int) -> int:
    """Index of the last space with at least ``count`` letters after it, or -1.

    Letters are counted as detectors see them: Hangul fillers and other invisible
    characters are letters to ``str.isalnum`` but vanish from the readable view.
    """
    view = readable(text)
    for i in range(len(view.text) - 1, -1, -1):
        c = view.text[i]
        if c.isalnum():
            count -= 1
        elif count <= 0 and c in " \n":
            return view.index[i]
    return -1


class StreamRestorer:
    """Replaces vault tokens in streamed text, even when split across chunks."""

    def __init__(self, vault: Mapping[str, str]) -> None:
        self._vault = dict(vault)
        self._longest = max(map(len, self._vault), default=0)
        self._pending = ""

    def feed(self, chunk: str) -> str:
        text = self._pending + chunk
        cut = text.rfind("<", max(0, len(text) - self._longest + 1)) if self._longest else -1
        if cut < 0 or ">" in text[cut:]:
            cut = len(text)
        self._pending = text[cut:]
        return restore(text[:cut], self._vault)

    def close(self) -> str:
        tail, self._pending = self._pending, ""
        return tail


def guard_stream(guard: KoreanGuard, chunks: Iterable[str]) -> Iterator[str]:
    """Yield safe text from ``chunks``; raises :class:`BlockedError` if blocked."""
    stream = StreamGuard(guard)
    for chunk in chunks:
        if safe := stream.feed(chunk):
            yield safe
    if safe := stream.close():
        yield safe


async def aguard_stream(guard: KoreanGuard, chunks: AsyncIterable[str]) -> AsyncIterator[str]:
    """Async form of :func:`guard_stream`."""
    stream = StreamGuard(guard)
    async for chunk in chunks:
        if safe := stream.feed(chunk):
            yield safe
    if safe := stream.close():
        yield safe
