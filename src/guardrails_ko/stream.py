"""Guarding a reply while it is still being generated."""

from __future__ import annotations

import time
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator, Mapping

from .guard import KoreanGuard
from .text import readable, skeleton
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

    ``result`` is set, and reported to the guard's ``on_result``, once: when the
    stream is closed or blocked. A blocked result has no text, although what
    came before the violation may already have been released.
    """

    def __init__(self, guard: KoreanGuard) -> None:
        if any(getattr(d, "mask_style", None) == "token" for d in guard.detectors):
            raise ValueError("mask_style='token' is for inputs; use 'label' or 'partial' when streaming")
        self.guard = guard
        self.incremental = all(d.streamable for d in guard.detectors)
        self.findings: list[Finding] = []
        self.result: Result | None = None
        self._out: list[str] = []
        self._elapsed = 0.0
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
        started = time.perf_counter()
        out, blocked = self._scan(final)
        self._elapsed += (time.perf_counter() - started) * 1000
        if blocked:
            result = Result(Action.BLOCK, "", (*self.findings, *blocked), elapsed_ms=self._elapsed)
            self._finish(result)
            raise BlockedError(result, "output")
        self._out.append(out)
        if final:
            action = max((f.action for f in self.findings), default=Action.ALLOW)
            self._finish(Result(action, "".join(self._out), tuple(self.findings), elapsed_ms=self._elapsed))
        return out

    def _finish(self, result: Result) -> None:
        self._closed = True
        self.result = result
        self.guard._report(result)

    def _scan(self, final: bool) -> tuple[str, list[Finding]]:
        """Text that became safe, or the new findings if one of them blocks."""
        text = self._text = self._text + "".join(self._new)
        self._new.clear()
        cut = len(text) if final else _space_before(text, _REACH)
        if cut <= self._released and not final:
            return "", []
        findings = self.guard.find(text)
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
        # A block counts once later text cannot undo it, as "9" undoes a number just
        # completed. Until then the text before it may go out, and it may not.
        broken = "DETECTOR_ERROR"
        if blocked := [
            f for f in findings if f.action is Action.BLOCK and (final or f.start < cut or f.type == broken)
        ]:
            settled = [f for f in findings if self._released <= f.start and (final or f.start < cut)]
            return "", sorted({*settled, *blocked}, key=lambda f: (f.start, f.end))
        if cut <= self._released and not final:
            return "", []
        start, self._released = self._released, cut
        # An empty finding right at the cut is left for the next scan to record.
        ready = [f for f in findings if start <= f.start and f.end <= cut and (final or f.start < cut)]
        self.findings += ready
        written = self.guard.replacements(text, ready)
        if written is None:
            return "", [Finding("guard", "DETECTOR_ERROR", 0, len(text), 1.0, "가림 처리 오류", Action.BLOCK)]
        out: list[str] = []
        for mask_start, mask_end, replacement in written[0]:
            out += (text[start:mask_start], replacement)
            start = mask_end
        return "".join(out) + text[start:cut], []


def _space_before(text: str, count: int) -> int:
    """Index of the last space with at least ``count`` letters after it, or -1.

    Letters are counted as detectors see them: Hangul fillers, archaic jamo and
    the like are letters to ``str.isalnum`` but vanish from one view or another.
    """
    view = readable(text)
    for i in range(len(view.text) - 1, -1, -1):
        c = view.text[i]
        if c.isalnum():
            count -= bool(skeleton(c, lax=False).text)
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
