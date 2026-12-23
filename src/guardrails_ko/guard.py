"""The guard: runs detectors and turns findings into one decision."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .detectors import PII, REGISTRY, Detector, Profanity, PromptInjection, Secrets
from .types import TOKEN, Action, BlockedError, Finding, Result, merge_overlaps, token_label

logger = logging.getLogger("guardrails_ko")


class KoreanGuard:
    """Checks text with a list of detectors.

    A detector that raises blocks the text: a guard that fails open is not a
    guard. Set ``on_error="allow"`` to trade that for availability.

    Args:
        detectors: Detectors to run, in order.
        max_chars: Longer text is blocked unexamined, which bounds the cost of
            one call.
        on_error: ``"block"`` or ``"allow"``.
        on_result: Called with each result, for metrics or audit logs. A stream
            is one result, reported when it ends.
    """

    def __init__(
        self,
        detectors: Iterable[Detector],
        *,
        max_chars: int = 200_000,
        on_error: str = "block",
        on_result: Callable[[Result], None] | None = None,
    ) -> None:
        self.detectors = tuple(detectors)
        names = [d.name for d in self.detectors]
        if len(set(names)) != len(names):
            raise ValueError("detector names must be unique; set `name` on the second instance")
        if on_error not in ("block", "allow"):
            raise ValueError("on_error must be 'block' or 'allow'")
        if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1:
            raise ValueError("max_chars must be a positive integer")
        self.max_chars = max_chars
        self.on_error = on_error
        self.on_result = on_result

    # -- construction --------------------------------------------------------

    @classmethod
    def for_input(cls, *, mask_style: str = "token", **kwargs: Any) -> KoreanGuard:
        """For user messages and retrieved documents on their way to a model."""
        return cls([PromptInjection(), PII(mask_style=mask_style), Secrets(), Profanity(action="warn")], **kwargs)

    @classmethod
    def for_output(cls, *, mask_style: str = "label", **kwargs: Any) -> KoreanGuard:
        """For model replies on their way to a user."""
        return cls([PII(mask_style=mask_style), Secrets(), Profanity()], **kwargs)

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | str | Path) -> KoreanGuard:
        """Build from a mapping, or from a ``.toml`` or ``.json`` file."""
        if not isinstance(config, Mapping):
            config = _read_config(Path(config))
        options = dict(config)
        sections = options.pop("detectors", None)
        if not isinstance(sections, Mapping) or not sections:
            raise ValueError("config needs a non-empty 'detectors' table")
        unknown = options.keys() - {"max_chars", "on_error"}
        if unknown:
            raise ValueError(f"unknown guard options: {', '.join(sorted(unknown))}")
        detectors = []
        for name, settings in sections.items():
            if name not in REGISTRY:
                raise ValueError(f"unknown detector {name!r}; available: {', '.join(REGISTRY)}")
            try:
                detectors.append(REGISTRY[name](**settings))
            except TypeError as exc:
                raise ValueError(f"bad settings for detector {name!r}: {exc}") from None
        return cls(detectors, **options)

    # -- checking ------------------------------------------------------------

    def check(self, text: str) -> Result:
        return self.check_parts([text])[0]

    def check_parts(self, parts: Sequence[str]) -> tuple[Result, list[str]]:
        """Check text that arrives in pieces, such as message content blocks.

        The pieces are read one by one, in runs of two and three, and as one
        text, and whatever any reading finds is acted on. Returns the result for the joined text and
        the masked pieces; a mask that spans pieces is written into the first.
        """
        for part in parts:
            if not isinstance(part, str):
                raise TypeError(f"expected str, got {type(part).__name__}")
        started = time.perf_counter()
        text = "".join(parts)
        findings = self.find(text)
        if len(parts) > 1 and len(text) <= self.max_chars:
            findings = self._add_pieces(text, parts, findings)
        action = max((f.action for f in findings), default=Action.ALLOW)
        masks: list[tuple[int, int, str]] = []
        vault: dict[str, str] = {}
        if action is not Action.BLOCK:
            written = self.replacements(text, findings)
            if written is None:
                action = Action.BLOCK
                findings.append(Finding("guard", "DETECTOR_ERROR", 0, len(text), 1.0, "가림 처리 오류", Action.BLOCK))
            else:
                masks, vault = written
        pieces = [""] * len(parts) if action is Action.BLOCK else _write(text, [len(p) for p in parts], masks)
        elapsed = (time.perf_counter() - started) * 1000
        result = Result(action, "".join(pieces), tuple(findings), vault, elapsed)
        self._report(result)
        return result, pieces

    def _report(self, result: Result) -> None:
        """Hand a finished result to ``on_result``, whose errors change nothing."""
        if self.on_result is not None:
            try:
                self.on_result(result)
            except Exception as exc:
                logger.error("on_result callback failed: %s", type(exc).__name__)

    def _add_pieces(self, text: str, parts: Sequence[str], findings: list[Finding]) -> list[Finding]:
        by_detector: dict[str, list[Finding]] = {}
        for f in findings:
            by_detector.setdefault(f.detector, []).append(f)
        starts = [0]
        for part in parts:
            starts.append(starts[-1] + len(part))
        # A value may span a few pieces and be spoiled by the next one, as in
        # "010-1234", "-5678", "9개", so short runs of pieces are read as well.
        solid = [i for i, part in enumerate(parts) if part]  # empty pieces separate nothing
        for width in (1, 2, 3):
            if width >= len(solid):
                break  # the whole text, already searched
            for first, last in zip(solid, solid[width - 1 :], strict=False):
                begin = starts[first]
                for f in self.find(text[begin : starts[last + 1]]):
                    moved = replace(f, start=f.start + begin, end=f.end + begin)
                    by_detector.setdefault(f.detector, []).append(moved)
        fused = [f for group in by_detector.values() for f in merge_overlaps(group, readings=True)]
        return sorted((replace(f, text=text[f.start : f.end]) for f in fused), key=lambda f: (f.start, f.end))

    __call__ = check

    def validate(self, text: str, *, stage: str = "input") -> Result:
        """Like :meth:`check`, but raises :class:`BlockedError` when blocked."""
        result = self.check(text)
        if result.blocked:
            raise BlockedError(result, stage)
        return result

    def check_batch(self, texts: Iterable[str]) -> list[Result]:
        return [self.check(t) for t in texts]

    async def acheck(self, text: str) -> Result:
        """Run :meth:`check` in a thread so the event loop stays responsive."""
        return await asyncio.to_thread(self.check, text)

    # -- steps, also used by StreamGuard --------------------------------------

    def find(self, text: str) -> list[Finding]:
        """Findings of every detector, in text order."""
        if len(text) > self.max_chars:
            message = f"최대 길이 {self.max_chars}자 초과"
            return [Finding("guard", "TOO_LONG", 0, len(text), 1.0, message, Action.BLOCK)]
        findings: list[Finding] = []
        for detector in self.detectors:
            try:
                findings.extend(detector.run(text))
            except Exception as exc:
                # The exception may quote the text, so log its type only.
                logger.error("detector %s failed: %s", detector.name, type(exc).__name__)
                if self.on_error == "block":
                    findings.append(
                        Finding(detector.name, "DETECTOR_ERROR", 0, len(text), 1.0, "검출기 오류", Action.BLOCK)
                    )
        return sorted(findings, key=lambda f: (f.start, f.end))

    def replacements(
        self, text: str, findings: Iterable[Finding]
    ) -> tuple[list[tuple[int, int, str]], dict[str, str]] | None:
        """What to write over which spans, and the vault.

        ``None`` means a detector's ``mask`` failed.
        """
        by_name = {d.name: d for d in self.detectors}
        taken = set(TOKEN.findall(text))
        vault: dict[str, str] = {}
        tokens: dict[tuple[str, str], str] = {}
        counts: dict[str, int] = {}
        out: list[tuple[int, int, str]] = []
        for start, end, group in _group_overlaps(f for f in findings if f.action is Action.MASK and f.end > f.start):
            original = text[start:end]
            # A span is reversible only if everything in it is.
            final = [f for f in group if getattr(by_name[f.detector], "mask_style", None) != "token"]
            best = max(final or group, key=lambda f: f.score)
            if final:
                write = getattr(by_name[best.detector], "mask", None)
                try:
                    replacement = (
                        write(replace(best, start=start, end=end, text=original, fused=best.fused or len(group) > 1))
                        if write
                        else "*" * len(original)
                    )
                except Exception as exc:
                    logger.error("masking by %s failed: %s", best.detector, type(exc).__name__)
                    return None
            else:
                label = token_label(best.type)
                key = (label, original)
                if key not in tokens:
                    # Skip tokens the author already typed, so `restore` cannot
                    # be made to expand text they planted.
                    while True:
                        counts[label] = counts.get(label, 0) + 1
                        token = f"<{label}_{counts[label]}>"
                        if token not in taken:
                            break
                    tokens[key] = token
                    vault[token] = original
                replacement = tokens[key]
            out.append((start, end, replacement))
        return out, vault


def _write(text: str, lengths: Iterable[int], masks: Sequence[tuple[int, int, str]]) -> list[str]:
    """Apply sorted, disjoint masks to consecutive pieces of ``text``."""
    pieces = []
    begin = pos = at = 0
    for length in lengths:
        stop = begin + length
        out: list[str] = []
        while at < len(masks) and masks[at][0] < stop:
            start, end, replacement = masks[at]
            out += (text[pos:start], replacement)
            pos = end
            at += 1
        if pos < stop:
            out.append(text[pos:stop])
            pos = stop
        pieces.append("".join(out))
        begin = stop
    return pieces


def _group_overlaps(findings: Iterable[Finding]) -> list[tuple[int, int, list[Finding]]]:
    """Group overlapping findings of different detectors under their union."""
    groups: list[tuple[int, int, list[Finding]]] = []
    for f in sorted(findings, key=lambda f: (f.start, -f.end)):
        if groups and f.start < groups[-1][1]:
            start, end, members = groups[-1]
            members.append(f)
            groups[-1] = (start, max(end, f.end), members)
        else:
            groups.append((f.start, f.end, [f]))
    return groups


def _read_config(path: Path) -> Mapping[str, Any]:
    if path.suffix == ".json":
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            raise ValueError("TOML config needs Python 3.11+; use JSON on 3.10") from None
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"unsupported config type: {path.suffix or path.name}")
    if not isinstance(data, Mapping):
        raise ValueError("config must be a table")
    return data
