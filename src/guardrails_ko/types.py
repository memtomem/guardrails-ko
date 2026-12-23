"""Shared result types."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Any


class Action(IntEnum):
    """What to do about a finding. Ordered: the strictest one wins."""

    ALLOW = 0
    WARN = 1
    MASK = 2
    BLOCK = 3

    @classmethod
    def parse(cls, value: Action | str) -> Action:
        if isinstance(value, Action):
            return value
        try:
            return cls[value.upper()]
        except (KeyError, AttributeError):
            names = ", ".join(a.name.lower() for a in cls)
            raise ValueError(f"unknown action {value!r}; expected one of: {names}") from None


@dataclass(frozen=True)
class Finding:
    """One detection, located in the original text.

    ``text`` is excluded from ``repr`` and from ``to_dict`` unless asked for, so
    that logging a result does not leak the personal data it just caught.
    """

    detector: str
    type: str
    start: int
    end: int
    score: float
    message: str
    action: Action = Action.WARN
    text: str = field(default="", repr=False)
    rule: str = ""
    #: Covers more than one kind of value, so a partial mask might show the
    #: part of one that the other needs hidden.
    fused: bool = False

    def to_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "detector": self.detector,
            "type": self.type,
            "start": self.start,
            "end": self.end,
            "score": round(self.score, 4),
            "action": self.action.name.lower(),
            "message": self.message,
            "rule": self.rule,
        }
        if include_text:
            data["text"] = self.text
        return data


@dataclass(frozen=True)
class Result:
    """Outcome of one guard check.

    ``text`` is what may be passed on: the input with masked spans replaced, or
    the empty string when the check was blocked.
    """

    action: Action
    text: str = field(repr=False)
    findings: tuple[Finding, ...] = ()
    vault: Mapping[str, str] = field(default_factory=dict, repr=False)
    elapsed_ms: float = 0.0

    @property
    def allowed(self) -> bool:
        return self.action is not Action.BLOCK

    @property
    def blocked(self) -> bool:
        return self.action is Action.BLOCK

    def restore(self, text: str) -> str:
        """Put original values back in place of ``mask_style='token'`` tokens."""
        return restore(text, self.vault)

    def to_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        """A record that is safe to log. ``include_text`` adds the texts."""
        data: dict[str, Any] = {
            "action": self.action.name.lower(),
            "allowed": self.allowed,
            "findings": [f.to_dict(include_text=include_text) for f in self.findings],
            "elapsed_ms": round(self.elapsed_ms, 3),
        }
        if include_text:
            data["text"] = self.text
        return data


TOKEN = re.compile(r"<[A-Z0-9_]+_[0-9]+>")


def token_label(kind: str) -> str:
    """A finding type spelled so that :data:`TOKEN` matches its tokens."""
    return re.sub(r"[^A-Z0-9_]", "_", kind.upper()) or "VALUE"


def restore(text: str, vault: Mapping[str, str]) -> str:
    """Replace masking tokens found in ``vault``; leave everything else alone."""
    return TOKEN.sub(lambda m: vault.get(m.group(), m.group()), text) if vault else text


class BlockedError(Exception):
    """Raised by integrations and ``Result``-less APIs when content is blocked."""

    def __init__(self, result: Result, stage: str = "input") -> None:
        self.result = result
        self.stage = stage
        types = ", ".join(sorted({f"{f.detector}/{f.type}" for f in result.findings}))
        super().__init__(f"{stage} blocked by guardrails-ko: {types}")


def merge_overlaps(findings: Iterable[Finding], *, readings: bool = False) -> list[Finding]:
    """Fuse overlapping findings of one detector into one each.

    The best-scoring member supplies the label, but the span is the union and
    the action the strictest: a weaker match must not shrink what is hidden,
    nor may a lenient one switch off a strict one. With ``readings`` the findings
    come from reading one text in several ways, and any disagreement about the
    span rules out a partial mask.
    """
    merged: list[Finding] = []
    for f in sorted(findings, key=lambda f: (f.start, -f.end)):
        if merged and f.start < merged[-1].end:
            a = merged[-1]
            best = max(a, f, key=lambda x: (x.score, x.end - x.start))
            merged[-1] = replace(
                best,
                start=a.start,
                end=max(a.end, f.end),
                action=max(a.action, f.action),
                fused=a.fused or f.fused or a.type != f.type or (readings and (a.start, a.end) != (f.start, f.end)),
            )
        else:
            merged.append(f)
    return merged
