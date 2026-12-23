"""Detector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import replace

from ..types import Action, Finding, merge_overlaps


class Detector(ABC):
    """Finds one family of problems in a text.

    Subclasses set ``name`` and implement :meth:`detect`, yielding findings with
    offsets into the text they were given. ``action`` applies to every finding;
    ``actions`` overrides it per finding type.
    """

    name: str = ""
    default_action: Action = Action.BLOCK
    #: Whether a verdict depends only on nearby text: no finding contains more
    #: than 120 letters and digits with a space among them, and none looks back
    #: further than that. :class:`~guardrails_ko.StreamGuard` releases text early
    #: only when every detector promises this.
    streamable: bool = False

    def __init__(
        self,
        *,
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        self.action = self.default_action if action is None else Action.parse(action)
        self.actions = {k: Action.parse(v) for k, v in (actions or {}).items()}

    @abstractmethod
    def detect(self, text: str) -> Iterable[Finding]:
        """Yield findings. Must be thread-safe and must not modify state."""

    def run(self, text: str) -> list[Finding]:
        """Findings with their actions, overlapping ones fused."""
        found = [replace(f, action=self.actions.get(f.type, self.action)) for f in self.detect(text)]
        return [replace(f, text=text[f.start : f.end]) for f in self.settle(found)]

    def settle(self, findings: list[Finding]) -> list[Finding]:
        """Resolve overlaps once actions are known."""
        return merge_overlaps(findings)
