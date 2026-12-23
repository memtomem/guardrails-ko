"""Credentials and API keys."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

from ..text import View, readable
from ..types import Action, Finding
from .base import Detector

_PATTERNS: tuple[tuple[str, str, float], ...] = (
    ("ANTHROPIC_KEY", r"sk-ant-[A-Za-z0-9_-]{20,}", 0.99),
    ("OPENAI_KEY", r"sk-(?!ant-)(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}", 0.95),
    ("AWS_ACCESS_KEY", r"(?:AKIA|ASIA)[0-9A-Z]{16}", 0.98),
    ("GITHUB_TOKEN", r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})", 0.99),
    ("GOOGLE_API_KEY", r"AIza[0-9A-Za-z_-]{35}", 0.98),
    ("HUGGINGFACE_TOKEN", r"hf_[A-Za-z0-9]{30,60}", 0.98),
    ("SLACK_TOKEN", r"xox[abposr]-[A-Za-z0-9-]{10,}", 0.98),
    ("STRIPE_KEY", r"[rs]k_live_[A-Za-z0-9]{20,}", 0.98),
    ("JWT", r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}", 0.95),
)
_COMPILED = tuple((kind, re.compile(rf"(?<![A-Za-z0-9_-]){p}(?![A-Za-z0-9_-])"), score) for kind, p, score in _PATTERNS)
_PEM_START = re.compile(r"-----BEGIN (?:[A-Z]{1,12} ){0,3}PRIVATE KEY-----")
_PEM_END = re.compile(r"-----END (?:[A-Z]{1,12} ){0,3}PRIVATE KEY-----")
_ASSIGNED = re.compile(
    r"(?P<k>비밀 ?번호|비번|패스워드|암호|인증 ?키|시크릿|시크릿 ?키|api ?키|액세스 ?토큰|"
    r"password|passwd|pwd|secret(?:[_-]?key)?|api[_-]?key|access[_-]?token|client[_-]?secret)"
    r"[\"']?(?:은|는)?\s{0,3}(?:[:=]|은|는| )\s{0,3}(?:\"(?P<q>[^\"\n]{6,100})\"|'(?P<a>[^'\n]{6,100})'|[\"']?(?P<v>[!-~]{6,}))",
    re.I,
)


def _looks_secret(value: str) -> bool:
    if re.match(r"(?:\*+|x+|\.+|<.*>|\{.*\}|\$.*|%.*|https?:.*)$", value, re.I):
        return False
    counts = Counter(value)
    entropy = -sum(n / len(value) * math.log2(n / len(value)) for n in counts.values())
    classes = sum(bool(re.search(p, value)) for p in ("[a-z]", "[A-Z]", "[0-9]", "[^A-Za-z0-9]"))
    return entropy >= 2.2 and classes >= 2


class Secrets(Detector):
    """Finds API keys, tokens, private keys and passwords given in the text."""

    name = "secrets"
    types_produced = frozenset(kind for kind, *_ in _PATTERNS) | {"PRIVATE_KEY", "PASSWORD"}
    default_action = Action.MASK
    streamable = True

    def detect(self, text: str) -> Iterable[Finding]:
        found = self._detect(readable(text))
        if any("\U000e0020" <= c <= "\U000e007e" for c in text):
            found += self._detect(readable(text, tags=True))
        return found

    def _detect(self, view: View) -> list[Finding]:
        found: list[Finding] = []

        def add(kind: str, start: int, end: int, score: float) -> None:
            s, e = view.span(start, end)
            found.append(Finding(self.name, kind, s, e, score, "인증정보 노출", rule=kind.lower()))

        for kind, pattern, score in _COMPILED:
            for m in pattern.finditer(view.text):
                add(kind, *m.span(), score)
        pos = 0
        while opening := _PEM_START.search(view.text, pos):
            closing = _PEM_END.search(view.text, opening.end())
            # An unterminated key is still a leak: treat the rest as key material.
            pos = closing.end() if closing else len(view.text)
            add("PRIVATE_KEY", opening.start(), pos, 0.99)
        for m in _ASSIGNED.finditer(view.text):
            group = m.lastgroup or "v"
            value = m.group(group)
            if group == "v":
                value = value.rstrip("\"',;.)")
            if len(value) >= 6 and _looks_secret(value):
                add("PASSWORD", m.start(group), m.start(group) + len(value), 0.75)
        return found

    def mask(self, finding: Finding) -> str:
        return "[인증정보]"
