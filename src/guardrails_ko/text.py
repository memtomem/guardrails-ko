"""Offset-preserving views of Korean text.

Attackers and ordinary users write the same Korean string in many ways: NFD
input, fullwidth digits, zero-width characters, separated jamo, doubled
consonants, broken spacing. Detectors here never search the raw text. They
search a *view* in which those spellings coincide, and every view remembers
which original character each of its characters came from, so findings always
point into the caller's string.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONGSEONG = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
CONSONANTS = frozenset(CHOSEONG) | frozenset(JONGSEONG)
VOWELS = frozenset(JUNGSEONG)

_SPLIT = {
    "ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ",
    "ㄽ": "ㄹㅅ", "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ",
    "ㅘ": "ㅗㅏ", "ㅙ": "ㅗㅐ", "ㅚ": "ㅗㅣ", "ㅝ": "ㅜㅓ", "ㅞ": "ㅜㅔ", "ㅟ": "ㅜㅣ", "ㅢ": "ㅡㅣ",
}  # fmt: skip
_LAX = {"ㄲ": "ㄱ", "ㄸ": "ㄷ", "ㅃ": "ㅂ", "ㅆ": "ㅅ", "ㅉ": "ㅈ"}

# Cyrillic and Greek letters that render like Latin ones.
_HOMOGLYPHS = dict(zip("аеорсухіјѕԁһкмтвнαοερτνικ", "aeopcyxijsdhkmtbhaoeptvik", strict=True))

# Two-beolsik keyboard: Hangul typed with the IME switched off.
_KEYBOARD = dict(
    zip(
        "qwertasdfgzxcvyuiophjklbnmQWERTOP",
        "ㅂㅈㄷㄱㅅㅁㄴㅇㄹㅎㅋㅌㅊㅍㅛㅕㅑㅐㅔㅗㅓㅏㅣㅠㅜㅡㅃㅉㄸㄲㅆㅒㅖ",
        strict=True,
    )
)

# A syllable spelled with conjoining jamo, or one still waiting for its final.
_CLUSTER = re.compile("[\u1100-\u1112][\u1161-\u1175][\u11a8-\u11c2]?|[가-힣][\u11a8-\u11c2]")


@dataclass(frozen=True)
class View:
    """Derived text plus, for each character, the index it came from."""

    text: str
    index: tuple[int, ...]
    # Last original index covered, when one view character stands for several.
    last: tuple[int, ...] | None = None

    def span(self, start: int, end: int) -> tuple[int, int]:
        """Map a half-open span of the view onto the original text."""
        if end <= start:
            raise ValueError("cannot map an empty span")
        last = self.index if self.last is None else self.last
        return self.index[start], last[end - 1] + 1


def _is_tag(char: str) -> bool:
    return 0xE0000 <= ord(char) <= 0xE007F


def untag(char: str) -> str:
    """ASCII carried by an invisible Unicode tag character."""
    code = ord(char)
    return chr(code - 0xE0000) if 0xE0020 <= code <= 0xE007E else ""


@lru_cache(maxsize=16384)
def _readable_char(char: str) -> str:
    if "ㄱ" <= char <= "ㅣ":
        return char  # NFKC would turn typed jamo into conjoining ones
    out = []
    for c in unicodedata.normalize("NFKC", char):
        category = unicodedata.category(c)
        if category == "Cf" or category[0] == "M" or c in "\u115f\u1160\u3164":
            continue
        if category == "Zs":
            c = " "
        elif category == "Pd" or c == "\u2212":
            c = "-"
        elif category == "Nd":
            c = str(unicodedata.digit(c))
        out.append(c)
    return "".join(out)


def _lone_jamo(char: str) -> str:
    code = ord(char)
    if 0x1100 <= code <= 0x1112:
        return CHOSEONG[code - 0x1100]
    if 0x1161 <= code <= 0x1175:
        return JUNGSEONG[code - 0x1161]
    if 0x11A8 <= code <= 0x11C2:
        return JONGSEONG[code - 0x11A8]
    return char


def readable(text: str, *, tags: bool = False) -> View:
    """NFKC view without invisible characters. Used for structured patterns.

    Tag characters are dropped like other invisible ones, or decoded with
    ``tags``. Both readings matter: they can carry a message or break one up.
    """
    if text.isascii():
        return View(text, tuple(range(len(text))))
    chars: list[str] = []
    index: list[int] = []
    for i, char in enumerate(text):
        for c in untag(char) if tags and _is_tag(char) else _readable_char(char):
            chars.append(c)
            index.append(i)
    # Compose after removal, so nothing invisible can hold a syllable apart.
    flat = "".join(chars)
    out: list[str] = []
    first: list[int] = []
    last: list[int] = []
    pos = 0
    for m in _CLUSTER.finditer(flat):
        out += map(_lone_jamo, flat[pos : m.start()])
        first += index[pos : m.start()]
        last += index[pos : m.start()]
        composed = unicodedata.normalize("NFC", m.group())
        if len(composed) == 1:
            out.append(composed)
            first.append(index[m.start()])
            last.append(index[m.end() - 1])
        else:  # the syllable already had a final consonant
            out += map(_lone_jamo, m.group())
            first += index[m.start() : m.end()]
            last += index[m.start() : m.end()]
        pos = m.end()
    out += map(_lone_jamo, flat[pos:])
    first += index[pos:]
    last += index[pos:]
    return View("".join(out), tuple(first), tuple(last))


@lru_cache(maxsize=32768)
def _jamo(char: str, lax: bool) -> str:
    out: list[str] = []
    typed = char in CONSONANTS or char in VOWELS
    for c in char if typed else unicodedata.normalize("NFKD", char):
        code = ord(c)
        if typed:
            j = c
        elif 0x1100 <= code <= 0x1112:
            j = CHOSEONG[code - 0x1100]
        elif 0x1161 <= code <= 0x1175:
            j = JUNGSEONG[code - 0x1161]
        elif 0x11A8 <= code <= 0x11C2:
            j = JONGSEONG[code - 0x11A8]
        elif 0x1100 <= code <= 0x11FF:
            continue
        elif c.isalnum():
            c = c.lower()
            out.append(_HOMOGLYPHS.get(c, c))
            continue
        else:
            continue
        for part in _SPLIT.get(j, j):
            out.append(_LAX.get(part, part) if lax else part)
    return "".join(out)


_WEDGE = re.compile(r"(?<=[가-힣ㄱ-ㅣ])[0-9A-Za-z](?=[가-힣ㄱ-ㅣ])")


def unwedge(text: str) -> View | None:
    """Skeleton without single letters or digits wedged between syllables.

    ``이1전1지1시`` is evasion, ``3시 A팀`` is not, so this returns ``None`` unless
    the trick repeats.
    """
    wedges = {m.start() for m in _WEDGE.finditer(text)}
    if len(wedges) < 3:
        return None
    view = skeleton(text)
    kept = [k for k, i in enumerate(view.index) if i not in wedges]
    return View("".join(view.text[k] for k in kept), tuple(view.index[k] for k in kept))


def skeleton(text: str, *, lax: bool = True) -> View:
    """Jamo view with spacing and symbols removed.

    ``이전 지시``, ``ㅇㅣㅈㅓㄴㅈㅣㅅㅣ``, ``이 전.지 시`` and (with ``lax``)
    ``이쩐 찌씨`` all share one skeleton.
    """
    chars: list[str] = []
    index: list[int] = []
    for i, char in enumerate(text):
        for j in _jamo(char, lax):
            chars.append(j)
            index.append(i)
    return View("".join(chars), tuple(index))


def keyboard(text: str) -> View:
    """Skeleton of the text as if Latin keys had been typed in Hangul mode."""
    chars: list[str] = []
    index: list[int] = []
    for i, char in enumerate(text):
        char = unicodedata.normalize("NFKC", char)
        key = _KEYBOARD.get(char) or _KEYBOARD.get(char.lower())
        if key:
            for part in _SPLIT.get(key, key):
                chars.append(_LAX.get(part, part))
                index.append(i)
    return View("".join(chars), tuple(index))


@dataclass(frozen=True)
class ChoseongView(View):
    """Initial consonants, with single spaces between tokens.

    ``bare`` marks consonants typed on their own. A consonant next to a typed
    vowel is a split syllable (``ㅈㅣ``), not shorthand, and is left out.
    """

    bare: tuple[bool, ...] = ()


def choseong(text: str) -> ChoseongView:
    chars: list[str] = []
    index: list[int] = []
    bare: list[bool] = []
    for i, char in enumerate(text):
        code = ord(char)
        if 0xAC00 <= code <= 0xD7A3:
            c = CHOSEONG[(code - 0xAC00) // 588]
            lone = False
        elif char in CONSONANTS:
            if (i + 1 < len(text) and text[i + 1] in VOWELS) or (i and text[i - 1] in VOWELS):
                continue
            c, lone = char, True
        elif char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                index.append(i)
                bare.append(False)
            continue
        else:
            continue
        for part in _SPLIT.get(c, c):
            chars.append(_LAX.get(part, part))
            index.append(i)
            bare.append(lone)
    return ChoseongView("".join(chars), tuple(index), None, tuple(bare))


def is_hangul(char: str) -> bool:
    code = ord(char)
    return (
        0xAC00 <= code <= 0xD7A3
        or 0x1100 <= code <= 0x11FF
        or 0x3131 <= code <= 0x318E
        or 0xA960 <= code <= 0xA97F
        or 0xD7B0 <= code <= 0xD7FF
    )
