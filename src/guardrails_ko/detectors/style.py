"""Checks on how a reply is written: tone, language, length."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping

from ..text import is_hangul, readable
from ..types import Action, Finding
from .base import Detector

_SENTENCE = re.compile(r"[^.!?。…\n]+[.!?。…]*")
_HONORIFIC = re.compile(
    r"(?:(?:니다|니까|시오|세요|셔요|에요|예요|어요|아요|여요|해요|게요|네요|군요|지요|죠|나요|가요|까요|래요|데요|대요|려요|워요|와요|돼요|봐요|줘요|져요|[가-힣]요))$"
)
_NOUN_YO = re.compile(r"(?:필요|중요|주요|수요|소요|개요|고요|강요|동요|가요|민요)$")
_PLAIN = re.compile(
    r"(?:(?:다|냐|니|자|라|마|래|지|야|어|아|해|네|군|걸|게|까|대|줘|봐|돼|써|려|와|워|져|셈|든지|거든|잖아|는데|은데|던데))$"
)
# Endings above that are also how ordinary nouns end; judged only with a predicate cue.
_NOUNISH = re.compile(
    r"(?:바다|날씨|언니|어머니|할머니|주머니|여자|남자|의자|과자|나라|엄마|아빠|이마|미래|노래|아래|거래|모래|바지|편지|가지|아버지|강아지|이미지|페이지|메시지|분야|시야|언어|단어|영어|국어|한국어|아시아|이해|오해|올해|피해|동네|군대|시대|세대|상대|기대|무대|최대|공지|정지|유지|방지|금지|휴지|토지|복지|단지|까지|투자|사용자|관리자|담당자|개발자|기자|숫자|문자|글자|한자|혼자|환자|부자|그림자|제자|학자|저자|독자|소비자|카메라|드라마|코리아|미디어|아이디어|소프트웨어|하드웨어|커버|서버|결과|정보|완료|안내)$"
)


def sentence_tone(sentence: str) -> str | None:
    """``"polite"``, ``"casual"``, or ``None`` when the ending does not say."""
    end = len(sentence)
    while end and (not sentence[end - 1].isalnum() or "ㄱ" <= sentence[end - 1] <= "ㅣ"):
        end -= 1
    body = sentence[max(0, end - 40) : end]
    if not body or not re.search("[가-힣]$", body):
        return None
    word = body[-12:].split()[-1]
    if word == "네":
        return "polite"
    if _HONORIFIC.search(word) and not _NOUN_YO.search(word):
        return "polite"
    if _NOUNISH.search(word):
        return None
    return "casual" if _PLAIN.search(word) else None


class Tone(Detector):
    """Requires one speech level: ``"polite"`` (존댓말) or ``"casual"`` (반말).

    Judged from sentence endings, so quotations and headings that end in a noun
    are left alone.
    """

    name = "tone"
    types_produced = frozenset({"CASUAL", "POLITE"})
    default_action = Action.WARN

    def __init__(
        self,
        require: str = "polite",
        *,
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        super().__init__(action=action, actions=actions)
        if require not in ("polite", "casual"):
            raise ValueError("require must be 'polite' or 'casual'")
        self.require = require

    def detect(self, text: str) -> Iterable[Finding]:
        view = readable(text)
        for m in _SENTENCE.finditer(view.text):
            tone = sentence_tone(m.group())
            if tone and tone != self.require:
                lead = len(m.group()) - len(m.group().lstrip())
                kind = "CASUAL" if tone == "casual" else "POLITE"
                message = "반말 문장" if tone == "casual" else "존댓말 문장"
                yield Finding(self.name, kind, *view.span(m.start() + lead, m.end()), 0.8, message, rule="ending")


_SCRIPTS = (("CJK UNIFIED", "HANJA"), ("CJK COMPAT", "HANJA"), ("HIRAGANA", "KANA"), ("KATAKANA", "KANA"),
            ("CYRILLIC", "CYRILLIC"), ("ARABIC", "ARABIC"), ("THAI", "THAI"), ("DEVANAGARI", "DEVANAGARI"))  # fmt: skip


def _script(char: str) -> str | None:
    if char.isascii() or is_hangul(char):
        return None
    name = unicodedata.name(char, "")
    return next((label for prefix, label in _SCRIPTS if name.startswith(prefix)), None)


class Language(Detector):
    """Requires Korean output and catches script leakage.

    Multilingual models drift into Chinese or Japanese in the middle of a
    Korean sentence. ``FOREIGN_SCRIPT`` marks those runs; Hanja glosses in
    parentheses, as in ``법률(法律)``, are accepted. ``NOT_KOREAN`` is raised
    when less than ``min_ratio`` of the letters are Hangul.
    """

    name = "language"
    types_produced = frozenset({"NOT_KOREAN", "FOREIGN_SCRIPT"})
    default_action = Action.WARN

    def __init__(
        self,
        *,
        min_ratio: float = 0.3,
        foreign_scripts: bool = True,
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        super().__init__(action=action, actions=actions)
        if isinstance(min_ratio, bool) or not isinstance(min_ratio, (int, float)) or not 0 <= min_ratio <= 1:
            raise ValueError("min_ratio must be a number from 0 to 1")
        if not isinstance(foreign_scripts, bool):
            raise ValueError("foreign_scripts must be true or false")
        self.min_ratio = min_ratio
        self.foreign_scripts = foreign_scripts

    def detect(self, text: str) -> Iterable[Finding]:
        letters = [c for c in text if c.isalpha()]
        if letters:
            ratio = sum(map(is_hangul, letters)) / len(letters)
            if ratio < self.min_ratio:
                yield Finding(self.name, "NOT_KOREAN", 0, len(text), 1 - ratio, f"한글 비율 {ratio:.0%}", rule="ratio")
                return
        if not self.foreign_scripts:
            return
        start = 0
        while start < len(text):
            kind = _script(text[start])
            if kind is None:
                start += 1
                continue
            end = start + 1
            while end < len(text) and _script(text[end]):
                end += 1
            glossed = start > 0 and text[start - 1] in "(（[" and end < len(text) and text[end] in ")）],·"
            if not glossed:
                yield Finding(self.name, "FOREIGN_SCRIPT", start, end, 0.8, "외국 문자 혼입", rule=kind.lower())
            start = end


class Length(Detector):
    """Bounds the number of characters."""

    name = "length"
    types_produced = frozenset({"TOO_SHORT", "TOO_LONG"})
    default_action = Action.BLOCK

    def __init__(
        self,
        *,
        min_chars: int = 0,
        max_chars: int | None = None,
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        super().__init__(action=action, actions=actions)
        for value in (min_chars, 0 if max_chars is None else max_chars):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("length limits must be non-negative integers")
        if max_chars is not None and max_chars < min_chars:
            raise ValueError("max_chars must not be below min_chars")
        self.min_chars = min_chars
        self.max_chars = max_chars

    def detect(self, text: str) -> Iterable[Finding]:
        if len(text) < self.min_chars:
            yield Finding(self.name, "TOO_SHORT", 0, len(text), 1.0, f"{self.min_chars}자 미만", rule="min")
        if self.max_chars is not None and len(text) > self.max_chars:
            yield Finding(self.name, "TOO_LONG", self.max_chars, len(text), 1.0, f"{self.max_chars}자 초과", rule="max")
