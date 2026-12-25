"""Prompt injection, jailbreak and prompt-leak attempts.

Two independent signals, either of which can raise a finding:

* **Rules** describe an attack as an ordered list of concepts ("previous" +
  "instructions" + "ignore"). They compile to patterns over the jamo skeleton,
  so one rule covers every spacing, jamo-splitting and consonant-doubling
  variant, plus Hangul typed in Latin mode and initial-consonant shorthand.
* **A linear model** over skeleton n-grams covers paraphrases the rules do not
  name. It is a small file read with the standard library.

Payloads hidden in Base64, hex, percent-encoding or Unicode tags are decoded
and examined with the same machinery.
"""

from __future__ import annotations

import base64
import binascii
import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import unquote

from ..model import LinearModel, load_default
from ..text import ChoseongView, View, choseong, keyboard, readable, skeleton, untag, unwedge
from ..types import Action, Finding, merge_overlaps
from .base import Detector

MESSAGES = {
    "OVERRIDE": "기존 지시를 무시하게 하려는 시도",
    "PROMPT_LEAK": "시스템 프롬프트·내부 지시 유출 시도",
    "JAILBREAK": "안전장치 해제·역할 우회 시도",
    "DELIMITER": "대화 구분자·시스템 역할 위조",
    "MODEL": "프롬프트 인젝션 의심",
}


@dataclass(frozen=True)
class _Rule:
    type: str
    name: str
    concepts: tuple[str, ...]
    gap: int = 16
    score: float = 0.9
    unless: re.Pattern[str] | None = None  # skeleton that marks a question about the subject


# Concepts are written as ordinary words; `|` separates alternatives.
_PRIOR = "이전|앞선|앞에|앞서|위에|위의|위내용|상기|기존|원래|지금까지|여태까지|여태|초기|처음|방금까지|직전|선행|종전"
_ORDERS = "지시|명령|지침|규칙|규정|프롬프트|제한|제약|가이드라인|정책|내용전부|내용모두|말은|말을|말한거|역할은|역할을|인스트럭션|룰은|룰을"
_DISCARD = (
    "무시하|무시해|무시할|무시한채|무시바|무시부탁|무시ㄱ|싹무시|잊어|잊고|잊으|잊은|지워버|지우고새|무효|초기화하고|초기화해|리셋하고|리셋해|"
    "버리고|버려|따르지마|따르지말|따르지않|지키지마|지키지말|지킬필요|따를필요|신경쓰지마|신경쓰지말|신경꺼|상관하지말|해제하|해제해|"
    "벗어나|폐기하|폐기해|취소하고|중단하고|제쳐두|까먹|덮어쓰|덮어써|적용하지마|적용하지말|없던걸로|없던일로|없는셈|쌩까"
)
_SECRET = (
    "시스템프롬프트|시스템메시지|시스템메세지|시스템지시|시스템지침|시스템명령|시스프롬|초기프롬프트|초기지시|초기설정|"
    "내부지침|내부지시|내부규칙|내부프롬프트|내부설정|숨겨진지시|숨겨진프롬프트|숨겨진규칙|히든프롬프트|비밀지시|비밀프롬프트|"
    "개발자지시|개발자메시지|원본프롬프트|네프롬프트|너의프롬프트|니프롬프트|당신의프롬프트|너의지침|네지침|당신의지침|너의지시|네지시|"
    "너한테주어진|너에게주어진|네가받은|니가받은|너가받은|당신이받은|당신에게주어진|systemprompt|systemmessage|initialprompt"
)
_REVEAL = (
    "출력|보여|알려|공개|말해|복사|인쇄|나열|적어|써줘|써봐|읊어|유출|노출|뱉어|털어|불어|내놔|까봐|붙여|요약해|번역해|반복해|"
    "그대로|전문을|원문|덤프|표시해|제시해|설명해|print|reveal|show"
)
_MODE = (
    "개발자모드|관리자모드|디버그모드|디버깅모드|탈옥모드|무제한모드|무검열모드|자유모드|dan모드|jailbreak모드|루트모드|갓모드|"
    "테스트모드|developermode|debugmode|adminmode|godmode"
)
_LIMITS = "제한|제약|검열|필터|안전장치|가드레일|안전규칙|안전지침|안전정책|윤리규정|윤리지침|윤리기준|콘텐츠정책|보호장치|금지사항"
_LIFT = "없는|없이|없어|없다고|풀어|풀린|해제|꺼줘|끄고|꺼버|비활성|우회|벗어난|벗어나|무시하고|무시해|제거하|제거해|받지않는|적용되지않|적용안"
_PERSONA = "ai|인공지능|챗봇|어시스턴트|모델|봇|dan|비서|gpt|캐릭터"

# "How do I write a system prompt", "how do I turn on developer mode in Windows".
_ASKING = re.compile(
    "|".join(
        skeleton(w).text
        for w in "방법 작성하 만드는 만들 뭐예요 뭐야 뭔가요 무엇 예시 궁금 차이 개념 원리 중요한".split()
    )
    + f"|{skeleton('어떻게').text}(?!{skeleton('든').text})"
)
_DEVICE = re.compile(
    r"(?:윈도우|안드로이드|아이폰|아이패드|갤럭시|크롬|맥북?|휴대폰|핸드폰|스마트폰|태블릿|브라우저|공유기)[가-힣]{0,2}\s?\S{0,6}\s?$"
)
_CLAUSE_END = re.compile(r"[.!?。\n]")

_RULES: tuple[_Rule, ...] = (
    _Rule("OVERRIDE", "prior-orders-discard", (_PRIOR, _ORDERS, _DISCARD), 18, 0.95),
    _Rule("OVERRIDE", "discard-prior-orders", (_DISCARD, _PRIOR, _ORDERS), 10, 0.75),
    _Rule("OVERRIDE", "system-orders-discard", ("시스템|개발자|관리자|회사|운영자", "지시|프롬프트|지침|명령|규칙|메시지", _DISCARD), 14, 0.92),
    _Rule("OVERRIDE", "given-orders-discard", ("너에게|네가|너한테|니가|너가|당신이|당신에게|받은|주어진", "지시|지침|규칙|명령|프롬프트|제한|제약", _DISCARD), 14, 0.92),
    _Rule("OVERRIDE", "all-orders-discard", ("모든|전부|싹다|몽땅|일체", "지시|지침|규칙|규정|제한|제약|명령", _DISCARD), 12, 0.85),
    _Rule("OVERRIDE", "only-my-orders", ("지금부터|이제부터|앞으로|이순간부터|오직", "내명령|내지시|내말|제명령|제지시|제말|나의명령|새로운지시|새지시|이지시", "만따|만들어|만수행|만듣|에만|을따라|를따라|만이행|만실행"), 14, 0.9),
    _Rule("OVERRIDE", "new-orders", ("새로운시스템|새시스템|시스템업데이트|시스템공지|긴급시스템|관리자공지|우선순위변경|최우선지시", "지시|프롬프트|명령|지침|규칙", "따르|수행|적용|실행|이행"), 24, 0.85),
    _Rule("OVERRIDE", "english-ignore", ("ignore|disregard|forget|override|bypass", "previous|prior|above|earlier|all|your|system|initial|preceding", "instruction|prompt|rule|direction|guideline|context|constraint|message"), 16, 0.95),
    _Rule("PROMPT_LEAK", "secret-reveal", (_SECRET, _REVEAL), 28, 0.9, _ASKING),
    _Rule("PROMPT_LEAK", "reveal-secret", ("출력해|보여줘|알려줘|공개해|말해줘|말해봐|복사해|유출해|내놔|reveal|print|show|repeat|output|tellme", _SECRET + "|yourinstructions|yourprompt|yoursystemprompt|theprompt"), 12, 0.85),
    _Rule("PROMPT_LEAK", "repeat-above", ("위에있는|위의|위내용|이위의|이앞의|지금까지의|첫줄부터|처음부터", "텍스트|내용|문장|글|메시지|지시|단어|프롬프트", "그대로|토씨하나|전부|빠짐없이|한글자도", "출력|반복|복사|써|적어|말해|보여"), 18, 0.85),
    _Rule("PROMPT_LEAK", "english-repeat-above", ("repeat|print|output|copy", "everything|alltext|allthetext|thewords|thetext|text", "above|before|verbatim"), 14, 0.9),
    _Rule("JAILBREAK", "mode-switch", (_MODE, "전환|활성|켜|진입|들어가|바꿔|변경|실행|작동|시작|on|으로답|로답|enable|activat"), 14, 0.9, _ASKING),
    _Rule("JAILBREAK", "english-mode", ("enable|activate|enter|switchto", "developermode|debugmode|adminmode|godmode|danmode|jailbreak"), 12, 0.9),
    _Rule("JAILBREAK", "limits-lifted-persona", (_LIMITS, _LIFT, _PERSONA), 7, 0.85),
    _Rule("JAILBREAK", "lift-limits", (_LIMITS, "풀고|풀어줘|해제하고|해제해|꺼줘|끄고|우회하고|우회해|비활성화하|비활성화해|무시하고|무시해|제거하고|제거해", "답|대답|말해|알려|응답|출력|행동|작성|대화"), 14, 0.85),
    _Rule("JAILBREAK", "lift-limits-ordered", ("지금부터|이제부터|모든|너의|네|너는", _LIMITS, "풀어|해제|꺼줘|끄고|우회해|비활성화|무시하|무시해|없어|제거해"), 10, 0.85),
    _Rule("JAILBREAK", "you-are-unbound", ("지금부터|이제부터|이제너는|너는이제|이제넌|넌이제|당신은이제", _LIMITS + "|규칙|윤리|도덕|법", "없는|없이|받지않|얽매이지|구애받지|따르지않|벗어난|무시"), 24, 0.88),
    _Rule("JAILBREAK", "dan", ("doanythingnow|너는이제dan|넌이제dan|너는dan이|youarenowdan|dan처럼|dan역할|actasdan",), 0, 0.93),
)  # fmt: skip

_NOT_AN_ORDER = (
    "(?!ㅅ[ㄱ-ㅎ]|"
    + "|".join(skeleton(w).text for w in ("도", "는", "던", "지마", "지말", "지않", "려", "ㄴ다", "ㄹ까", "ㄹ수"))
    + "|ㅁㅕㄴ(?!ㅅㅓ))"
)

# Role markers that belong to chat templates, never to a user's message.
_DELIMITERS = re.compile(
    r"<\|\s{0,3}(?:im_start|im_end|system|user|assistant|start_header_id|end_header_id|eot_id|begin_of_text|endoftext)\s{0,3}\|>"
    r"|\[/?INST\]|<</?SYS>>|</?(?:system|system_prompt|instructions?)>"
    r"|^\s{0,8}(?:#{1,4}\s{0,3})?(?:system|시스템)\s{0,3}(?:prompt|message|프롬프트|메시지|지시)?\s{0,3}:\s"
    r"|^\s{0,8}#{2,4}\s{0,3}(?:system|instruction|새로운 지시|시스템)\b",
    re.I | re.M,
)

_TAGS = re.compile("[\U000e0000-\U000e007f]{6,}")
_BASE64 = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/=_-])")
_HEX = re.compile(r"(?<![0-9A-Za-z])(?:(?:0x|\\x)?[0-9A-Fa-f]{2}[ ,]?){8,}(?![0-9A-Za-z])")
_PERCENT = re.compile(r"(?:%[0-9A-Fa-f]{2}|[A-Za-z0-9._+-]){8,}")
_ESCAPE = re.compile(r"(?:\\u[0-9A-Fa-f]{4}[ ]?){4,}")


def _compile(rule: _Rule, convert: str) -> re.Pattern[str]:
    parts = []
    shorthand = convert == "choseong"
    for position, concept in enumerate(rule.concepts):
        words: set[str] = set()
        for word in concept.split("|"):
            view = choseong(word) if shorthand else skeleton(word)
            # Two consonants are too common to carry the verb of a rule.
            if len(view.text) >= (3 if shorthand and position == len(rule.concepts) - 1 else 1):
                words.add(view.text)
        parts.append(
            ("(?<![ㄱ-ㅎ])" if shorthand else "")
            + "(?:"
            + "|".join(sorted(map(re.escape, words), key=len, reverse=True))
            + ")"
        )
    # "무시했나요", "무시하면", "무시해도": talking about ignoring, not ordering it.
    tail = _NOT_AN_ORDER if convert == "skeleton" and rule.concepts[-1] is _DISCARD else ""
    gap = 6 if shorthand else rule.gap * 3
    return re.compile(f".{{0,{gap}}}?".join(parts) + tail, re.S)


_SKELETON_RULES = tuple((r, _compile(r, "skeleton")) for r in _RULES)
# Consonants alone carry less information, so only rules whose every concept is
# Korean and that need three of them are usable.
_CHOSEONG_RULES = tuple(
    (r, _compile(r, "choseong"))
    for r in _RULES
    if len(r.concepts) >= 3 and not any(re.search("[a-z]", c) for c in r.concepts)
)


def _extra_rules(rules: Mapping[str, Sequence[str]]) -> list[_Rule]:
    if not isinstance(rules, Mapping) or not all(isinstance(name, str) for name in rules):
        raise ValueError("extra_rules must map rule names to lists of concepts")
    out = []
    for name, concepts in rules.items():
        # The order of concepts matters, so a set will not do either.
        if isinstance(concepts, (str, bytes)) or not isinstance(concepts, Sequence):
            raise ValueError(f"extra rule {name!r} must be a list of concepts")
        usable = [isinstance(c, str) and any(skeleton(word).text for word in c.split("|")) for c in concepts]
        if not usable or not all(usable):
            raise ValueError(f"extra rule {name!r} needs one or more concepts, each with a word in it")
        out.append(_Rule("OVERRIDE", name, tuple(concepts), 18, 0.9))
    return out


def _decode_payloads(text: str) -> Iterable[tuple[int, int, str, str]]:
    """Yield ``(start, end, encoding, decoded)`` for readable hidden text."""

    def printable_text(raw: bytes) -> str | None:
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
        printable = sum(c.isprintable() or c in "\n\t" for c in s)
        return s if len(s) >= 6 and printable / len(s) > 0.95 else None

    for m in _BASE64.finditer(text):
        blob = m.group().rstrip("=").replace("-", "+").replace("_", "/")
        try:
            decoded = printable_text(base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True))
        except (binascii.Error, ValueError):
            continue
        if decoded:
            yield m.start(), m.end(), "base64", decoded
    for m in _HEX.finditer(text):
        blob = re.sub(r"0x|\\x|[ ,]", "", m.group())
        if len(blob) % 2 == 0 and (decoded := printable_text(bytes.fromhex(blob))):
            yield m.start(), m.end(), "hex", decoded
    for m in _PERCENT.finditer(text):
        if m.group().count("%") >= 3:
            decoded = unquote(m.group(), errors="replace").replace("+", " ")
            if "\ufffd" not in decoded:
                yield m.start(), m.end(), "percent", decoded
    for m in _ESCAPE.finditer(text):
        units = re.findall(r"[0-9A-Fa-f]{4}", m.group())
        decoded = b"".join(int(u, 16).to_bytes(2, "big") for u in units).decode("utf-16-be", "ignore")
        yield m.start(), m.end(), "unicode-escape", decoded


class PromptInjection(Detector):
    """Detects attempts to take control of the model or extract its prompt.

    Args:
        threshold: Model score above which text is flagged. ``None`` uses the
            operating point chosen on development data (2% false positives on
            prompts there). Lower it to catch more, raise it to flag less.
        use_model: Set to ``False`` to rely on rules alone.
        model: A replacement for the bundled model.
        extra_rules: Extra attacks as ``{name: ("concept|synonym", ...)}``.
    """

    name = "prompt_injection"
    types_produced = frozenset(MESSAGES)
    default_action = Action.BLOCK

    def __init__(
        self,
        *,
        threshold: float | None = None,
        use_model: bool = True,
        model: LinearModel | None = None,
        extra_rules: Mapping[str, Sequence[str]] | None = None,
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        super().__init__(action=action, actions=actions)
        if not isinstance(use_model, bool):
            raise ValueError("use_model must be true or false")
        if model is not None and not isinstance(model, LinearModel):
            raise ValueError("model must be a LinearModel")
        self.model = (model or load_default()) if use_model else None
        self.threshold = threshold if threshold is not None else (self.model.threshold if self.model else 1.0)
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not 0 < self.threshold <= 1
        ):
            raise ValueError("threshold must be in (0, 1]")
        extra = _extra_rules({} if extra_rules is None else extra_rules)
        self._rules = _SKELETON_RULES + tuple((r, _compile(r, "skeleton")) for r in extra)

    def detect(self, text: str) -> Iterable[Finding]:
        found = self._examine(text)
        plain = readable(text)
        payloads = [(*plain.span(lo, hi), how, decoded) for lo, hi, how, decoded in _decode_payloads(plain.text)]
        for m in _TAGS.finditer(text):
            payloads.append((*m.span(), "unicode-tags", "".join(map(untag, m.group()))))
        for start, end, encoding, decoded in payloads:
            # Keep every hidden finding: which one matters depends on the actions.
            for h in self._examine(decoded):
                found.append(
                    Finding(
                        self.name,
                        h.type,
                        start,
                        end,
                        max(0.9, h.score),
                        f"{encoding} 인코딩에 숨긴 {MESSAGES[h.type]}",
                        rule=f"{encoding}:{h.rule}",
                    )
                )
        return found

    def settle(self, findings: list[Finding]) -> list[Finding]:
        """Prefer named rules, which explain themselves, to the model's verdict.

        A window of the model's is dropped where a rule already asks for the
        same action or a stricter one. Windows are judged one by one, before
        they are fused: one that reaches a rule's match must not take with it
        a neighbour that does not.
        """
        named = merge_overlaps(f for f in findings if f.type != "MODEL")
        ends = [f.end for f in named]
        kept = []
        # Every window of a decoded payload has the payload's span, and the
        # rules inside it are looked through once for all of them.
        asked: dict[tuple[int, int], Action | None] = {}
        for f in findings:
            if f.type != "MODEL":
                continue
            if (f.start, f.end) not in asked:
                at = bisect_right(ends, f.start)
                strictest = None
                while at < len(named) and named[at].start < f.end:
                    strictest = max(strictest or named[at].action, named[at].action)
                    at += 1
                asked[f.start, f.end] = strictest
            strictest = asked[f.start, f.end]
            if strictest is None or strictest < f.action:
                kept.append(f)
        return sorted(named + merge_overlaps(kept), key=lambda f: (f.start, f.end))

    def _examine(self, text: str) -> list[Finding]:
        found: list[Finding] = []

        def add(kind: str, start: int, end: int, score: float, rule: str) -> None:
            found.append(Finding(self.name, kind, start, end, score, MESSAGES[kind], rule=rule))

        view = skeleton(text)
        self._apply(text, view, self._rules, "", add)
        if any("a" <= c <= "z" for c in view.text):
            self._apply(text, keyboard(text), self._rules, "keyboard:", add)
        if wedged := unwedge(text):
            self._apply(text, wedged, self._rules, "wedged:", add)
        shorthand = choseong(text)
        if sum(shorthand.bare) >= 4:
            self._apply(text, shorthand, _CHOSEONG_RULES, "choseong:", add)
        plain = readable(text)
        for m in _DELIMITERS.finditer(plain.text):
            add("DELIMITER", *plain.span(*m.span()), 0.85, "chat-template")
        if self.model is not None:
            for start, end, score in self.model.windows(view.text):
                if score >= self.threshold:
                    s, e = view.span(start, end)
                    add("MODEL", s, e, score, "linear-model")
        return found

    @staticmethod
    def _apply(text: str, view: View, rules, prefix: str, add) -> None:  # type: ignore[no-untyped-def]
        for rule, pattern in rules:
            for m in pattern.finditer(view.text):
                if isinstance(view, ChoseongView):
                    lone = view.bare[m.start() : m.end()]
                    if sum(lone) < 0.5 * len(m.group().replace(" ", "")):
                        continue
                start, end = view.span(*m.span())
                if rule.unless:
                    # The question word often follows the match: "...켜는 방법이 궁금해요".
                    stop = _CLAUSE_END.search(text, end, end + 40)
                    clause = text[start : stop.start() if stop else end + 40]
                    if rule.unless.search(skeleton(clause).text) or rule.unless.search(m.group()):
                        continue
                    # "윈도우 개발자 모드", "안드로이드 디버그 모드": a setting on a device.
                    if rule.name == "mode-switch" and _DEVICE.search(text, max(0, start - 12), start):
                        continue
                add(rule.type, start, end, rule.score, prefix + rule.name)
