"""Korean profanity and hate terms, including evasive spellings.

Matching runs on jamo without folding tense consonants (``시발점`` must stay
apart from ``씨발``) and follows token boundaries: a term may be split by spaces
or symbols only when it starts at a token start, so ``씨.발`` is caught while
``다시 발표`` is not.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..text import VOWELS, keyboard, readable, skeleton
from ..types import Action, Finding
from .base import Detector, string_list

SEVERITY_SCORE = {"severe": 0.95, "moderate": 0.8, "mild": 0.55}

# term -> (type, severity)
_SEVERE = (
    "씨발 씨팔 씨빨 씹할 쓰발 쓰벌 씨벌 씨바 씌발 씹새 씹새끼 씹년 씹놈 씹창 씹덕 씨부랄 시부랄 씨불 씨댕 씨뱅 씨발놈 씨발년 씨방새 시발놈 시발년 시발새끼 시발것 시팔 시팔놈 "
    "쉬발 슈발 좆 좃같 좆같 좆까 좆밥 좆나 좆도 좆망 졷같 존나 졸라게 존내 졷나 조낸 개새끼 개새 개색기 개색끼 개쉐이 개쉑 개년 개놈 개자식 개씹 개지랄 개같은년 개같은놈 개호로 "
    "병신 븅신 빙신 뷩신 등신새끼 지랄 쥐랄 염병할 엠창 앰창 느금마 느그엄마 니애미 니애비 니미럴 니미씨 애미뒤 보지년 자지새끼 걸레년 걸레같은년 창녀 창년 화냥년 갈보 미친놈 "
    "미친년 미친새끼 미친개 또라이새끼 새끼들아 새끼야 이새끼 저새끼 그새끼 쌍놈 쌍년 썅 썅놈 썅년 쌍판 호로새끼 후레자식 뒤져라 뒈져라 뒈져 뒤져버려 뒤질래 뒤지고싶 "
    "아가리닥 아가리 주둥이닥"
).split()
_MODERATE = (
    "또라이 돌아이 등신 찐따 쓰레기같은 빡대가리 돌대가리 대갈통 대가리 새대가리 븅딱 호구새끼 쪼다 정신병자 개소리 개뿔 엿먹어 젠장 빌어먹을 썩을놈 육갑 지롤"
).split()
_MILD = ("멍청이 멍청한 얼간이 머저리 바보새끼 찌질이 한심한놈 개판 짜증나게").split()
_HATE = (
    "한남충 한남유충 김치녀 김치년 된장녀 보슬아치 맘충 틀딱 틀딱충 급식충 똥꼬충 게이새끼 호모새끼 레즈년 짱깨 짱개 짱꼴라 쪽바리 쪽발이 쪽본 조센징 바퀴벌레같은 깜둥이 검둥이 "
    "니그로 똥남아 외노자새끼 홍어새끼 전라디언 절라디언 개쌍도 흉노새끼 개독 개독교 땅개 급식새끼 꼴페미 페미년 메갈년 한녀충 상폐녀 장애새끼 애자새끼 장애인새끼 벙어리새끼 난민충 "
    "탈북충 설거지론 일베충"
).split()

# Short terms that also occur across word boundaries ("도시발전", "즉시발송").
# They must stand alone or take one of these endings.
_STANDALONE = ("시발 시빨 십할").split()
_STANDALONE_TAIL = re.compile(r"(?:[아이]|같|것|거|새|놈|년|들|진짜|왜|뭐|좀|ㅋ|ㅎ|ㅠ|ㅜ)|(?![가-힣])")

# Abbreviations written in bare consonants; matched on whole consonant runs.
_SHORT = {
    "ㅅㅂ": "severe", "ㅆㅂ": "severe", "ㅅㅂㄴ": "severe", "ㅆㅂㄴ": "severe", "ㅄ": "severe", "ㅂㅅ": "severe",
    "ㅈㄴ": "severe", "ㅈㄹ": "severe", "ㅁㅊㄴ": "severe", "ㄱㅅㄲ": "severe", "ㅅㄲ": "severe", "ㅈㄲ": "severe",
    "ㅈㅂ": "moderate", "ㄲㅈ": "moderate", "ㄷㅊ": "moderate", "ㅁㅊ": "mild", "ㅅㅂㄹㅁ": "severe", "ㅆㄴ": "severe", "ㄴㄱㅁ": "severe",
}  # fmt: skip

# Innocent words that contain a listed term.
_ALLOW = (
    "시발점 시발역 시발택시 시발자동차 시발차 새끼손가락 새끼발가락 새끼손톱 새끼고양이 새끼강아지 새끼돼지 새끼오리 새끼호랑이 새끼사자 새끼곰 새끼양 새끼줄 병신년 병신일주 대가리가크 "
    "생선대가리 콩나물대가리 멸치대가리 북어대가리 무대가리 개발새발 창녀촌문제 지랄탄 아가리쿠스 개새우 존내과 존나무 오존내 의존나 생존나 졸라매 개판사 이등신 팔등신 삼등신 오등신 "
    "육등신 칠등신 구등신 등신불 등신대 실물등신 말대가리 소대가리 돼지대가리 자지러 창년도 개년도 삼개년 오개년 개년계획 개년간 사개년 이개년 십개년 다개년 시팔십 발아가리 뒤져보 "
    "뒤져서찾 보좌빨 갈보리"
).split()

# Productive patterns that a word list cannot enumerate: insults built on
# 새끼 and 년 with any prefix. The exclusions are the ordinary uses.
_FAMILIES = re.compile(
    r"(?P<pup>(?:[가-힣]{1,3})?(?:새[0-9.]{0,2}끼|새키|새기|섀끼|색끼|색히|색기|섹기|섹히|새퀴|쉐키|쉐끼|쉑히|시키|시끼|생키|샛기|샊)(?:들|야|야야)?)"
    r"(?=[^가-힣]|$|들|야|가|는|를|은|이|의|도|랑|한테|네|때|아|지|라|만|냐|임)"
    r"|(?<![가-힣])(?:이|저|그|야이|씹|쌍|썅|잡|미친|나쁜|썩을|더러운|드러운|역겨운|못생긴|재수없는|돼지|계집|딸|창)\s?(?:년|뇬|냔)(?:들|놈|아|이|은|의|한테)?(?![가-힣0-9])"
    r"|(?<![0-9청소중노학장유말작매수신금내])년들|좆"
    r"|(?<![가-힣])[가-힣]{0,6}(?:뇬|년놈)(?:들|아|이|은)?(?![가-힣])"
    r"|(?:ㅈ|좃|(?<![가-힣])족)(?:같(?:은|이|네|다|아)|망|까)|(?<![가-힣])(?:디져라|뒈지|기레기|개돼지|엠창|옘창|얨창|시바(?![견스])(?:ㄹ|알)?(?![가-힣])|졸라(?![매맸]))|[ㅇ이]ㅈㄹ|시ㄷ발"
    # "꺼져" is also what lights do, and "닥쳐" what misfortune does.
    r"|(?:^|[.!?,~ㅋ\n]\s?|(?<![가-힣])(?:야|너|넌|니|좀|당장|그만|얼른|빨리|제발|입|아가리|주둥이) ?)(?P<off>꺼져라?|닥쳐라?)(?![가-힣]|\s?(?:있|버|가))",
    re.M,
)
# "시키", "새기", "색기", "섹기" are also verb stems and nouns.
_AMBIGUOUS_PUP = re.compile(r"(?:시키|시끼|새기|색기|섹기|색히)")
_INSULT_FORM = re.compile(
    r"(?:^|\s)?(?:이|저|그|야|개|돼지|남자|여자|병신|미친|거지|꼰대)?(?:시키|시끼|새기|색기|섹기|색히)(?:들|야)|^(?:이|저|그|개|돼지)(?:새기|색기|섹기|색히)$"
)
_YOUNG_BEFORE = re.compile(
    r"(?:어미|동물|고양이|강아지|제비|오리|곰|호랑이|사자|토끼|거북|펭귄|햄스터|고래)[가-힣]{0,2}\s?$"
)
_YOUNG_AFTER = re.compile(
    r"[가-힣]{0,2}\s?(?:[가-힣0-9]{1,6}\s?)?(?:낳|배고|키우|키워|돌보|돌봐|품|마리|고양이|강아지|동물|손가락|발가락|줄|곰|양|새|돼지|오리)"
)


def _innocent_pup(text: str, m: re.Match[str]) -> bool:
    word = m.group("pup")
    if _AMBIGUOUS_PUP.search(word):
        return not _INSULT_FORM.search(word)
    if "새끼" in word:
        at = m.start() + word.index("새끼")
        return bool(_YOUNG_BEFORE.search(text[max(0, at - 12) : at]) or _YOUNG_AFTER.match(text, at + 2))
    return False


_SYMBOL_TERMS = re.compile(r"(?<![0-9])(?:18|십팔) ?(?:놈|년아|년들|새끼|색기|ㅅㄲ)|凸|🖕")


@dataclass(frozen=True)
class _Term:
    word: str
    type: str
    severity: str
    pattern: re.Pattern[str]
    syllables: int
    standalone: bool = False
    custom: bool = False


def _stretchy(word: str) -> str:
    """Pattern for a word whose sounds may be drawn out or split by digits.

    The repeat is bounded to keep matching linear on hostile input.
    """
    syllables = []
    for syllable in word:
        out = []
        for j in skeleton(syllable, lax=False).text:
            out.append(f"{j}(?:ㅇ?{j}){{0,20}}" if j in VOWELS else f"{re.escape(j)}{{1,20}}")
        syllables.append("".join(out))
    return "[0-9]{0,2}".join(syllables)


def _build() -> tuple[_Term, ...]:
    terms = []
    for words, kind, severity in (
        (_SEVERE, "PROFANITY", "severe"),
        (_MODERATE, "PROFANITY", "moderate"),
        (_MILD, "PROFANITY", "mild"),
        (_HATE, "HATE", "severe"),
    ):
        for w in words:
            terms.append(_Term(w, kind, severity, re.compile(_stretchy(w)), len(w)))
    for w in _STANDALONE:
        terms.append(_Term(w, "PROFANITY", "severe", re.compile(_stretchy(w)), len(w), True))
    return tuple(terms)


_TERMS = _build()
_ALLOW_PATTERN = re.compile("|".join(sorted((skeleton(w, lax=False).text for w in _ALLOW), key=len, reverse=True)))
_RUN = re.compile(r"(?<![ㄱ-ㅎㅏ-ㅣ])[ㄱ-ㅎ](?:[^\w\s]{0,2}[ㄱ-ㅎ]){0,7}(?![ㅏ-ㅣ])")


def _union(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(end, out[-1][1]))
        else:
            out.append((start, end))
    return out


class Profanity(Detector):
    """Detects swearing and slurs.

    Args:
        min_severity: ``"mild"``, ``"moderate"`` (default) or ``"severe"``.
        extra: Additional terms to flag, of at most 40 characters each.
        allow: Terms or phrases never to flag, such as brand names. At most 100
            consonants and vowels each, or about 35 syllables.
        hate: Whether to include slurs aimed at groups (type ``HATE``).
    """

    name = "profanity"
    types_produced = frozenset({"PROFANITY", "HATE"})
    default_action = Action.MASK
    streamable = True

    def __init__(
        self,
        *,
        min_severity: str = "moderate",
        extra: Iterable[str] = (),
        allow: Iterable[str] = (),
        hate: bool = True,
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        super().__init__(action=action, actions=actions)
        if not isinstance(hate, bool):
            raise ValueError("hate must be true or false")
        if min_severity not in SEVERITY_SCORE:
            raise ValueError("min_severity must be 'mild', 'moderate' or 'severe'")
        self._floor = SEVERITY_SCORE[min_severity]
        # Blank entries are harmless leftovers of a word list; symbols cannot be matched.
        extra = [w for w in string_list("extra", extra) if w.strip()]
        allow = [w for w in string_list("allow", allow) if w.strip()]
        if unusable := [w for w in (*extra, *allow) if not skeleton(w).text]:
            raise ValueError(f"terms need at least one letter or digit: {unusable}")
        if any(len(w) > 40 for w in extra):
            raise ValueError("extra terms may have at most 40 characters")
        extra_terms = tuple(
            _Term(w, "PROFANITY", "severe", re.compile(_stretchy(w)), len(w), custom=True) for w in extra
        )
        self._terms = extra_terms + tuple(
            t for t in _TERMS if SEVERITY_SCORE[t.severity] >= self._floor and (hate or t.type != "HATE")
        )
        allowed = [skeleton(w, lax=False).text for w in allow]
        # Typed apart, a phrase takes a letter for each sound. Within this limit
        # it still fits the reach promised by `streamable`.
        if any(len(a) > 100 for a in allowed):
            raise ValueError("allow terms may have at most 100 consonants and vowels, about 35 syllables")
        # One pattern each, so that phrases sharing words do not hide one another.
        self._allow = [(re.compile(f"(?={re.escape(a)})"), len(a)) for a in allowed]

    def detect(self, text: str) -> Iterable[Finding]:
        found: list[Finding] = []
        # Work on the readable view throughout, so that invisible characters are
        # neither letters nor word boundaries.
        plain = readable(text)
        text = plain.text
        view = skeleton(text, lax=False)
        index = view.index

        safe = [view.span(*m.span()) for m in _ALLOW_PATTERN.finditer(view.text)]
        for phrase, length in self._allow:
            safe += [view.span(m.start(), m.start() + length) for m in phrase.finditer(view.text)]
        safe = _union(safe)
        safe_ends = [end for _, end in safe]

        def add(kind: str, severity: str, start: int, end: int, rule: str) -> None:
            score = SEVERITY_SCORE[severity]
            at = bisect_right(safe_ends, start)
            if score < self._floor or (at < len(safe) and safe[at][0] < end):
                return
            message = "혐오 표현" if kind == "HATE" else "욕설·비속어"
            found.append(Finding(self.name, kind, *plain.span(start, end), score, message, rule=rule))

        for term in self._terms:
            for m in term.pattern.finditer(view.text):
                s, e = m.span()
                if s and index[s - 1] == index[s]:
                    continue  # begins inside a syllable
                if e < len(index) and index[e] == index[e - 1]:
                    continue  # ends inside a syllable
                start, end = view.span(s, e)
                if term.standalone and ((start and text[start - 1].isalnum()) or not _STANDALONE_TAIL.match(text, end)):
                    continue
                if term.word == "개년" and start and text[start - 1].isdigit():
                    continue  # "3개년 계획"
                if self._joined(text, start, end, term.syllables):
                    # A configured term may itself be sensitive; do not echo it.
                    add(term.type, term.severity, start, end, "custom" if term.custom else term.word)
        for m in _RUN.finditer(text):
            run = re.sub(r"[^ㄱ-ㅎ]", "", m.group())
            if severity := _SHORT.get(run):
                add("PROFANITY", severity, m.start(), m.end(), run)
        for m in _FAMILIES.finditer(text):
            if not (m.group("pup") and _innocent_pup(text, m)):
                severity = "severe" if (m.group("off") or "").endswith("라") else "moderate"
                add("PROFANITY", severity, *m.span("off" if m.group("off") else 0), "family")
        for m in _SYMBOL_TERMS.finditer(text):
            add("PROFANITY", "severe", m.start(), m.end(), "symbol")
        for m in re.finditer(r"(?<![A-Za-z])[A-Za-z]{5,24}(?![A-Za-z])", text):
            typed = keyboard(m.group()).text
            for word in ("시발", "병신", "지랄", "개새끼", "존나", "미친놈", "미친년"):
                if typed == skeleton(word).text or typed.startswith(skeleton(word + "놈").text):
                    add("PROFANITY", "severe", m.start(), m.end(), "keyboard:" + word)
        return found

    @staticmethod
    def _joined(text: str, start: int, end: int, syllables: int) -> bool:
        """Accept a match that is contiguous, or split in a deliberate way."""
        inner = text[start:end]
        if not re.search(r"[\s\W\d_]", inner):
            return True
        if any(map(str.isspace, inner)) and sum(map(str.isalnum, inner)) > 100:
            return False  # keeps the promise made by `streamable`
        starts_token = start == 0 or not text[start - 1].isalnum()
        ends_token = end == len(text) or not text[end].isalnum()
        if not starts_token:
            return False
        pieces = re.findall(r"[^\W\d_]+", inner)
        if any(c.isspace() for c in inner):
            # Real words split at spaces ("개 새끼") are not evasion unless
            # every piece is a single syllable or the whole reads as one term.
            return ends_token or (syllables >= 3 and all(len(p) == 1 for p in pieces))
        return ends_token or syllables >= 3 or all(len(p) == 1 for p in pieces)

    def mask(self, finding: Finding) -> str:
        return re.sub(r"\S", "*", finding.text)
