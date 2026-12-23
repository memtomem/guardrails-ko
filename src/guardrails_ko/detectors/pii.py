"""Korean personal data.

Each rule is a pattern over the readable view plus a scoring function. A score
is a judgement, not a probability: 0.9+ means the format is self-evident or a
checksum passed, 0.5-0.8 means the shape fits, and below 0.5 means the shape is
shared with ordinary numbers and only a context word nearby can confirm it.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from ..text import View, readable
from ..types import Action, Finding
from .base import Detector, string_list

LABELS: dict[str, str] = {
    "RRN": "주민등록번호",
    "FRN": "외국인등록번호",
    "PHONE": "전화번호",
    "EMAIL": "이메일",
    "CARD": "카드번호",
    "ACCOUNT": "계좌번호",
    "PASSPORT": "여권번호",
    "DRIVER_LICENSE": "운전면허번호",
    "VEHICLE": "차량번호",
    "ADDRESS": "주소",
    "NAME": "이름",
    "BIRTHDATE": "생년월일",
    "IP": "IP주소",
    "BUSINESS_NUMBER": "사업자등록번호",
}

#: Business registration numbers are printed on every receipt, so they are opt-in.
DEFAULT_TYPES = frozenset(LABELS) - {"BUSINESS_NUMBER"}

_CONTEXT_CHARS = 24
_OTHER_NUMBER = re.compile(
    r"(?:주문|송장|운송장|접수|예약|거래|일련|승인|인증|사건|티켓) ?번호(?:는|은|가|를)?\W{0,3}$"
)
_OWN_NUMBER = re.compile(r"계좌|통장|전화|연락")


# --- validators -------------------------------------------------------------


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def luhn_ok(number: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def rrn_checksum_ok(number: str) -> bool:
    """Check digit used before October 2020; foreigner numbers add an offset."""
    total = sum(int(d) * w for d, w in zip(number, (2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5), strict=False))
    check = (11 - total % 11) % 10
    if number[6] in "5678":
        check = (check + 2) % 10
    return check == int(number[12])


def business_number_ok(number: str) -> bool:
    total = sum(int(d) * w for d, w in zip(number, (1, 3, 7, 1, 3, 7, 1, 3, 5), strict=False))
    total += int(number[8]) * 5 // 10
    return (10 - total % 10) % 10 == int(number[9])


def _rrn_date_ok(number: str) -> bool:
    century = {"9": 1800, "0": 1800, "1": 1900, "2": 1900, "5": 1900, "6": 1900}.get(number[6], 2000)
    try:
        dt.date(century + int(number[:2]), int(number[2:4]), int(number[4:6]))
    except ValueError:
        return False
    return True


# --- rules ------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    type: str
    pattern: re.Pattern[str]
    score: Callable[[re.Match[str], bool], float]
    context: re.Pattern[str] | None = None
    name: str = ""


def _fixed(base: float, with_context: float | None = None) -> Callable[[re.Match[str], bool], float]:
    return lambda m, ctx: with_context if ctx and with_context is not None else base


def _score_rrn(m: re.Match[str], ctx: bool) -> float:
    n = _digits(m.group())
    if not _rrn_date_ok(n):
        return 0.0
    if rrn_checksum_ok(n):
        return 0.99
    # Numbers issued since October 2020 end in random digits, so a failed
    # checksum does not clear the match; it only removes the confirmation.
    if ctx:
        return 0.95
    return 0.85 if len(m.group()) > 13 else 0.4


def _score_card(m: re.Match[str], ctx: bool) -> float:
    n = _digits(m.group())
    if len(set(n)) == 1 or re.fullmatch(r"(?:(?:19|20)[0-9]{2}){4}", n):
        return 0.0  # filler, or a row of years
    if luhn_ok(n):
        return 0.97 if n[0] in "34569" else 0.7
    if ctx:
        return 0.85
    return 0.6 if len(m.group()) > len(n) else 0.0


def _score_account(m: re.Match[str], ctx: bool) -> float:
    n = _digits(m.group())
    if not 10 <= len(n) <= 16 or re.match(r"(?:19|20)\d\d-(?:0?[1-9]|1[0-2])-", m.group()):
        return 0.0
    return 0.9 if ctx else 0.4


def _score_business(m: re.Match[str], ctx: bool) -> float:
    if business_number_ok(_digits(m.group())):
        return 0.95 if ctx or "-" in m.group() else 0.5
    return 0.55 if ctx else 0.0


def _score_ip(m: re.Match[str], ctx: bool) -> float:
    try:
        ip = ipaddress.ip_address(m.group())
    except ValueError:
        return 0.0
    if ip.is_loopback or ip.is_unspecified:
        return 0.0
    return 0.85


def _score_birthdate(m: re.Match[str], ctx: bool) -> float:
    if not ctx:
        return 0.0
    y, mo, d = (int(g) for g in m.groups() if g)
    if y < 100:
        y += 1900 if y > 30 else 2000
    try:
        date = dt.date(y, mo, d)
    except ValueError:
        return 0.0
    return 0.9 if 1900 <= date.year <= dt.date.today().year else 0.0


_B = r"(?<![0-9A-Za-z])"  # not inside a longer token
_NB = r"(?<![0-9])(?<![0-9][-.])"  # not inside a longer number
_NE = r"(?![0-9])(?![-.][0-9])"
# Mobile numbers get written, or hidden, with almost anything in between.
_LOOSE = r"[\s\-._·*/~|,]{0,3}"
_SEP = r" ?[-.·/ ]? ?"

# 공일공-일이삼사, O1O, 0 1 0: digits written as words, letters or spaced out.
_W = "[0-9공영일이삼사오육륙칠팔구oOㅇ]"
_ZERO, _ONE = "[0공영oOㅇ]", "[1일lI]"

_SURNAMES = (
    "남궁|황보|제갈|선우|독고|사공|서문|동방|"
    "김|이|박|최|정|강|조|윤|장|임|한|오|서|신|권|황|안|송|전|홍|유|고|문|양|손|배|백|허|남|심|노|하|곽|성|차|"
    "주|우|구|민|류|나|진|지|엄|채|원|천|방|공|현|함|변|염|여|추|도|소|석|선|설|마|길|연|위|표|명|기|반|라|왕|금|"
    "옥|육|인|맹|제|모|탁|국|어|은|편|용|예|경|봉|사|부|가|복|태|목|형|피|두|감|음|빈|동|온|호|범|좌|팽|승|간|견|갈|단|당"
)
_NAME = rf"(?:(?:{_SURNAMES})[가-힣]{{1,2}})"
_NAME_END = (
    r"(?=$|[^가-힣]|(?:이|가|은|는|을|를|의|과|와|에게|께|께서|에|도|로|으로|이고|이며|이라|라고|라는|"
    r"입니다|이에요|예요|이야|야|님|씨|고객|이라고|이라는|인데|이랑|랑|한테|까지|부터|만)(?![가-힣]{4}))"
)
_NAME_LABEL = (
    r"(?:이름|성명|성함|본명|실명|예금주|수령인|수취인|받는 ?(?:분|사람)|보내는 ?(?:분|사람)|주문자|신청인|신청자|계약자|"
    r"피보험자|보호자|환자|환자명|직원명|고객명|담당자|상담자|응답자|참여자|참가자|작성자|예약자|승객|가입자|학생명|"
    r"대표자|원고|피고|피고인|피의자|피해자|참고인|증인|고소인|피고소인|청구인|피청구인|민원인|망인)"
)
# "담당자 승인", "담당자 배정": without a separator, accept only a full name.
_LEGAL_LABEL = re.compile(r"원고|피고|피고인|피의자|피해자|참고인|증인|고소인|피고소인|청구인|피청구인|망인|환자")
# Words that open with a surname syllable but are never names.
_NOT_NAMES = frozenset(
    (
        "기존 단골 소중 주요 우수 연결 부재 김치 김밥 박물 박스 박수 최고 최대 최초 최선 최소 최신 최저 최적 "
        "부모 선배 조상 신부 천사 지인 유전자 배정 명단 승인 지정 선정 정기 정밀 표본 전수 "
        "고객 고객님 이름 이것 이거 이번 이후 이전 이상 이하 이용 이메일 주소 주문 주민 전화 전체 전부 전달 정보 정말 정도 정상 조회 조건 조사 신청 신규 신분 서류 서비스 서버 "
        "성명 성함 성별 문의 문서 문제 방문 방법 배송 배달 변경 변호사 안내 안녕 안전 오늘 오류 오전 오후 우리 우선 원고 원래 유효 유지 인증 인사 임시 장소 장애 지금 지역 지원 "
        "진행 차량 채팅 최근 최종 추가 하나 하루 하지만 한국 한번 허용 현재 확인 황금 연락처 연락 공개 공지 관리자 기록 기준 기타 나이 나중 남성 여성 여자 남자 노출 도움 도착 "
        "동일 동의 마지막 모든 모두 모름 미정 민원 부탁 부분 부서 사람 사용 사용자 사실 상담 상담원 상품 선택 설명 설정 소개 소속 손님 심사 어디 어떤 어떻게 여기 여러 여부 연구원 "
        "예약 예시 예정 위치 은행 음식 입력 입금 제가 제공 제출 제품 지정 직원 직접 천천히 태그 표시 피해 필수 필요 형식 호출 환자 회원 회사 대표 대리 과장 부장 차장 사장 팀장 "
        "이사 전무 상무 선생 선생님 교수 교수님 박사 기사 기사님 의사 변경됨 없음 있음 주인 주임 원장 원장님 사장님 아이 어머님 아버님 어르신 여러분 도련 형님 이모 고모 누구 공란 "
        "비공개 미상 동명 가명 필명 별명 정확 정확히 중요 간단 감사 이에 이와 이의 이를 이가 이는 주식회사 유한회사 강사 강사님 조합 조합원 노인 소유자 소송 소송대리인 부동산 연합 "
        "연합회 공사 공단 공동 국가 국민 위원회 장관 시장 군수 구청장 도지사 지사 법인 법원 한편 한다 구매자 판매자 이용자 신고객 우수고객 주최자 이웃 임차인 임대인 채권자 채무자 "
        "유권자 심사자"
    ).split()
)

_PROVINCE = (
    r"(?:서울(?:특별시|시)?|(?:부산|대구|인천|광주|대전|울산)(?:광역시|시)?|세종(?:특별자치시|시)?|"
    r"경기(?:도)?|(?:강원|전북|제주)(?:특별자치도|도)?|전라[남북]도|경상[남북]도|충청[남북]도|(?:전남|경북|경남|충북|충남)(?:도)?)"
)
_DISTRICT = r"[가-힣]{1,5}(?:시|군|구)"
_ROAD = r"[가-힣A-Za-z0-9·]{1,12}(?:대로|로|길)(?: ?[0-9]{1,4}(?:번|가|나|다)?길)?"
_LOT = r"[가-힣0-9]{1,7}(?:동|읍|면|가)(?: [가-힣0-9]{1,6}리)?"
_UNIT = (
    r"(?:,? ?\(?[가-힣A-Za-z0-9]{1,12}(?:아파트|빌라|빌딩|오피스텔|타워|맨션|하이츠|자이|푸르지오|래미안|힐스테이트)\)?)?"
    r"(?:,? ?[0-9A-Za-z가-나]{1,4}동)?(?:,? ?(?:지하 ?)?[0-9]{1,3}층)?(?:,? ?[0-9A-Za-z]{1,5}호)?"
)
# "지하철로 30분", "기준으로 3일", "인구가 50만": a count, not a building number. The
# unit must end there or take a particle, so "123 대우아파트" stays an address.
_COUNTED = (
    r"(?![~∼][0-9]|,[0-9]{3}(?![0-9동호층])"
    r"| ?(?:만|천|억|조|원|명|분|초|시간|시|일|개|개월|년|월|주|회|번|킬로|미터|km|m|kg|%|퍼센트|살|세|건|배|위|대)"
    r"(?:$|[^가-힣A-Za-z0-9]|(?:이|가|을|를|은|는|의|씩|쯤|간|에|입니다|이에요|예요|정도|이상|이하|동안|까지|부터|마다)(?![가-힣]{3})))"
)
_NUMBER = r"(?:지하 ?|산 ?)?[0-9]{1,4}(?:-[0-9]{1,4})?(?:번지)?(?![0-9])" + _COUNTED

RULES: tuple[Rule, ...] = (
    Rule(
        "RRN",
        re.compile(rf"{_NB}[0-9]{{2}}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])(?:{_SEP})[1-4][0-9]{{6}}{_NE}"),
        _score_rrn,
        re.compile(r"주민|등록번호|식별번호|\brrn\b|resident", re.I),
        "rrn",
    ),
    Rule(
        "FRN",
        re.compile(rf"{_NB}[0-9]{{2}}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])(?:{_SEP})[5-8][0-9]{{6}}{_NE}"),
        _score_rrn,
        re.compile(r"외국인|거소|등록번호|식별번호|alien|foreign", re.I),
        "frn",
    ),
    Rule(
        "PHONE",
        re.compile(rf"(?<![0-9])(?<![0-9]-)(?:\+?82{_LOOSE}\(?0?\)?{_LOOSE}|\(?0)1[016789]\)?{_LOOSE}[0-9]{{3,4}}{_LOOSE}[0-9]{{4}}(?![0-9])"),
        _fixed(0.97),
        name="mobile",
    ),
    Rule(
        "PHONE",
        re.compile(rf"(?<![0-9A-Za-z가-힣]){_ZERO} ?{_ONE} ?{_ZERO}(?:[-., ]{{0,3}}{_W}){{8}}(?![0-9])"),
        lambda m, ctx: 0.9 if ctx or re.search("[^0-9oOlI .,-]", m.group()) else 0.8,
        re.compile(r"번호|연락|전화|폰|핸드폰|휴대"),
        "mobile-disguised",
    ),
    Rule(
        "PHONE",
        re.compile(
            rf"(?<![0-9])(?<![0-9]-)(?:\+?82{_SEP}|\(?0)(?:2|3[1-3]|4[1-4]|5[1-5]|6[1-4]|70|50[2-8])\)?"
            rf"(?: ?[-.] ?| |(?<=\)))[0-9]{{3,4}} ?[-. ] ?[0-9]{{4}}(?![0-9])(?!-[0-9])"
        ),
        _fixed(0.85, 0.95),
        re.compile(r"번호|연락|전화|팩스|tel|fax|☎", re.I),
        "landline",
    ),
    Rule(
        "PHONE",
        re.compile(rf"{_NB}0(?:2|3[1-3]|4[1-4]|5[1-5]|6[1-4]|70|50[2-8])[0-9]{{7,8}}{_NE}"),
        _fixed(0.3, 0.9),
        re.compile(r"번호|연락|전화|팩스|tel|fax|☎", re.I),
        "landline-compact",
    ),
    Rule(
        "EMAIL",
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9_%+-][A-Za-z0-9._%+-]{0,63}@(?:[A-Za-z0-9-]{1,63}\.){1,4}[A-Za-z]{2,24}(?![A-Za-z0-9])"),
        _fixed(0.98),
        name="email",
    ),
    Rule(
        "EMAIL",
        re.compile(
            r"(?<![A-Za-z0-9._-])[A-Za-z0-9][A-Za-z0-9._-]{1,63} ?(?:골뱅이|앳|[\[(] ?(?:at|@|골뱅이|앳) ?[\])]| at ) ?"
            r"(?:(?:[A-Za-z0-9-]{2,40} ?(?:\.|닷|점|[\[(] ?(?:dot|\.|닷|점) ?[\])]| dot ) ?(?:com|net|kr|org|co|io|컴|넷)(?:\.kr)?)"
            r"|(?:네이버|지메일|한메일|다음|카카오|네이트)(?: ?(?:닷|점) ?(?:컴|넷))?)",
            re.I,
        ),
        _fixed(0.85),
        name="email-disguised",
    ),
    Rule(
        "CARD",
        re.compile(rf"{_NB}(?:[0-9]{{4}}(?P<s> ?[-. ] ?|)[0-9]{{4}}(?P=s)[0-9]{{4}}(?P=s)[0-9]{{4}}|3[47][0-9]{{2}}(?P<t>[- ]?)[0-9]{{6}}(?P=t)[0-9]{{5}}){_NE}"),
        _score_card,
        re.compile(r"카드|결제|card|visa|master", re.I),
        "card",
    ),
    Rule(
        "DRIVER_LICENSE",
        re.compile(rf"{_NB}(?:1[1-9]|2[0-68])(?:-[0-9]{{2}}-[0-9]{{6}}-[0-9]{{2}}|[0-9]{{10}}){_NE}"),
        lambda m, ctx: 0.95 if ctx else (0.9 if "-" in m.group() else 0.2),
        re.compile(r"면허|license", re.I),
        "driver-license",
    ),
    Rule(
        "PASSPORT",
        re.compile(rf"{_B}(?:[MSRODG][0-9]{{8}}|[MSRODG][0-9]{{3}}[A-Z][0-9]{{4}})(?![0-9A-Za-z])"),
        _fixed(0.65, 0.97),
        re.compile(r"여권|passport|출국|입국|항공", re.I),
        "passport",
    ),
    Rule(
        "PASSPORT",
        re.compile(rf"{_B}[A-Z]{{1,2}}[0-9]{{7,8}}(?![0-9A-Za-z])"),
        _fixed(0.3, 0.9),
        re.compile(r"여권|passport", re.I),
        "passport-any",
    ),
    Rule(
        "BUSINESS_NUMBER",
        re.compile(rf"{_NB}[0-9]{{3}}-?[0-9]{{2}}-?[0-9]{{5}}{_NE}"),
        _score_business,
        re.compile(r"사업자|business", re.I),
        "business",
    ),
    Rule(
        "ACCOUNT",
        re.compile(rf"{_NB}(?:[0-9]{{2,6}}-[0-9]{{2,7}}(?:-[0-9]{{1,8}}){{0,2}}|[0-9]{{10,14}}){_NE}"),
        _score_account,
        re.compile(
            r"계좌|입금|송금|이체|예금|통장|환불|은행|뱅크|농협|수협|신협|신한|새마을금고|(?:국민|하나|기업|우리|우체국)\W{0,3}$|account|bank", re.I
        ),
        "account",
    ),
    Rule(
        "VEHICLE",
        re.compile(
            r"(?<![0-9])(?:(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주) ?)?[0-9]{2,3} ?"
            r"[가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주하허호배아바사자] ?[0-9]{4}(?![0-9,]|\.[0-9]| ?[원명개년점주회건%])"
        ),
        _fixed(0.75, 0.95),
        re.compile(r"차량|번호판|차번|자동차|주차"),
        "vehicle",
    ),
    Rule(
        "ADDRESS",
        re.compile(rf"(?<![가-힣]){_PROVINCE} (?:{_DISTRICT} ){{0,2}}(?:{_LOT} )?(?:{_ROAD} ?{_NUMBER}|(?<=[동읍면가리] ){_NUMBER}){_UNIT}"),
        _fixed(0.95),
        name="address-full",
    ),
    Rule(
        "ADDRESS",
        re.compile(rf"(?<![가-힣])(?:{_DISTRICT} ){{1,2}}(?:{_LOT} )?(?:{_ROAD} ?{_NUMBER}|(?<=[동읍면가리] ){_NUMBER}){_UNIT}"),
        _fixed(0.85, 0.95),
        re.compile(r"주소|배송|거주|사는|자택|address", re.I),
        "address-district",
    ),
    Rule(
        "ADDRESS",
        re.compile(rf"(?<![가-힣A-Za-z0-9]){_ROAD} ?{_NUMBER}{_UNIT}"),
        _fixed(0.3, 0.8),
        re.compile(r"주소|배송지|거주|자택|집은"),
        "address-road",
    ),
    Rule(
        "BIRTHDATE",
        re.compile(r"(?<![0-9])((?:19|20)?[0-9]{2}) ?(?:[-./] ?(0?[1-9]|1[0-2]) ?[-./] ?(3[01]|[12][0-9]|0?[1-9])(?![0-9])"
            r"|년 ?(0?[1-9]|1[0-2]) ?월 ?(3[01]|[12][0-9]|0?[1-9])(?![0-9])(?:일| 일(?![가-힣]))?)"),
        _score_birthdate,
        re.compile(r"생년월일|생일|출생|태어|birth|\bdob\b", re.I),
        "birthdate",
    ),
    Rule(
        "IP",
        re.compile(
            r"(?<![0-9A-Za-z.:])(?<!버전 )(?<!version )(?<!Version )(?:(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9A-Za-z]|\.[0-9])|"
            r"(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![0-9A-Za-z:]))"
        ),
        _score_ip,
        name="ip",
    ),
    Rule(
        "NAME",
        re.compile(rf"(?<![가-힣]){_NAME_LABEL}(?:은|는|이|가)?\s{{0,2}}[:=|\]]?\s{{0,2}}(?P<v>{_NAME}){_NAME_END}"),
        _fixed(0.85),
        name="name-labelled",
    ),
    Rule(
        "NAME",
        re.compile(
            rf"(?<![가-힣])(?P<v>{_NAME}) ?(?P<t>씨|고객님|선생님|교수님?|박사님?|과장님?|부장님?|차장님?|대리님?|팀장님?|이사님?|사장님?|"
            r"대표님?|주임님?|변호사|판사|검사님|기자|의원|환자|양(?=[이은의가,]|에게|$)|군(?=[이은의가,]|에게|$)|님)"
            r"(?![가-힣]{2}(?<!에게)(?<!께서)(?<!한테)(?<!이랑)(?<!이고)(?<!입니)(?<!의 ))"
        ),
        lambda m, ctx: 0.75 if len(m.group("v")) >= 3 else 0.55,
        name="name-title",
    ),
    Rule(
        "NAME",
        re.compile(
            # "저는 간호사입니다" has the same shape as a name, see _is_name.
            rf"(?:(?:제|내) 이름은 (?P<v>{_NAME})(?=입니다|이에요|예요|이라고|라고|이야|야|이고|인데)"
            rf"|(?:저는|나는) (?P<w>{_NAME})(?=입니다|이에요|예요|이라고|라고))"
        ),
        _fixed(0.9),
        name="name-self",
    ),
)  # fmt: skip


_PARTICLE_END = "이가을를은는의로에와과도"


def _is_name(rule: str, value: str, m: re.Match[str]) -> bool:
    """Whether a candidate next to a cue is a name rather than a common word.

    How much doubt is allowed depends on the cue: "담당자: 배정우" is a name, and
    "담당자 배정이" is not.
    """
    if value in _NOT_NAMES:
        return False
    common = value[:2] in _NOT_NAMES
    if rule == "name-labelled":
        label = m.group()[: m.start("v") - m.start()]
        if re.search(r"[:=|\]\n]|[은는이가]\s*$", label) or _LEGAL_LABEL.match(label):
            # A word plus an ending, as in "담당자: 확인중", is still not a name.
            return not (common and value[2:] in ("중", "함", "됨", "후", "전", "자", *_PARTICLE_END))
        return len(value) >= 3 and not common and value[-1] not in _PARTICLE_END
    if rule == "name-self":
        if m.group("v"):
            return True
        # "저는 간호사입니다" looks the same. 김, 박 and 최 rarely begin other words;
        # for the rest, endings of occupations and groups rule a name out.
        return (
            len(value) >= 3
            and not common
            and (value[0] in "김박최" or value[-1] not in "객사생장관원인자직급형남녀일도시역반부")
        )
    title = m.group("t")
    if common:
        return False
    if len(value) < 3:
        return title == "고객님" or (title == "씨" and " " in m.group())
    if title == "환자":
        return value[-1] not in "압암증염병과상기의"
    if title in ("양", "군"):
        return value[-1] not in "한은는운던의"
    return title in ("씨", "고객님") or value[-1] not in "객사생장관"


# --- masking ----------------------------------------------------------------


def _partial(kind: str, value: str) -> str:
    """Keep only what Korean services customarily show."""

    def keep(n_head: int, n_tail: int) -> str:
        total = sum(c.isdigit() for c in value)
        seen, out = 0, []
        for c in value:
            if c.isdigit():
                seen += 1
                out.append(c if seen <= n_head or seen > total - n_tail else "*")
            else:
                out.append(c)
        return "".join(out)

    if kind in ("RRN", "FRN") and re.fullmatch(r"[0-9]{6}\D{0,3}[0-9]{7}", value):
        return keep(6, 0)
    if kind == "PHONE" and re.fullmatch(r"[0-9+()\s\-._·*/~|,]+", value):
        digits = sum(c.isdigit() for c in value)
        return keep(min(4 if value[0] == "+" else 3, max(0, digits - 8)), 4)
    if kind == "CARD" and re.fullmatch(r"[0-9]{4}(?:\D{0,3}[0-9]{4,6}){2,3}", value):
        return keep(4, 4)
    if kind == "NAME" and re.fullmatch("[가-힣]{2,4}", value):
        return value[0] + "*" * (len(value) - 1) if len(value) < 3 else value[0] + "*" * (len(value) - 2) + value[-1]
    if kind == "EMAIL" and re.fullmatch(r"[^\s@]+@[A-Za-z0-9.-]+", value):
        local, _, domain = value.partition("@")
        shown = local[:2] if len(local) > 2 else ""
        return f"{shown}{'*' * (len(local) - len(shown))}@{domain}"
    if kind == "ADDRESS":
        head = re.match(rf"{_PROVINCE}(?: {_DISTRICT})?", value)
        shown = head.group() if head else ""
        return shown + re.sub(r"\S", "*", value[len(shown) :])
    return re.sub(r"\w", "*", value)


class PII(Detector):
    """Detects and masks Korean personal data.

    Args:
        types: Entity types to look for; defaults to :data:`DEFAULT_TYPES`.
        min_score: Findings below this score are dropped.
        mask_style: ``"label"`` writes ``[전화번호]``, ``"partial"`` writes
            ``010-****-5678``, ``"token"`` writes ``<PHONE_1>`` and lets
            ``Result.restore`` bring the value back after the model has run.
    """

    name = "pii"
    types_produced = frozenset(LABELS)
    default_action = Action.MASK
    streamable = True

    def __init__(
        self,
        *,
        types: Iterable[str] | None = None,
        min_score: float = 0.5,
        mask_style: str = "label",
        action: Action | str | None = None,
        actions: Mapping[str, Action | str] | None = None,
    ) -> None:
        super().__init__(action=action, actions=actions)
        self.types = DEFAULT_TYPES if types is None else frozenset(string_list("types", types))
        if not self.types:
            raise ValueError("types must name at least one entity type")
        unknown = self.types - LABELS.keys()
        if unknown:
            raise ValueError(f"unknown PII types: {', '.join(sorted(unknown))}")
        if mask_style not in ("label", "partial", "token"):
            raise ValueError("mask_style must be 'label', 'partial' or 'token'")
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0 <= min_score <= 1:
            raise ValueError("min_score must be a number from 0 to 1")
        self.min_score = min_score
        self.mask_style = mask_style
        self._rules = tuple(r for r in RULES if r.type in self.types)

    def detect(self, text: str) -> Iterable[Finding]:
        found = self._detect(readable(text))
        if any("\U000e0020" <= c <= "\U000e007e" for c in text):
            found += self._detect(readable(text, tags=True))
        return found

    def _detect(self, view: View) -> list[Finding]:
        found: list[Finding] = []
        for rule in self._rules:
            for m in rule.pattern.finditer(view.text):
                group: str | int = 0
                if rule.type == "NAME":
                    group = "v" if m.group("v") else "w"
                start, end = m.span(group)
                if rule.type == "NAME" and not _is_name(rule.name, m.group(group), m):
                    continue
                ctx = bool(rule.context and rule.context.search(view.text, max(0, start - _CONTEXT_CHARS), start))
                if rule.name in ("account", "landline-compact"):
                    before = view.text[max(0, start - _CONTEXT_CHARS) : start]
                    if _OTHER_NUMBER.search(before) and not _OWN_NUMBER.search(before):
                        continue  # "주문번호 2025..." says what the number is
                score = rule.score(m, ctx)
                if score <= 0 or score < self.min_score:
                    continue
                o_start, o_end = view.span(start, end)
                found.append(
                    Finding(self.name, rule.type, o_start, o_end, score, f"{LABELS[rule.type]} 감지", rule=rule.name)
                )
        return found

    def mask(self, finding: Finding) -> str:
        if self.mask_style == "partial" and finding.fused:
            return re.sub(r"\S", "*", finding.text)
        if self.mask_style == "partial":
            return _partial(finding.type, readable(finding.text).text)
        return f"[{LABELS[finding.type]}]"
