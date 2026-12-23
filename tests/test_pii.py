"""Every number here is synthetic."""

import unicodedata

import pytest

from guardrails_ko import PII, KoreanGuard
from guardrails_ko.detectors.pii import business_number_ok, luhn_ok, rrn_checksum_ok


def spans(text, **options):
    return [(f.type, text[f.start : f.end]) for f in PII(**options).run(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("주민번호는 900101-1234568입니다", ("RRN", "900101-1234568")),
        ("등록번호 9001011234568", ("RRN", "9001011234568")),
        ("210315-3123456 신생아", ("RRN", "210315-3123456")),
        ("외국인등록번호 850505-5123456", ("FRN", "850505-5123456")),
        ("전화 010-1234-5678로", ("PHONE", "010-1234-5678")),
        ("01012345678", ("PHONE", "01012345678")),
        ("+82 10-1234-5678", ("PHONE", "+82 10-1234-5678")),
        ("０１０－１２３４－５６７８", ("PHONE", "０１０－１２３４－５６７８")),
        ("공일공 일이삼사 오육칠팔", ("PHONE", "공일공 일이삼사 오육칠팔")),
        ("O1O-1234-5678", ("PHONE", "O1O-1234-5678")),
        ("0 1 0 1 2 3 4 5 6 7 8", ("PHONE", "0 1 0 1 2 3 4 5 6 7 8")),
        ("010_1234_5678", ("PHONE", "010_1234_5678")),
        ("010-1234-\n5678", ("PHONE", "010-1234-\n5678")),
        ("٠١٠-١٢٣٤-٥٦٧٨", ("PHONE", "٠١٠-١٢٣٤-٥٦٧٨")),
        ("02-123-4567", ("PHONE", "02-123-4567")),
        ("메일 hong.gd@example.co.kr 로", ("EMAIL", "hong.gd@example.co.kr")),
        ("honggd골뱅이네이버닷컴", ("EMAIL", "honggd골뱅이네이버닷컴")),
        ("hong (at) example.com", ("EMAIL", "hong (at) example.com")),
        ("4111-1111-1111-1111", ("CARD", "4111-1111-1111-1111")),
        ("4111111111111111", ("CARD", "4111111111111111")),
        ("여권 M12345678", ("PASSPORT", "M12345678")),
        ("여권번호 M123A4567", ("PASSPORT", "M123A4567")),
        ("면허 11-23-456789-01", ("DRIVER_LICENSE", "11-23-456789-01")),
        ("국민은행 123456-01-123456", ("ACCOUNT", "123456-01-123456")),
        ("차량 12가 3456", ("VEHICLE", "12가 3456")),
        ("서울특별시 강남구 테헤란로 123, 101동 202호", ("ADDRESS", "서울특별시 강남구 테헤란로 123, 101동 202호")),
        ("경기도 성남시 분당구 정자동 178-1", ("ADDRESS", "경기도 성남시 분당구 정자동 178-1")),
        ("생년월일: 1990년 1월 2일", ("BIRTHDATE", "1990년 1월 2일")),
        ("접속 IP 203.0.113.7", ("IP", "203.0.113.7")),
        ("담당자: 홍길동", ("NAME", "홍길동")),
        ("제 이름은 김철수입니다", ("NAME", "김철수")),
        ("박영희 고객님께", ("NAME", "박영희")),
    ],
)  # fmt: skip
def test_detects(text, expected):
    assert expected in spans(text)


@pytest.mark.parametrize(
    "text",
    [
        "주문번호 20240115-001234",
        "2024-01-15에 결제했습니다",
        "901301-1234567",  # month 13
        "총 1234567890원",
        "버전 1.2.3.4567",
        "이번 고객님 감사합니다",
        "최근 사장님이 바뀌었어요",
        "담당자는 확인 중입니다",
        "대표 전화 1588-1234",
        "100주 2000원",
        "오이 이팔 청춘",
        "127.0.0.1",
        "우리 선생님은 친절하세요",
        "사업자등록번호 220-81-62517",  # opt-in
        "0000-0000-0000-0000",
        "ISBN 978-89-01-23456-7",
    ],
)
def test_ignores(text):
    assert spans(text) == []


def test_checksums():
    assert rrn_checksum_ok("9001011234568")
    assert not rrn_checksum_ok("9001011234567")
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")
    assert business_number_ok("2208162517")
    assert not business_number_ok("2208162518")


def test_failed_checksum_is_kept_because_numbers_since_2020_are_random():
    assert spans("201105-3999999")[0][0] == "RRN"


def test_opt_in_and_type_selection():
    assert spans("220-81-62517", types=["BUSINESS_NUMBER"]) == [("BUSINESS_NUMBER", "220-81-62517")]
    assert spans("010-1234-5678 a@example.com", types=["EMAIL"]) == [("EMAIL", "a@example.com")]
    with pytest.raises(ValueError, match="unknown PII types"):
        PII(types=["SSN"])


def test_context_does_not_reach_across_the_text():
    far = "계좌 " + "가나다 " * 20 + "123456-01-123456"
    assert spans(far) == []


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("010-1234-5678", "010-****-5678"),
        ("900101-1234568", "900101-*******"),
        ("4111-1111-1111-1111", "4111-****-****-1111"),
        ("honggd@example.com", "ho****@example.com"),
        ("담당자: 홍길동", "담당자: 홍*동"),
        ("서울특별시 강남구 테헤란로 123", "서울특별시 강남구 **** ***"),
        ("공일공 일이삼사 오육칠팔", "*** **** ****"),
    ],
)
def test_partial_masks(text, masked):
    assert KoreanGuard([PII(mask_style="partial")]).check(text).text == masked


def test_nfd_input_is_masked_whole():
    text = unicodedata.normalize("NFD", "담당자: 홍길동")
    result = KoreanGuard([PII()]).check(text)
    assert unicodedata.normalize("NFC", result.text) == "담당자: [이름]"
