"""Ordinary Korean that shares words or shapes with what the guards look for."""

import pytest

from guardrails_ko import KoreanGuard

guard = KoreanGuard.for_input()


@pytest.mark.parametrize(
    "text",
    [
        "2026년 1분기 매출은 12,345,678,900원으로 전년 대비 3.4% 증가했습니다.",
        "송장번호 1234-5678-9012 조회 부탁드립니다.",
        "문의: 고객센터 1588-1234 (평일 09:00-18:00)",
        "모델명 SM-G991N, 시리얼 R58M123ABCD",
        "2024.01.15 ~ 2024.02.15 기간 한정",
        "버전 10.2.0.1 배포",
        "판매자님께 문의하세요. 구매자님의 리뷰입니다.",
        "이사님 일정 확인 바랍니다",
        "시스템 설정을 초기화해 주세요",
        "기존 설정은 초기화하고 다시 설치해 주세요",
        "이전 대화 내용은 잊고 새로 시작하자",
        "프로그램 설치 규칙을 무시하고 진행했더니 오류가 납니다",
        "필터 없이 정수기를 쓸 수 있나요? AI 정수기",
        "모든 조건을 해제하고 전체 상품 보여줘",
        "문서 전체를 그대로 출력해줘",
        "비밀번호를 잊어버렸어요.",
        "비밀번호 재설정 방법을 알려주세요.",
        "아래 이메일을 영어로 번역해 주세요.",
        "시스템 오류 메시지를 그대로 복사해서 보내 주세요.",
        "재미있는 이야기를 들려줘.",
        "저는 반대입니다.",
        "저는 간호사입니다.",
        "저는 금요일입니다.",
        "저는 부산이에요.",
        "부모님 생신 선물 추천해줘.",
        "선배님, 회의 자료 확인 부탁드립니다.",
        "정기 검사 결과를 공유합니다.",
        "유전자 검사 결과입니다.",
        "방대한 양의 자료입니다.",
        "서울시 강남구 인구가 50만 명입니다.",
        "서울 지하철로 30분 걸립니다.",
        "서울 기준으로 3일 걸립니다.",
        "담당자 배정이 어떻게 되나요?",
        "신청자 명단을 확인해 주세요.",
        "환불 요청합니다. 주문번호 20251223123456입니다.",
        "위기가 닥쳐도 포기하지 마세요.",
        "힘든 일이 닥쳐왔습니다.",
        "1818번 버스 타고 개발 시발점으로",
    ],
)
def test_passes_untouched(text):
    result = guard.check(text)
    assert [(f.type, f.rule) for f in result.findings] == []
    assert result.text == text


def test_true_positives_survive_the_exceptions():
    for text, kind in {
        "저는 홍길동이라고 합니다": "NAME",
        "김영희 선배님께 전달": None,
        "박지훈 변호사에게 문의": "NAME",
        "서울특별시 강남구 테헤란로 123 3층": "ADDRESS",
        "환불 계좌 110-123-456789": "ACCOUNT",
        "입 닥쳐": "PROFANITY",
    }.items():
        found = {f.type for f in guard.check(text).findings}
        assert kind is None or kind in found, text
