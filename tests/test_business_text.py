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
        "1818번 버스 타고 개발 시발점으로",
    ],
)
def test_passes_untouched(text):
    result = guard.check(text)
    assert [(f.type, f.rule) for f in result.findings] == []
    assert result.text == text
