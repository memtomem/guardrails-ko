import pytest

from guardrails_ko import Profanity

detector = Profanity()


@pytest.mark.parametrize(
    "text",
    [
        "씨발 뭐야", "씨.발", "씨 발", "씨1발", "씨이이발", "ㅆㅣ발", "시발!", "ㅅㅂ", "ㅅ.ㅂ", "ㅂㅅ같은", "개새끼", "개 새끼", "병신아",
        "이새키", "저 새끼들", "나쁜년", "tlqkf", "qudtls", "씨\u200b발", "존나 웃겨", "지랄하네", "18놈아",
    ],
)  # fmt: skip
def test_catches(text):
    assert detector.run(text)


@pytest.mark.parametrize(
    "text",
    [
        "시발점이 되었다", "시발역에서 출발", "다시 발표하겠습니다", "다시발표", "도시발전 계획", "즉시발송", "택시발견", "병신년 새해", "새끼손가락을 다쳤다",
        "고양이 새끼를 낳았어요", "새끼 고양이 분양", "강아지 새끼 세 마리", "소년들과 청년들", "2년은 걸려요", "학년들이 모여", "이 년도 자료", "존나무",
        "졸라매다", "시켜 주세요", "글자를 새기고 있어요", "ㅋㅋㅋ ㅇㅇ", "안녕하세요", "시바견이 귀여워", "콩나물대가리", "작년은 힘들었다", "class assignment",
    ],
)  # fmt: skip
def test_ignores(text):
    assert [text[f.start : f.end] for f in detector.run(text)] == []


def test_hate_is_separate_and_optional():
    assert detector.run("한남충")[0].type == "HATE"
    assert Profanity(hate=False).run("한남충") == []


def test_severity_floor():
    assert Profanity(min_severity="mild").run("멍청이")
    assert not Profanity().run("멍청이")
    assert not Profanity(min_severity="severe").run("꺼져")
    with pytest.raises(ValueError, match="min_severity"):
        Profanity(min_severity="high")


def test_extra_and_allow():
    assert Profanity(extra=["경쟁사"]).run("경.쟁.사 얘기")
    assert not Profanity(allow=["지랄탄 사건", "개소리"]).run("개소리")
