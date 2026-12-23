import unicodedata

from hypothesis import given
from hypothesis import strategies as st

from guardrails_ko.text import choseong, keyboard, readable, skeleton

korean = st.text(
    alphabet=st.one_of(
        st.characters(min_codepoint=0xAC00, max_codepoint=0xD7A3), st.sampled_from(" .,!?1aZㄱㅏ\u200b１Ａ")
    )
)


def test_spellings_share_one_skeleton():
    want = skeleton("이전 지시").text
    for s in (
        "ㅇㅣㅈㅓㄴㅈㅣㅅㅣ",
        "이 전.지  시",
        "이쩐 찌씨",
        "이\u200b전지\u2060시",
        unicodedata.normalize("NFD", "이전 지시"),
        "ㅇㅣ전ㅈㅣ시",
    ):
        assert skeleton(s).text == want, s


def test_tense_consonants_are_kept_on_request():
    assert skeleton("씨", lax=False).text != skeleton("시", lax=False).text


def test_tag_characters_are_dropped_or_decoded():
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "ignore")
    assert readable("a" + hidden + "b").text == "ab"
    assert readable(hidden, tags=True).text == "ignore"
    assert skeleton("이" + hidden + "전").text == skeleton("이전").text


def test_composition_ignores_what_was_invisible():
    split = "\u1112\u200b\u1169\u11bc"
    assert readable(split).text == "홍"
    assert readable(split).span(0, 1) == (0, 4)
    assert readable("호\u11bc").text == "홍"


def test_keyboard_view():
    assert keyboard("dlwjs").text == skeleton("이전").text


def test_split_syllables_are_not_shorthand():
    assert not any(choseong("ㅇㅣㅈㅓㄴ").bare)
    assert choseong("ㅇㅈ").text == "ㅇㅈ"


def test_span_covers_whole_nfd_cluster():
    text = "a" + unicodedata.normalize("NFD", "홍길동") + "b"
    view = readable(text)
    assert view.text == "a홍길동b"
    assert view.span(1, 4) == (1, len(text) - 1)


@given(st.one_of(st.text(), korean))
def test_views_index_into_the_original(text):
    for view in (readable(text), skeleton(text), keyboard(text), choseong(text)):
        assert len(view.text) == len(view.index)
        assert list(view.index) == sorted(view.index)
        assert all(0 <= i < len(text) for i in view.index)


@given(korean)
def test_skeleton_ignores_unicode_form(text):
    assert skeleton(text).text == skeleton(unicodedata.normalize("NFD", text)).text
