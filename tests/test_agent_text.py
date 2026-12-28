"""Sentence splitting of the token stream and filtering of text for speech."""

import pytest

from src.open_llm_vtuber.utils import sentence_divider as divider_module
from src.open_llm_vtuber.utils import tts_preprocessor
from src.open_llm_vtuber.utils.sentence_divider import (
    SentenceDivider,
    TagInfo,
    TagState,
    comma_splitter,
    contains_comma,
    detect_language,
    has_punctuation,
    is_complete_sentence,
    segment_text_by_pysbd,
    segment_text_by_regex,
)


async def split(*chunks, method="regex", faster=False, tags=("think",)) -> list:
    """Stream chunks through a divider and return the sentences."""

    async def stream():
        for chunk in chunks:
            yield chunk

    divider = SentenceDivider(
        faster_first_response=faster, segment_method=method, valid_tags=list(tags)
    )
    items = [item async for item in divider.process_stream(stream())]
    return [item if isinstance(item, dict) else item.text for item in items]


@pytest.mark.parametrize("method", ["regex", "pysbd"])
@pytest.mark.parametrize(
    "text",
    [
        "It costs 3.14 dollars today. Buy it now!",
        "The total is 1,000,000 people. Amazing!",
        "Dr. Smith is here. Say hello!",
    ],
)
async def test_character_streaming_keeps_numbers_and_abbreviations(method, text):
    """Splitting never happens inside a number or after an abbreviation."""
    sentences = await split(*text, method=method, faster=True)

    assert len(sentences) == 2
    assert " ".join(sentences) == text


@pytest.mark.parametrize("method", ["regex", "pysbd"])
async def test_streamed_words_are_not_glued_together(method):
    """Spaces at chunk boundaries survive."""
    chunks = ["Well, ", "I ", "think ", "so. ", "Yes, ", "really "]

    sentences = await split(*chunks, method=method, faster=True)

    assert sentences == ["Well,", "I think so.", "Yes, really"]


async def test_punctuation_runs_and_number_endings():
    """An ellipsis ends one sentence; a number at the end is flushed."""
    assert await split("Wait... What?! It is 42.") == [
        "Wait...",
        "What?!",
        "It is 42.",
    ]
    assert segment_text_by_regex("") == ([], "")
    assert segment_text_by_regex("Ask Dr. Who. Rest ") == (
        ["Ask Dr. Who."],
        "Rest ",
    )
    assert segment_text_by_regex(". a") == (["."], "a")


def test_comma_handling():
    """Commas inside numbers do not split."""
    assert comma_splitter("") == ([], "")
    assert comma_splitter("no comma") == ("no comma", "")
    assert comma_splitter("1,000 is big, very ") == ("1,000 is big,", "very ")
    assert not contains_comma("about 1,")
    assert contains_comma(", leading")
    assert contains_comma("year 2024, then")
    assert has_punctuation("a; b") and not has_punctuation("ab")
    assert not is_complete_sentence("  ")
    assert not is_complete_sentence("Mr.")
    assert is_complete_sentence("Done! ")


async def test_tags_are_boundaries_with_nesting():
    """Text around tags is emitted and labelled with the open tags."""
    divider = SentenceDivider(
        faster_first_response=False, segment_method="regex", valid_tags=["think"]
    )

    async def stream():
        for chunk in ["Hi. so <thi", "nk>deep. thought</think> bye <think/> end"]:
            yield chunk

    items = [item async for item in divider.process_stream(stream())]

    assert [(i.text, [str(t) for t in i.tags]) for i in items] == [
        ("Hi.", ["none"]),
        ("so", ["none"]),
        ("<think>", ["think:start"]),
        ("deep.", ["think:inside"]),
        ("thought", ["think:inside"]),
        ("</think>", ["think:end"]),
        ("bye", ["none"]),
        ("<think/>", ["think:self"]),
        ("end", ["none"]),
    ]
    assert divider.complete_response.startswith("Hi.so<think>")
    assert divider._get_current_tag() is None


async def test_unclosed_and_mismatched_tags():
    """A missing or wrong closing tag does not lose text."""
    assert await split("<think>still going") == ["<think>", "still going"]
    assert await split("</think>odd.") == ["</think>", "odd."]
    divider = SentenceDivider(valid_tags=["a", "b"])
    divider._apply_tag("a", TagState.START)
    divider._apply_tag("b", TagState.END)
    assert divider._get_current_tag() == TagInfo("a", TagState.START)


async def test_dictionaries_flush_the_text_before_them():
    """Text before a tool event is emitted before it."""
    status = {"type": "tool_call_status"}

    sentences = await split("Let me check", status, "It is sunny.", 7)

    assert sentences == ["Let me check", status, "It is sunny."]


async def test_first_response_splits_at_the_first_comma_only():
    """The fast path applies to the opening sentence."""
    assert await split("Oh, well, fine. Then, go.", faster=True) == [
        "Oh,",
        "well, fine.",
        "Then, go.",
    ]
    assert await split(",", faster=True) == [","]


async def test_language_detection_and_fallbacks(monkeypatch):
    """Unsupported languages and segmenter failures fall back to regex."""
    assert detect_language("This is an English sentence about the weather.") == "en"
    assert detect_language("12345") is None
    assert segment_text_by_pysbd("") == ([], "")
    assert segment_text_by_pysbd("12345. 6") == (["12345."], "6")
    assert (await split("12345. 678", method="pysbd")) == ["12345.", "678"]

    class EmptySegmenter:
        def __init__(self, **kwargs):
            pass

        def segment(self, text):
            return []

    monkeypatch.setattr(divider_module.pysbd, "Segmenter", EmptySegmenter)
    assert divider_module._segment_text_with_pysbd_language("a. b", "en") == (
        [],
        "a. b",
    )

    class BlankThenPartial(EmptySegmenter):
        def segment(self, text):
            return ["  ", "Partial "]

    monkeypatch.setattr(divider_module.pysbd, "Segmenter", BlankThenPartial)
    assert divider_module._segment_text_with_pysbd_language("Partial ", "en") == (
        [],
        "Partial ",
    )

    def broken(**kwargs):
        raise RuntimeError("segmenter")

    monkeypatch.setattr(divider_module.pysbd, "Segmenter", broken)
    english = "This is plainly English. So is this."
    assert segment_text_by_pysbd(english)[0][0] == "This is plainly English."
    assert await split(english, method="pysbd") == [
        "This is plainly English.",
        "So is this.",
    ]


def speakable(text, **options):
    """Filter text with every option enabled unless overridden."""
    settings = dict(
        remove_special_char=True,
        ignore_brackets=True,
        ignore_parentheses=True,
        ignore_asterisks=True,
        ignore_angle_brackets=True,
    )
    settings.update(options)
    return tts_preprocessor.tts_filter(text, **settings)


@pytest.mark.parametrize(
    "text",
    [
        "नमस्ते, आप कैसे हैं",
        "สวัสดีครับ",
        "مَرْحَبًا",
        "2+2=4 and it costs $5.",
        "I miss you :( but x < 5 holds.",
        "2*3 is 6 and 4*5 is 20",
    ],
)
def test_speech_text_is_not_damaged(text):
    """Vowel marks, math, currency and unmatched symbols stay."""
    assert speakable(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hi *waves* there **bows**", "hi there"),
        ("好的*笑*吧", "好的吧"),
        ("a [x [y] z] b (c (d) e) f <g> h", "a b f h"),
        ("love ❤️ 😊", "love  "),
        ("", ""),
    ],
)
def test_stage_directions_and_emoji_are_removed(text, expected):
    """Bracketed asides and pictographs are not read aloud."""
    assert speakable(text) == expected


def test_every_filter_can_be_disabled():
    """With all options off the text is unchanged."""
    text = "*a* [b] (c) <d> 😊"

    assert (
        speakable(
            text,
            remove_special_char=False,
            ignore_brackets=False,
            ignore_parentheses=False,
            ignore_asterisks=False,
            ignore_angle_brackets=False,
        )
        == text
    )


def test_translator_is_applied_and_failures_keep_the_text():
    """A translation error keeps the filtered text."""

    class Translator:
        def translate(self, text):
            if "bad" in text:
                raise RuntimeError("quota")
            return text.upper()

    assert speakable("good", translator=Translator()) == "GOOD"
    assert speakable("bad", translator=Translator()) == "bad"


def test_a_failing_filter_is_skipped():
    """One broken step leaves the text for the next ones."""
    for name in ("asterisks", "brackets", "parentheses", "angle_brackets"):
        with pytest.MonkeyPatch.context() as patch:

            def broken(text):
                raise RuntimeError("filter")

            patch.setattr(tts_preprocessor, f"filter_{name}", broken)
            assert speakable("plain") == "plain"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tts_preprocessor, "remove_special_characters", broken)
        assert speakable("plain") == "plain"
    with pytest.raises(TypeError):
        tts_preprocessor.filter_brackets(None)
