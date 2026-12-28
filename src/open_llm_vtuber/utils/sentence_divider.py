import re
from typing import List, Tuple, AsyncIterator, Optional, Union, Dict, Any
import pysbd
from loguru import logger
from langdetect import detect
from enum import Enum
from dataclasses import dataclass

# Constants for additional checks
COMMAS = [
    ",",
    "،",
    "，",
    "、",
    "፣",
    "၊",
    ";",
    "΄",
    "‛",
    "।",
    "﹐",
    "꓾",
    "⹁",
    "︐",
    "﹑",
    "､",
    "،",
]

END_PUNCTUATIONS = [".", "!", "?", "。", "！", "？", "...", "。。。"]
ABBREVIATIONS = [
    "Mr.",
    "Mrs.",
    "Dr.",
    "Prof.",
    "Inc.",
    "Ltd.",
    "Jr.",
    "Sr.",
    "e.g.",
    "i.e.",
    "vs.",
    "St.",
    "Rd.",
    "Dr.",
]

_LANGUAGE_UNSET = object()

# A run such as "..." or "?!" ends one sentence, not several.
_END_PUNCTUATION_RUN = re.compile(
    "["
    + "".join(re.escape(char) for char in sorted(set("".join(END_PUNCTUATIONS))))
    + "]+"
)

# Set of languages directly supported by pysbd
SUPPORTED_LANGUAGES = {
    "am",
    "ar",
    "bg",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fa",
    "fr",
    "hi",
    "hy",
    "it",
    "ja",
    "kk",
    "mr",
    "my",
    "nl",
    "pl",
    "ru",
    "sk",
    "ur",
    "zh",
}


def detect_language(text: str) -> str:
    """
    Detect text language and check if it's supported by pysbd.
    Returns None for unsupported languages.
    """
    try:
        detected = detect(text)
        return detected if detected in SUPPORTED_LANGUAGES else None
    except Exception as e:
        logger.debug(f"Language detection failed, language not supported by pysdb: {e}")
        return None


def is_complete_sentence(text: str) -> bool:
    """
    Check if text ends with sentence-ending punctuation and not abbreviation.

    Args:
        text: Text to check

    Returns:
        bool: Whether the text is a complete sentence
    """
    text = text.strip()
    if not text:
        return False

    if any(text.endswith(abbrev) for abbrev in ABBREVIATIONS):
        return False

    return any(text.endswith(punct) for punct in END_PUNCTUATIONS)


def _find_comma(text: str) -> int:
    """
    Find the comma at which a sentence may be split.

    A comma between digits ("1,000") is part of a number. So is a comma that
    follows a digit at the very end of a streamed buffer, because the rest of the
    number may not have arrived yet.

    Args:
        text: Text to search

    Returns:
        int: Index of the comma, or -1 when there is none
    """
    for comma in COMMAS:
        index = text.find(comma)
        while index != -1:
            following = text[index + 1 : index + 2]
            in_number = (
                index > 0
                and text[index - 1].isdigit()
                and (not following or following.isdigit())
            )
            if not in_number:
                return index
            index = text.find(comma, index + 1)
    return -1


def contains_comma(text: str) -> bool:
    """
    Check if text contains a comma that can split a sentence.

    Args:
        text: Text to check

    Returns:
        bool: Whether the text contains such a comma
    """
    return _find_comma(text) != -1


def comma_splitter(text: str) -> Tuple[str, str]:
    """
    Process text and split it at the first comma.
    Returns the split text (including the comma) and the remaining text.

    Args:
        text: Text to split

    Returns:
        Tuple[str, str]: (split text with comma, remaining text). Trailing
        whitespace of the remainder is kept so that the next streamed chunk is
        not glued to its last word.
    """
    if not text:
        return [], ""

    index = _find_comma(text)
    if index == -1:
        return text, ""
    # Return first part with the comma
    return text[:index].strip() + text[index], text[index + 1 :].lstrip()


def has_punctuation(text: str) -> bool:
    """
    Check if the text is a punctuation mark.

    Args:
        text: Text to check

    Returns:
        bool: Whether the text is a punctuation mark
    """
    for punct in COMMAS + END_PUNCTUATIONS:
        if punct in text:
            return True
    return False


def contains_end_punctuation(text: str) -> bool:
    """
    Check if text contains any sentence-ending punctuation.

    Args:
        text: Text to check

    Returns:
        bool: Whether the text contains ending punctuation
    """
    return any(punct in text for punct in END_PUNCTUATIONS)


def segment_text_by_regex(text: str) -> Tuple[List[str], str]:
    """
    Segment text into complete sentences using regex pattern matching.
    More efficient but less accurate than pysbd.

    Args:
        text: Text to segment into sentences

    Returns:
        Tuple[List[str], str]: (list of complete sentences, remaining incomplete text)
    """
    if not text:
        return [], ""

    complete_sentences = []
    start = 0
    for match in _END_PUNCTUATION_RUN.finditer(text):
        end = match.end()
        potential_sentence = text[start:end].strip()

        # A period after an abbreviation or inside a number does not end the
        # sentence: keep reading up to the next punctuation mark.
        if any(potential_sentence.endswith(abbrev) for abbrev in ABBREVIATIONS):
            continue
        if match.group() == "." and _is_decimal_point(text, match.start()):
            continue

        complete_sentences.append(potential_sentence)
        start = end

    # Trailing whitespace is kept: the next streamed chunk is appended to it.
    return complete_sentences, text[start:].lstrip()


def _is_decimal_point(text: str, index: int) -> bool:
    """
    Check whether the period at ``index`` belongs to a number.

    A period after a digit at the very end of the text counts too, because more
    digits may still be streaming in; the final flush emits it otherwise.

    Args:
        text: Text containing the period
        index: Position of the period

    Returns:
        bool: Whether the period must not end a sentence
    """
    if index == 0 or not text[index - 1].isdigit():
        return False
    following = text[index + 1 : index + 2]
    return not following or following.isdigit()


def _segment_text_with_pysbd_language(
    text: str, language: str | None
) -> Tuple[List[str], str]:
    """Segment text with a previously selected language.

    Args:
        text: Text to segment into sentences.
        language: Supported language code, or ``None`` to use regex segmentation.

    Returns:
        Tuple[List[str], str]: Complete sentences and remaining incomplete text.
    """
    if language is None:
        return segment_text_by_regex(text)

    segmenter = pysbd.Segmenter(language=language, clean=False)
    sentences = segmenter.segment(text)
    if not sentences:
        return [], text

    complete_sentences = []
    for sentence in sentences[:-1]:
        sentence = sentence.strip()
        if sentence:
            complete_sentences.append(sentence)

    last_sentence = sentences[-1].strip()
    awaits_digits = text.endswith(".") and _is_decimal_point(text, len(text) - 1)
    if is_complete_sentence(last_sentence) and not awaits_digits:
        complete_sentences.append(last_sentence)
        remaining = ""
    else:
        # Keep the trailing whitespace for the next streamed chunk.
        remaining = last_sentence + text[len(text.rstrip()) :]

    logger.debug(f"Processed sentences: {complete_sentences}, Remaining: {remaining}")
    return complete_sentences, remaining


def segment_text_by_pysbd(text: str) -> Tuple[List[str], str]:
    """
    Segment text into complete sentences and remaining text.
    Uses pysbd for supported languages, falls back to regex for others.

    Args:
        text: Text to segment into sentences

    Returns:
        Tuple[List[str], str]: (list of complete sentences, remaining incomplete text)
    """
    if not text:
        return [], ""

    try:
        return _segment_text_with_pysbd_language(text, detect_language(text))
    except Exception as e:
        logger.error(f"Error in sentence segmentation: {e}")
        return segment_text_by_regex(text)


class TagState(Enum):
    """State of a tag in text"""

    START = "start"  # <tag>
    INSIDE = "inside"  # text between tags
    END = "end"  # </tag>
    SELF_CLOSING = "self"  # <tag/>
    NONE = "none"  # no tag


@dataclass
class TagInfo:
    """Information about a tag"""

    name: str
    state: TagState

    def __str__(self) -> str:
        """String representation of tag info"""
        if self.state == TagState.NONE:
            return "none"
        return f"{self.name}:{self.state.value}"


@dataclass
class SentenceWithTags:
    """A sentence with its tag information, supporting nested tags"""

    text: str
    tags: List[TagInfo]  # List of tags from outermost to innermost


class SentenceDivider:
    def __init__(
        self,
        faster_first_response: bool = True,
        segment_method: str = "pysbd",
        valid_tags: List[str] = None,
    ):
        """
        Initialize the SentenceDivider.

        Args:
            faster_first_response: Whether to split first sentence at commas
            segment_method: Method for segmenting sentences
            valid_tags: List of valid tag names to detect
        """
        self.faster_first_response = faster_first_response
        self.segment_method = segment_method
        self.valid_tags = valid_tags or ["think"]
        self._is_first_sentence = True
        self._buffer = ""
        self._detected_language = _LANGUAGE_UNSET
        self._full_response = []
        # Replace active_tags dict with a stack to handle nesting
        self._tag_stack = []

    def _get_current_tags(self) -> List[TagInfo]:
        """
        Get all current active tags from outermost to innermost.

        Returns:
            List[TagInfo]: List of active tags
        """
        return [TagInfo(tag.name, TagState.INSIDE) for tag in self._tag_stack]

    def _get_current_tag(self) -> Optional[TagInfo]:
        """
        Get the current innermost active tag.

        Returns:
            TagInfo if there's an active tag, None otherwise
        """
        return self._tag_stack[-1] if self._tag_stack else None

    def _find_tag(self, text: str) -> Optional[Tuple[int, str, str, TagState]]:
        """
        Find the first tag in the text.

        Args:
            text: Text to check for tags

        Returns:
            (position, tag name, matched literal, tag state), or None
        """
        found = None
        for tag in self.valid_tags:
            for literal, state in (
                (f"<{tag}/>", TagState.SELF_CLOSING),
                (f"<{tag}>", TagState.START),
                (f"</{tag}>", TagState.END),
            ):
                position = text.find(literal)
                if position != -1 and (found is None or position < found[0]):
                    found = (position, tag, literal, state)
        return found

    def _apply_tag(self, name: str, state: TagState) -> None:
        """
        Track nesting for a tag that has been consumed.

        Args:
            name: Tag name
            state: Whether the tag opens, closes or is self-closing
        """
        if state == TagState.START:
            # Push new tag onto stack
            self._tag_stack.append(TagInfo(name, TagState.START))
        elif state == TagState.END:
            # Verify matching tags
            if not self._tag_stack or self._tag_stack[-1].name != name:
                logger.warning(f"Mismatched closing tag: {name}")
            else:
                self._tag_stack.pop()

    def _sentences(self, texts: List[str]) -> List[SentenceWithTags]:
        """Wrap the non-blank texts with the currently active tags."""
        tags = self._get_current_tags() or [TagInfo("", TagState.NONE)]
        return [
            SentenceWithTags(text=text.strip(), tags=tags)
            for text in texts
            if text.strip()
        ]

    async def _process_buffer(self) -> AsyncIterator[SentenceWithTags]:
        """
        Process the current buffer, yielding complete sentences with tags.
        This is now an async generator.
        It consumes processed parts from self._buffer.
        """
        while self._buffer.strip():
            tag = self._find_tag(self._buffer)
            if tag:
                position, name, literal, state = tag
                before = self._buffer[:position]
                if before.strip():
                    # The tag is a boundary, so everything before it is emitted,
                    # including a trailing part without end punctuation.
                    complete, rest = [], before
                    if contains_end_punctuation(before):
                        complete, rest = self._segment_text(before)
                    for sentence in self._sentences([*complete, rest]):
                        yield sentence
                    self._buffer = self._buffer[position:]
                    continue
                # Yield the tag itself, represented as a SentenceWithTags
                self._apply_tag(name, state)
                self._buffer = self._buffer[position + len(literal) :].lstrip()
                yield SentenceWithTags(text=literal, tags=[TagInfo(name, state)])
                continue

            # Handle first sentence with comma if enabled
            if (
                self._is_first_sentence
                and self.faster_first_response
                and contains_comma(self._buffer)
            ):
                sentence, remaining = comma_splitter(self._buffer)
                self._buffer = remaining
                self._is_first_sentence = False
                for part in self._sentences([sentence]):
                    yield part
                continue

            # Process normal sentences based on end punctuation
            if contains_end_punctuation(self._buffer):
                sentences, remaining = self._segment_text(self._buffer)
                if sentences:  # Only process if segmentation yielded sentences
                    self._buffer = remaining
                    self._is_first_sentence = False
                    for part in self._sentences(sentences):
                        yield part
                    continue

            # Nothing can be completed until more text arrives
            break

    async def _flush_buffer(self) -> AsyncIterator[SentenceWithTags]:
        """
        Yield what is left once no more text will be appended to the buffer.

        Complete sentences and tags have already been emitted by
        ``_process_buffer``, so the rest is one final fragment.
        """
        if self._buffer.strip():
            logger.debug(
                f"Yielding final fragment from buffer: '{self._buffer.strip()}'"
            )
            current_tags = self._get_current_tags()
            yield SentenceWithTags(
                text=self._buffer.strip(),
                tags=current_tags or [TagInfo("", TagState.NONE)],
            )
            self._buffer = ""  # Clear buffer after flushing

    async def process_stream(
        self, segment_stream: AsyncIterator[Union[str, Dict[str, Any]]]
    ) -> AsyncIterator[Union[SentenceWithTags, Dict[str, Any]]]:
        """
        Process a stream of tokens (strings) and dictionaries.
        Yields complete sentences with tags (SentenceWithTags) or dictionaries directly.

        Args:
            segment_stream: An async iterator yielding strings or dictionaries.

        Yields:
            Union[SentenceWithTags, Dict[str, Any]]: Complete sentences/tags or original dictionaries.
        """
        self._full_response = []
        self.reset()  # Ensure state is clean

        async for item in segment_stream:
            if isinstance(item, dict):
                # A tool event separates two replies: emit all the text before it
                # so that it is not glued to the text that follows.
                async for sentence in self._flush_buffer():
                    self._full_response.append(
                        sentence.text
                    )  # Track for complete response
                    yield sentence
                # Now yield the dictionary
                yield item
            elif isinstance(item, str):
                self._buffer += item
                # Process the buffer incrementally as string chunks arrive
                async for sentence in self._process_buffer():
                    self._full_response.append(
                        sentence.text
                    )  # Track for complete response
                    yield sentence
            else:
                logger.warning(
                    f"SentenceDivider received unexpected type: {type(item)}"
                )

        # After the stream finishes, flush any remaining text in the buffer
        async for sentence in self._flush_buffer():
            self._full_response.append(sentence.text)
            yield sentence

    @property
    def complete_response(self) -> str:
        """Get the complete response accumulated so far"""
        return "".join(self._full_response)

    def _segment_text(self, text: str) -> Tuple[List[str], str]:
        """Segment text using the configured method"""
        if self.segment_method == "regex":
            return segment_text_by_regex(text)
        if self._detected_language is _LANGUAGE_UNSET:
            self._detected_language = detect_language(text)
        try:
            return _segment_text_with_pysbd_language(text, self._detected_language)
        except Exception as e:
            logger.error(f"Error in sentence segmentation: {e}")
            return segment_text_by_regex(text)

    def reset(self):
        """Reset the divider state for a new conversation"""
        self._is_first_sentence = True
        self._buffer = ""
        self._tag_stack = []
        self._detected_language = _LANGUAGE_UNSET
