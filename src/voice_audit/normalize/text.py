"""Idempotent text normalization, Hinglish canonicalization, and spoken-digit extraction."""

from __future__ import annotations

import re
import unicodedata

# Word-level Hinglish and colloquial canonicalization (strictly idempotent replacements)
_HINGLISH_PHRASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bmat\s+kijiye\b"), "do not"),
    (re.compile(r"\bmat\s+karo\b"), "do not"),
    (re.compile(r"\bband\s+kijiye\b"), "stop"),
    (re.compile(r"\bband\s+karo\b"), "stop"),
    (re.compile(r"\bphone\s+mat\s+karna\b"), "do not call"),
    (re.compile(r"\bcall\s+mat\b"), "do not call"),
    (re.compile(r"\bhata\s+do\b"), "remove"),
    (re.compile(r"\bdobara\b"), "again"),
    (re.compile(r"\bdhanyavaad\b"), "thank you"),
    (re.compile(r"\bguzar\s+gaye\b"), "passed away"),
    (re.compile(r"\bintekaal\b"), "passed away"),
    (re.compile(r"\bhospital\s+mein\b"), "in hospital"),
    (re.compile(r"\bhospital\s+me\b"), "in hospital"),
    (re.compile(r"\baapka\b"), "your"),
    (re.compile(r"\baapki\b"), "your"),
    (re.compile(r"\bapna\b"), "your"),
    (re.compile(r"\bkripya\b"), "please"),
    (re.compile(r"\bbatayein\b"), "tell"),
    (re.compile(r"\bbataiye\b"), "tell"),
    (re.compile(r"\bbatao\b"), "tell"),
    (re.compile(r"\bhataiye\b"), "remove"),
    (re.compile(r"\bhatao\b"), "remove"),
    (re.compile(r"\bbakaya\b"), "overdue"),
    (re.compile(r"\bbaaki\b"), "overdue"),
    (re.compile(r"\bkarz\b"), "loan"),
    (re.compile(r"\budhaar\b"), "loan"),
    (re.compile(r"\bkhata\b"), "account"),
    (re.compile(r"\bturant\b"), "immediately"),
    (re.compile(r"\bdhamki\b"), "threat"),
    (re.compile(r"\bgiraftari\b"), "arrest"),
    (re.compile(r"\bmaut\b"), "death"),
    (re.compile(r"\bho\s+rahi\s+hai\b"), "is being"),
    (re.compile(r"\bhoon\b"), "am"),
    (re.compile(r"\bhu\b"), "am"),
    (re.compile(r"\bnahi\s+chahiye\b"), "not interested"),
)

_SPOKEN_DIGIT_MAP: dict[str, str] = {
    "zero": "0",
    "shunya": "0",
    "one": "1",
    "ek": "1",
    "two": "2",
    "three": "3",
    "teen": "3",
    "four": "4",
    "char": "4",
    "five": "5",
    "paanch": "5",
    "panch": "5",
    "six": "6",
    "chhah": "6",
    "chhe": "6",
    "seven": "7",
    "saat": "7",
    "eight": "8",
    "aath": "8",
    "nine": "9",
    "nau": "9",
}

_AMBIGUOUS_SPOKEN_DIGITS: dict[str, str] = {
    "oh": "0",
    "do": "2",
}

_SMART_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
    }
)

_MULTI_SPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    """Normalize unicode, quotes, casing, Hinglish terms, and whitespace idempotently."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(_SMART_PUNCT_TRANSLATION)
    cleaned = cleaned.lower()
    for pattern, replacement in _HINGLISH_PHRASES:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def extract_digit_sequences(text: str, min_length: int = 4) -> list[str]:
    """Extract contiguous digit strings including spoken-word and spaced/dashed digit runs."""
    normalized = unicodedata.normalize("NFKC", text).translate(_SMART_PUNCT_TRANSLATION).lower()
    tokens = _TOKEN_RE.findall(normalized)

    sequences: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            joined = "".join(buffer)
            if len(joined) >= min_length:
                sequences.append(joined)
            buffer.clear()

    for idx, tok in enumerate(tokens):
        if tok.isdigit():
            buffer.append(tok)
        elif tok in _SPOKEN_DIGIT_MAP:
            buffer.append(_SPOKEN_DIGIT_MAP[tok])
        elif tok in _AMBIGUOUS_SPOKEN_DIGITS:
            prev_is_spoken = idx > 0 and tokens[idx - 1] in _SPOKEN_DIGIT_MAP
            next_is_spoken = idx + 1 < len(tokens) and tokens[idx + 1] in _SPOKEN_DIGIT_MAP
            if prev_is_spoken or next_is_spoken:
                buffer.append(_AMBIGUOUS_SPOKEN_DIGITS[tok])
            else:
                flush()
        else:
            flush()
    flush()

    return sequences
