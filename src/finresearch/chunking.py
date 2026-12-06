"""Paragraph-aware text chunking with overlap."""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split a paragraph longer than ``max_chars`` on sentence boundaries, then hard-wrap."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(paragraph):
        while len(sentence) > max_chars:  # a single very long sentence
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 200) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars`` characters.

    Chunks follow paragraph and sentence boundaries where possible, and each chunk
    starts with up to ``overlap`` characters from the end of the previous one so a
    fact that spans a boundary is still retrievable.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be in [0, max_chars)")

    paragraphs: list[str] = []
    for para in re.split(r"\n\s*\n|\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        paragraphs.extend(_split_long(para, max_chars - overlap) if len(para) > max_chars - overlap else [para])

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + 1 + len(para) > max_chars:
            chunks.append(current)
            tail = _overlap_tail(current, overlap)
            current = f"{tail} {para}".strip() if tail else para
        else:
            current = f"{current}\n{para}".strip() if current else para
    if current:
        chunks.append(current)
    return chunks
