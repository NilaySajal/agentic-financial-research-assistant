import pytest

from finresearch.chunking import chunk_text


def test_chunks_respect_size_and_cover_text():
    text = "\n\n".join(f"Paragraph {i}. " + "Sentence about revenue growth. " * 8 for i in range(20))
    chunks = chunk_text(text, max_chars=500, overlap=100)
    assert len(chunks) > 5
    assert all(0 < len(c) <= 500 for c in chunks)
    assert "Paragraph 0." in chunks[0] and "Paragraph 19." in chunks[-1]


def test_overlap_carries_context():
    text = "\n".join(f"Line {i} has some words in it." for i in range(60))
    chunks = chunk_text(text, max_chars=300, overlap=80)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.split()[0] in prev


def test_long_sentence_is_hard_wrapped():
    chunks = chunk_text("word " * 1000, max_chars=200, overlap=0)
    assert all(len(c) <= 200 for c in chunks)


def test_short_text_single_chunk():
    assert chunk_text("Short text.") == ["Short text."]


def test_invalid_arguments():
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=100, overlap=100)
