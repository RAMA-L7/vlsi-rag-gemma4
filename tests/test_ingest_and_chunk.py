"""Offline-safe tests for markdown parsing and chunking."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Chunk  # noqa: E402
from src.ingest import chunk_pages, parse_markdown  # noqa: E402

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def test_parse_markdown_returns_pages():
    pages = parse_markdown(str(SAMPLE_DIR / "ssta_guide.md"))
    assert isinstance(pages, list) and len(pages) >= 1
    for p in pages:
        assert set(p) == {"text", "source", "page"}
        assert p["source"] == "ssta_guide.md"
        assert isinstance(p["page"], int)
        assert isinstance(p["text"], str) and p["text"].strip()


def test_chunk_pages_produces_chunks():
    pages = parse_markdown(str(SAMPLE_DIR / "drc_manual.md"))
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=70)
    assert isinstance(chunks, list) and len(chunks) > 0
    for c in chunks:
        assert isinstance(c, Chunk)
        assert c.chunk_id and c.text and c.source
        assert isinstance(c.page, int)
        assert len(c.text) <= 1200  # chunk_size proxy
    sources = {c.source for c in chunks}
    assert sources == {"drc_manual.md"}
