"""Offline-safe tests for markdown parsing and chunking."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Chunk  # noqa: E402
from src.ingest import chunk_pages, parse_file, parse_markdown, parse_pdf  # noqa: E402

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


def test_parse_pdf_dispatch_uses_pymupdf4llm(monkeypatch):
    """parse_pdf should call pymupdf4llm.to_markdown and split on form feeds."""
    import types

    fake_pdf_text = "Page one content.\fPage two content.\f"
    fake_module = types.SimpleNamespace(to_markdown=lambda p: fake_pdf_text)
    monkeypatch.setitem(sys.modules, "pymupdf4llm", fake_module)

    pages = parse_pdf("dummy.pdf")
    assert len(pages) == 2
    assert pages[0]["text"] == "Page one content."
    assert pages[0]["page"] == 1
    assert pages[1]["text"] == "Page two content."
    assert pages[1]["page"] == 2
    assert pages[0]["source"] == "dummy.pdf"


def test_parse_file_dispatches_by_extension(monkeypatch):
    """parse_file should route .pdf to parse_pdf and others to parse_markdown."""
    import types

    called = {"pdf": 0, "md": 0}

    def fake_parse_pdf(path):
        called["pdf"] += 1
        return [{"text": "pdf text", "source": Path(path).name, "page": 1}]

    def fake_parse_markdown(path):
        called["md"] += 1
        return [{"text": "md text", "source": Path(path).name, "page": 1}]

    monkeypatch.setattr("src.ingest.parse_pdf", fake_parse_pdf)
    monkeypatch.setattr("src.ingest.parse_markdown", fake_parse_markdown)

    parse_file("doc.pdf")
    parse_file("doc.md")
    assert called["pdf"] == 1
    assert called["md"] == 1
