"""Offline-safe unit tests for training/generate_seed_qa_v3.py.

Tests boilerplate filtering, word-overlap scoring, hard same-doc distractor
mining, RAFT row building, and question/answer generation — all without
requiring a running LLM server or Qdrant instance (mocked where needed).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Chunk, ChunkWithScore, PromptContract  # noqa: E402

import training.generate_seed_qa_v3 as gqa  # noqa: E402

ABSTENTION = (
    "Insufficient context in the retrieved VLSI documents to answer this reliably."
)


def _make_chunk(chunk_id: str, text: str, source: str = "ssta.md", page: int = 1) -> Chunk:
    return Chunk(chunk_id=chunk_id, text=text, source=source, page=page)


# ---------------------------------------------------------------------------
# Boilerplate filtering
# ---------------------------------------------------------------------------

def test_is_boilerplate_filters_short_text():
    assert gqa._is_boilerplate("short") is True
    assert gqa._is_boilerplate("x" * 119) is True


def test_is_boilerplate_filters_legal_front_matter():
    assert gqa._is_boilerplate("Copyright 2021 Cadence. All rights reserved.") is True
    assert gqa._is_boilerplate("Trademarks and service marks of Cadence.") is True
    assert gqa._is_boilerplate("Table of Contents ............ 5") is True


def test_is_boilerplate_passes_technical_content():
    assert gqa._is_boilerplate(
        "Setup slack equals Data Required Time minus Data Arrival Time. Positive setup slack means the timing path meets the setup requirement."
    ) is False
    assert gqa._is_boilerplate(
        "Metal 1 minimum width is 0.10 um and minimum spacing is 0.14 um. Metal 2 minimum width is 0.12 um and minimum spacing is 0.16 um."
    ) is False


def test_filter_non_boilerplate_keeps_technical_chunks():
    chunks = [
        _make_chunk("c1", "short"),
        _make_chunk("c2", "Copyright 2021 Cadence. All rights reserved."),
        _make_chunk("c3", "Setup slack equals Data Required Time minus Data Arrival Time. Positive setup slack means timing path meets setup requirement."),
    ]
    filtered = gqa._filter_non_boilerplate(chunks)
    assert len(filtered) == 1
    assert filtered[0].chunk_id == "c3"


# ---------------------------------------------------------------------------
# Word overlap scoring
# ---------------------------------------------------------------------------

def test_word_overlap_identical_text():
    assert gqa._word_overlap("setup slack equals required minus arrival", "setup slack equals required minus arrival") == 1.0


def test_word_overlap_no_overlap():
    assert gqa._word_overlap("setup slack timing", "metal 1 spacing drc") == 0.0


def test_word_overlap_partial():
    score = gqa._word_overlap("setup slack equals required minus arrival", "setup slack defines timing margin")
    assert 0.0 < score < 1.0


# ---------------------------------------------------------------------------
# Key term extraction
# ---------------------------------------------------------------------------

def test_extract_key_terms():
    text = "Metal 1 minimum width is 0.10 um and minimum spacing is 0.14 um."
    terms = gqa._extract_key_terms(text)
    assert len(terms) > 0
    assert any("0.10" in t or "0.14" in t or "Metal" in t for t in terms)


# ---------------------------------------------------------------------------
# Question generation
# ---------------------------------------------------------------------------

def test_generate_question_non_empty():
    q = gqa._generate_question(
        "Setup slack equals required minus arrival.",
        "unconstrained-timing-path-debugging-guide_compress.pdf",
        1,
    )
    assert len(q) > 0
    assert "?" in q


# ---------------------------------------------------------------------------
# Answer generation with citation tag
# ---------------------------------------------------------------------------

def test_generate_answer_includes_cite_tag():
    ans = gqa._generate_answer("Setup slack equals required minus arrival.", 2)
    assert "[C2]" in ans
    assert "setup slack" in ans.lower()


def test_generate_answer_already_has_tag():
    ans = gqa._generate_answer("Setup slack [C1].", 1)
    assert "[C1]" in ans


# ---------------------------------------------------------------------------
# Hard distractor mining (mocked Qdrant/BM25)
# ---------------------------------------------------------------------------

def test_mine_hard_same_doc_distractors_returns_same_doc():
    oracle = _make_chunk("oracle", "setup slack equals required minus arrival", "ssta.md", 1)
    same_doc_chunks = [
        _make_chunk("d1", "setup slack timing margin analysis", "ssta.md", 2),
        _make_chunk("d2", "hold slack equals arrival minus required", "ssta.md", 3),
        _make_chunk("d3", "metal 1 spacing is 0.14 um", "drc.md", 1),  # different doc
    ]
    all_chunks = [oracle] + same_doc_chunks

    class FakeBM25:
        def get_scores(self, tokens):
            return [0.0] * len(all_chunks)

    class FakeQdrant:
        def scroll(self, collection_name, offset, limit, with_payload, with_vectors):
            return [], None

    client = FakeQdrant()
    bm25 = FakeBM25()

    def fake_embed(texts):
        return [[0.1, 0.2] for _ in texts]

    result = gqa._mine_hard_same_doc_distractors(
        all_chunks, bm25, all_chunks, client, fake_embed, oracle, "setup slack question", top_k=2
    )
    # Should only return same-doc chunks (not drc.md)
    assert all(c.source == "ssta.md" for c in result)
    assert all(c.chunk_id != "oracle" for c in result)
    assert len(result) <= 2


# ---------------------------------------------------------------------------
# Answerable row building
# ---------------------------------------------------------------------------

def test_build_answerable_row_has_citation_tag():
    oracle = _make_chunk("oracle", "setup slack equals required minus arrival timing margin", "ssta.md", 1)
    all_chunks = [oracle]

    class FakeBM25:
        def get_scores(self, tokens):
            return [0.0]

    class FakeQdrant:
        def scroll(self, collection_name, offset, limit, with_payload, with_vectors):
            return [], None

    client = FakeQdrant()
    bm25 = FakeBM25()

    def fake_embed(texts):
        return [[0.1, 0.2] for _ in texts]

    contract = PromptContract(
        system_prompt="sys",
        chunk_wrapper="[C{i} | source: {doc_name}, p.{page}] {chunk_text}",
        abstention_string=ABSTENTION,
        temperature=0.2,
        top_p=0.9,
        enable_thinking=False,
        top_k=4,
        hybrid_limit=15,
    )

    row = gqa._build_answerable_row(
        oracle, all_chunks, bm25, all_chunks, client, fake_embed,
        contract, oracle_position=1, rng=__import__("random").Random(42),
    )

    answer = row["messages"][2]["content"]
    assert row["doc_id"] == "ssta.md"
    assert row["sample_type"] == "single_chunk_oracle"
    assert row["_gold_cite_tag"] == 1
    assert "[C1]" in answer
    assert row["_gold_chunk_ids"] == ["C1"]


def test_build_answerable_row_oracle_at_c4():
    oracle = _make_chunk("oracle", "setup slack equals required minus arrival timing margin analysis", "ssta.md", 1)
    # Add 3 distractor chunks so oracle can be placed at position 4
    all_chunks = [
        _make_chunk("d1", "metal 1 minimum spacing is 0.14 um", "ssta.md", 2),
        _make_chunk("d2", "hold slack equals arrival minus required", "ssta.md", 3),
        _make_chunk("d3", "clock uncertainty combines jitter and skew", "ssta.md", 4),
        oracle,
    ]

    class FakeBM25:
        def get_scores(self, tokens):
            return [0.0] * len(all_chunks)

    class FakeQdrant:
        def scroll(self, collection_name, offset, limit, with_payload, with_vectors):
            return [], None

    client = FakeQdrant()
    bm25 = FakeBM25()

    def fake_embed(texts):
        return [[0.1, 0.2] for _ in texts]

    contract = PromptContract(
        system_prompt="sys",
        chunk_wrapper="[C{i} | source: {doc_name}, p.{page}] {chunk_text}",
        abstention_string=ABSTENTION,
        temperature=0.2,
        top_p=0.9,
        enable_thinking=False,
        top_k=4,
        hybrid_limit=15,
    )

    row = gqa._build_answerable_row(
        oracle, all_chunks, bm25, all_chunks, client, fake_embed,
        contract, oracle_position=4, rng=__import__("random").Random(42),
    )
    answer = row["messages"][2]["content"]
    assert row["_gold_cite_tag"] == 4
    assert "[C4]" in answer
    assert row["_gold_chunk_ids"] == ["C4"]


# ---------------------------------------------------------------------------
# Refusal row building
# ---------------------------------------------------------------------------

def test_build_refusal_row():
    oracle = _make_chunk("oracle", "setup slack equals required minus arrival timing margin", "ssta.md", 1)
    all_chunks = [oracle] * 4  # 4 same-doc chunks

    contract = PromptContract(
        system_prompt="sys",
        chunk_wrapper="[C{i} | source: {doc_name}, p.{page}] {chunk_text}",
        abstention_string=ABSTENTION,
        temperature=0.2,
        top_p=0.9,
        enable_thinking=False,
        top_k=4,
        hybrid_limit=15,
    )

    row = gqa._build_refusal_row("ssta.md", all_chunks, contract, __import__("random").Random(42), 0)

    assert row["doc_id"] == "ssta.md"
    assert row["sample_type"] == "unanswerable"
    assert row["messages"][2]["content"] == ABSTENTION
    assert row["_gold_cite_tag"] == 0
    assert row["_gold_chunk_ids"] == []
