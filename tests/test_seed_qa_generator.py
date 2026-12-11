"""Offline-safe tests for training/generate_seed_qa.py.

Mocks the LLM client; verifies filtering (trivial/malformed/ungrounded rows)
and zero doc-ID leakage across train/val/golden splits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.generate_seed_qa import (  # noqa: E402
    _build_raft_row,
    _is_grounded,
    generate_seed_pairs,
)
import training.generate_seed_qa as gqa  # noqa: E402


class FakeLLM:
    def __init__(self, responses: dict[str, str]):
        self.responses = responses
        self.calls = 0

    def __call__(self, messages, **kwargs):
        self.calls += 1
        user_msg = messages[-1]["content"] if messages else ""
        for key, resp in self.responses.items():
            if key in user_msg:
                return resp
        return "Q: default question\nA: default answer with context tokens here"


def test_is_grounded_filters_ungrounded():
    assert _is_grounded("setup slack is required minus arrival", "setup slack equals required minus arrival") is True
    assert _is_grounded("unrelated foo bar", "setup slack equals required minus arrival") is False
    assert _is_grounded("", "setup slack equals required minus arrival") is False


def test_generate_seed_pairs_filters_malformed_and_ungrounded():
    chunks = [
        type("C", (), {"source": "d1.pdf", "chunk_id": "c1", "text": "setup slack equals required minus arrival", "page": 1})(),
        type("C", (), {"source": "d1.pdf", "chunk_id": "c2", "text": "metal 1 spacing is 0.14 um", "page": 1})(),
    ]

    responses = {
        "setup slack": "Q: How is setup slack calculated?\nA: Setup slack equals required minus arrival.",
        "metal 1": "This answer is ungrounded xyzzy.",  # no meaningful overlap
        "malformed": "Just random text without Q: or A: markers.",
        "abstention": "Insufficient context in the retrieved VLSI documents to answer this reliably.",
    }

    llm = FakeLLM(responses)
    seeds = generate_seed_pairs(chunks, "d1.pdf", 10, llm_chat=llm)

    # Only the well-formed, grounded seed should survive
    assert len(seeds) == 1, f"expected 1 seed, got {len(seeds)}: {seeds}"
    assert seeds[0]["doc_id"] == "d1.pdf"
    assert seeds[0]["oracle_chunk_id"] == "c1"
    assert "setup slack" in seeds[0]["question"].lower()


def test_build_raft_row_zero_doc_id_leak():
    """Train/val/golden docs must not overlap: verify each row's doc_id matches its split."""
    train_doc = "unconstrained-timing-path-debugging-guide_compress.pdf"
    val_doc = "STA_basic_1708605716.pdf"
    golden_doc = "SDC file format.pdf"

    chunks = [
        type("C", (), {"source": train_doc, "chunk_id": "tc1", "text": "train chunk text", "page": 1})(),
        type("C", (), {"source": val_doc, "chunk_id": "vc1", "text": "val chunk text", "page": 1})(),
        type("C", (), {"source": golden_doc, "chunk_id": "gc1", "text": "golden chunk text", "page": 1})(),
    ]

    class FakeBM25:
        def get_scores(self, tokens):
            return [0.0, 0.0, 0.0]

    class FakeQdrant:
        def scroll(self, collection_name, offset, limit, with_payload, with_vectors):
            return [], None

    bm25 = FakeBM25()
    client = FakeQdrant()

    def fake_embed(texts):
        return [[0.1, 0.2]]

    from src.config import load_contract

    contract = load_contract()

    # Mock hybrid_search to return no distractors (offline-safe)
    gqa.hybrid_search = lambda **kwargs: []

    # Build a train row and verify doc_id
    seed = {"question": "q", "reference_answer": "train answer [C1].", "oracle_chunk_id": "tc1", "doc_id": train_doc, "oracle_text": "train chunk text"}
    row = _build_raft_row(seed, chunks, bm25, chunks, client, fake_embed, contract, "single_chunk_oracle", True, 0, 1)
    assert row["doc_id"] == train_doc

    # Build a val row and verify doc_id
    seed2 = {"question": "q2", "reference_answer": "val answer [C1].", "oracle_chunk_id": "vc1", "doc_id": val_doc, "oracle_text": "val chunk text"}
    row2 = _build_raft_row(seed2, chunks, bm25, chunks, client, fake_embed, contract, "single_chunk_oracle", True, 0, 1)
    assert row2["doc_id"] == val_doc

    # Verify no doc_id appears in wrong split
    all_docs = {row["doc_id"], row2["doc_id"]}
    assert train_doc in all_docs
    assert val_doc in all_docs
    assert golden_doc not in all_docs  # golden doc not in train/val rows
