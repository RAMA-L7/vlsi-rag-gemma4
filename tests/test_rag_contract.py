"""Offline-safe tests for prompt/citation/refusal contract."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Chunk, ChunkWithScore, PromptContract  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.rag_pipeline import RAGPipeline  # noqa: E402


class FakeLLM:
    def __init__(self, answer: str):
        self.answer = answer
        self.last_latency_s = 0.1
        self.last_error = None

    def chat(self, messages, *, temperature=None, enable_thinking=None):
        return self.answer


def test_chunk_wrapper_format_matches_contract():
    contract = PromptContract(
        system_prompt="sys",
        chunk_wrapper="[C{i} | source: {doc_name}, p.{page}] {chunk_text}",
        abstention_string="Insufficient context in the retrieved VLSI documents to answer this reliably.",
        temperature=0.2,
        top_p=0.9,
        enable_thinking=False,
        top_k=4,
        hybrid_limit=15,
    )
    rendered = contract.chunk_wrapper.format(
        i=1, doc_name="ssta.md", page=3, chunk_text="setup slack equals required minus arrival"
    )
    assert rendered == "[C1 | source: ssta.md, p.3] setup slack equals required minus arrival"


def test_refused_when_exact_abstention():
    contract = PromptContract(
        system_prompt="sys",
        chunk_wrapper="[C{i} | source: {doc_name}, p.{page}] {chunk_text}",
        abstention_string="Insufficient context in the retrieved VLSI documents to answer this reliably.",
        temperature=0.2,
        top_p=0.9,
        enable_thinking=False,
        top_k=4,
        hybrid_limit=15,
    )
    retrieved = [
        ChunkWithScore(chunk=Chunk("c1", "t1", "ssta.md", 1), score=1.0),
        ChunkWithScore(chunk=Chunk("c2", "t2", "drc.md", 2), score=0.9),
    ]

    def retrieve_fn(query, top_k):
        return retrieved

    pipeline = RAGPipeline(retrieve_fn, FakeLLM(contract.abstention_string), contract)
    result = pipeline.query("what is X?")
    assert result["refused"] is True
    assert result["citations"] == []
    assert result["answer"] == contract.abstention_string


def test_citations_bounded_by_retrieved_chunks():
    contract = PromptContract(
        system_prompt="sys",
        chunk_wrapper="[C{i} | source: {doc_name}, p.{page}] {chunk_text}",
        abstention_string="Insufficient context in the retrieved VLSI documents to answer this reliably.",
        temperature=0.2,
        top_p=0.9,
        enable_thinking=False,
        top_k=4,
        hybrid_limit=15,
    )
    retrieved = [
        ChunkWithScore(chunk=Chunk("c1", "t1", "ssta.md", 1), score=1.0),
        ChunkWithScore(chunk=Chunk("c2", "t2", "drc.md", 2), score=0.9),
    ]

    def retrieve_fn(query, top_k):
        return retrieved

    pipeline = RAGPipeline(retrieve_fn, FakeLLM("The answer is [C1] and [C2] and [C9]."), contract)
    result = pipeline.query("what is X?")
    assert result["refused"] is False
    assert result["citations"] == ["[C1]", "[C2]"]
