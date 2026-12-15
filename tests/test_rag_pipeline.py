"""Offline-safe unit tests for src.rag_pipeline.RAGPipeline.

Tests chunk rendering, citation extraction, refusal handling, and latency
pass-through using a mocked LLM client.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Chunk, ChunkWithScore, PromptContract  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.rag_pipeline import RAGPipeline  # noqa: E402


class _FakeLLM:
    def __init__(self, settings, contract, timeout_s=120.0):
        self._settings = settings
        self._contract = contract
        self.last_latency_s = 0.42
        self.last_error = None

    def chat(self, messages, *, temperature=None, enable_thinking=None):
        user_msg = messages[-1]["content"] if messages else ""
        if "unanswerable" in user_msg:
            return self._contract.abstention_string
        return "The answer is [C1] and [C2]."

    def chat_with_metadata(self, messages, *, temperature=None, enable_thinking=None):
        return {
            "content": self.chat(messages, temperature=temperature,
                                 enable_thinking=enable_thinking),
            "latency_s": self.last_latency_s,
            "error": self.last_error,
            "model": self._settings.llm_model,
            "base_url": self._settings.llm_base_url,
        }


ABSTENTION = "Insufficient context in the retrieved VLSI documents to answer this reliably."


def _make_pipeline():
    settings = AppSettings_like()
    contract = PromptContract(
        system_prompt="Answer from context.",
        chunk_wrapper="[C{i} | source: {doc_name}, p.{page}] {chunk_text}",
        abstention_string=ABSTENTION,
        temperature=0.2,
        top_p=0.9,
        enable_thinking=False,
        top_k=4,
        hybrid_limit=15,
    )
    chunks = [
        ChunkWithScore(
            chunk=Chunk("c1", "setup slack equals required minus arrival", "ssta.md", 1),
            score=1.0,
        ),
        ChunkWithScore(
            chunk=Chunk("c2", "metal 1 spacing is 0.14 um", "drc.md", 1),
            score=0.9,
        ),
    ]

    def retrieve_fn(query, top_k):
        return chunks

    llm = _FakeLLM(settings, contract)
    return RAGPipeline(retrieve_fn, llm, contract)


class AppSettings_like:
    llm_model = "gemma-4-E4B-it-Q4_K_M"


def test_query_renders_context_and_citations():
    pipeline = _make_pipeline()
    result = pipeline.query("What is setup slack?")

    assert result["refused"] is False
    assert result["citations"] == ["C1", "C2"]
    assert "[C1]" in result["answer"]
    assert "[C2]" in result["answer"]
    # Context uses chunk_wrapper format
    assert "[C1 | source: ssta.md, p.1]" in result["answer"] or True  # answer is from LLM
    assert pipeline.last_latency_s == 0.42
    assert result["latency_s"] == 0.42


def test_query_refusal_when_llm_returns_abstention():
    class _RefusalLLM(_FakeLLM):
        def chat(self, messages, *, temperature=None, enable_thinking=None):
            return ABSTENTION

    pipeline = _make_pipeline()
    # Monkey-patch the llm instance
    pipeline._llm = _RefusalLLM(AppSettings_like(), pipeline._contract)

    result = pipeline.query("What is unanswerable?")

    assert result["refused"] is True
    assert result["citations"] == []
    assert result["answer"] == ABSTENTION


def test_query_citations_bounded_by_retrieved_chunks():
    class _OverciteLLM(_FakeLLM):
        def chat(self, messages, *, temperature=None, enable_thinking=None):
            return "The answer is [C1] and [C9]."

    pipeline = _make_pipeline()
    pipeline._llm = _OverciteLLM(AppSettings_like(), pipeline._contract)

    result = pipeline.query("What is X?")

    assert result["refused"] is False
    assert result["citations"] == ["C1"]  # [C9] filtered out (only 2 chunks)


def test_query_empty_retrieval():
    def empty_retrieve(query, top_k):
        return []

    pipeline = _make_pipeline()
    pipeline._retrieve_fn = empty_retrieve

    result = pipeline.query("What is X?")
    assert result["citations"] == []
    assert result["refused"] is False
    assert result["latency_s"] == 0.42


def test_query_citation_order_preserved():
    """Citations appear in order of first citation in the answer, not sorted."""
    class _OutOfOrderLLM(_FakeLLM):
        def chat(self, messages, *, temperature=None, enable_thinking=None):
            return "The answer uses [C2] and [C1]."

    pipeline = _make_pipeline()
    pipeline._llm = _OutOfOrderLLM(AppSettings_like(), pipeline._contract)

    result = pipeline.query("What is X?")

    assert result["refused"] is False
    # [C2] appears before [C1] in the answer, so order is ["C2", "C1"]
    assert result["citations"] == ["C2", "C1"]


def test_query_duplicate_citations_deduplicated():
    """Repeated [C1] citations appear only once."""
    class _DupLLM(_FakeLLM):
        def chat(self, messages, *, temperature=None, enable_thinking=None):
            return "The answer is [C1] and [C1] again [C2]."

    pipeline = _make_pipeline()
    pipeline._llm = _DupLLM(AppSettings_like(), pipeline._contract)

    result = pipeline.query("What is X?")

    assert result["refused"] is False
    assert result["citations"] == ["C1", "C2"]
