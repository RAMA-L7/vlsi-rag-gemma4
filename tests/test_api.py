"""Offline-safe tests for src/api.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

import src.api  # noqa: E402


class _FakeQdrant:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


class _FakeEmbedding:
    def embed(self, texts):
        return [[0.1, 0.2] for _ in texts]


class _FakePipeline:
    """Mock RAGPipeline that returns canned results."""

    def __init__(self, retrieve_fn, llm, contract):
        self._llm = llm
        self._contract = contract
        self.last_chunks = []
        self.last_latency_s = 0.5

    def query(self, question):
        user_msg = question.lower()
        if "unanswerable" in user_msg:
            return {
                "answer": self._contract.abstention_string,
                "citations": [],
                "refused": True,
                "latency_s": 0.5,
            }
        return {
            "answer": "The answer is [C1].",
            "citations": ["[C1]"],
            "refused": False,
            "latency_s": 0.5,
        }


def test_ingest_returns_integer_chunk_count(monkeypatch):
    """/ingest must return an integer chunk count, not len(int)."""

    def fake_ingest(paths, client, embed_fn=None, collection_name="vlsi_docs",
                    qdrant_path="storage/qdrant_db", bm25_path="storage/bm25.pkl"):
        return 42  # ingest returns int

    monkeypatch.setattr("src.ingest.ingest", fake_ingest)
    monkeypatch.setattr("qdrant_client.QdrantClient", _FakeQdrant)
    monkeypatch.setattr("fastembed.TextEmbedding", _FakeEmbedding)

    client = TestClient(src.api.app)
    response = client.post("/ingest", json={"paths": ["data/raw_docs/x.pdf"]})
    assert response.status_code == 200
    assert response.json() == {"chunks": 42}


def test_health_returns_ok():
    client = TestClient(src.api.app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    # /health also reports whether document retrieval could be set up.
    assert "retrieval" in data


def test_query_returns_answer_and_latency(monkeypatch):
    """/query returns answer, citations, refused, and latency_s."""
    monkeypatch.setattr("src.api.get_pipeline", lambda: _FakePipeline(None, None, None))
    monkeypatch.setattr("src.api._llm", None)
    monkeypatch.setattr("src.api._pipeline", None)

    client = TestClient(src.api.app)
    response = client.post("/query", json={"question": "What is X?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "citations" in data
    assert "refused" in data
    assert "latency_s" in data
    assert data["latency_s"] == 0.5
    assert data["citations"] == ["[C1]"]


def test_query_returns_refusal_on_llm_error(monkeypatch):
    """When LLM returns abstention, /query marks refused=True."""

    class _RefusalPipeline(_FakePipeline):
        def query(self, question):
            return {
                "answer": "Insufficient context in the retrieved VLSI documents to answer this reliably.",
                "citations": [],
                "refused": True,
                "latency_s": 0.5,
            }

    monkeypatch.setattr("src.api.get_pipeline", lambda: _RefusalPipeline(None, None, None))
    monkeypatch.setattr("src.api._llm", None)
    monkeypatch.setattr("src.api._pipeline", None)

    client = TestClient(src.api.app)
    response = client.post("/query", json={"question": "What is unanswerable?"})
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is True
    assert data["citations"] == []
    assert data["answer"] == "Insufficient context in the retrieved VLSI documents to answer this reliably."
