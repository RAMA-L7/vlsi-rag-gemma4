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
    assert response.json() == {"status": "ok"}
