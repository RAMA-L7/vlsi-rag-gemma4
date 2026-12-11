"""Offline-safe tests for hybrid retrieval with mocked embeddings and reranker."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http.models import Distance, PointStruct, VectorParams  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from src.config import Chunk, ChunkWithScore  # noqa: E402
from src.retriever import hybrid_search  # noqa: E402

COLLECTION = "vlsi_docs"


class FakeRanker:
    def rerank(self, query, passages):
        # Return passages in reverse order with dummy scores to prove rerank path ran
        return [
            {"id": p["id"], "text": p["text"], "score": float(i)}
            for i, p in enumerate(reversed(passages))
        ]


def _fake_embed_fn(texts):
    dim = 8
    vecs = []
    for t in texts:
        h = __import__("hashlib").sha256(t.encode()).digest()
        vec = [(b / 255.0) - 0.5 for b in h[:dim]]
        vecs.append(vec)
    return vecs


def _build_client_and_chunks():
    client = QdrantClient(":memory:")
    chunks = [
        Chunk(chunk_id="a::p1::c1", text="setup slack equals data required time", source="ssta.md", page=1),
        Chunk(chunk_id="a::p1::c2", text="metal 1 minimum spacing is 0.14 um", source="drc.md", page=1),
        Chunk(chunk_id="a::p1::c3", text="clock uncertainty combines jitter and skew", source="ssta.md", page=2),
        Chunk(chunk_id="a::p1::c4", text="via minimum size is 0.26 um by 0.26 um", source="drc.md", page=2),
        Chunk(chunk_id="a::p1::c5", text="hold slack equals arrival minus required", source="ssta.md", page=3),
    ]
    vectors = _fake_embed_fn([c.text for c in chunks])
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )
    client.upsert(
        collection_name=COLLECTION,
        points=[
            PointStruct(id=i, vector=vectors[i], payload={"text": c.text, "source": c.source, "page": c.page, "chunk_id": c.chunk_id})
            for i, c in enumerate(chunks)
        ],
    )
    bm25 = BM25Okapi([c.text.split() for c in chunks])
    return client, chunks, bm25


def test_hybrid_search_returns_top_k():
    client, chunks, bm25 = _build_client_and_chunks()
    results = hybrid_search(
        client=client,
        collection_name=COLLECTION,
        embed_fn=_fake_embed_fn,
        bm25_index=bm25,
        bm25_chunks=chunks,
        query="setup slack",
        top_k=4,
        hybrid_limit=15,
        rrf_k=60,
        reranker=FakeRanker(),
    )
    assert len(results) == 4
    assert all(isinstance(r, ChunkWithScore) for r in results)


def test_hybrid_search_uses_retrieved_chunks():
    client, chunks, bm25 = _build_client_and_chunks()
    results = hybrid_search(
        client=client,
        collection_name=COLLECTION,
        embed_fn=_fake_embed_fn,
        bm25_index=bm25,
        bm25_chunks=chunks,
        query="metal spacing",
        top_k=2,
        hybrid_limit=15,
        rrf_k=60,
        reranker=FakeRanker(),
    )
    assert len(results) == 2
    ids = {r.chunk.chunk_id for r in results}
    assert ids <= {c.chunk_id for c in chunks}
