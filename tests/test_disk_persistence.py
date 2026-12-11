"""Disk persistence tests for ingest + retriever using real temp disk."""

from __future__ import annotations

import gc
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http.models import Distance, PointStruct, VectorParams  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from src.config import Chunk  # noqa: E402
from src.ingest import save_bm25, load_bm25  # noqa: E402
from src.retriever import hybrid_search  # noqa: E402


def _fake_embed_fn(texts):
    dim = 8
    out = []
    for t in texts:
        h = __import__("hashlib").sha256(t.encode()).digest()
        out.append([(b / 255.0) - 0.5 for b in h[:dim]])
    return out


def _make_chunks():
    return [
        Chunk("c1", "setup slack equals required minus arrival", "ssta.md", 1),
        Chunk("c2", "metal 1 minimum spacing is 0.14 um", "drc.md", 1),
        Chunk("c3", "clock uncertainty combines jitter and skew", "ssta.md", 2),
    ]


def _setup_on_disk(d):
    qdrant_path = os.path.join(d, "qdrant_db")
    bm25_path = os.path.join(d, "bm25.pkl")
    client = QdrantClient(path=qdrant_path)
    chunks = _make_chunks()
    texts = [c.text for c in chunks]
    vectors = _fake_embed_fn(texts)
    client.create_collection(
        collection_name="vlsi_docs",
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )
    client.upsert(
        collection_name="vlsi_docs",
        points=[
            PointStruct(id=i, vector=vectors[i], payload={"text": c.text, "source": c.source, "page": c.page, "chunk_id": c.chunk_id})
            for i, c in enumerate(chunks)
        ],
    )
    save_bm25(BM25Okapi([t.split() for t in texts]), chunks, bm25_path)
    return client, chunks, texts, qdrant_path, bm25_path


def _cleanup(d, client):
    try:
        del client
    except Exception:
        pass
    gc.collect()
    shutil.rmtree(d, ignore_errors=True)


def test_bm25_disk_roundtrip():
    d = tempfile.mkdtemp()
    try:
        client, chunks, texts, qdrant_path, bm25_path = _setup_on_disk(d)
        bm25_idx, loaded_chunks = load_bm25(bm25_path)
        assert len(loaded_chunks) == 3
        assert loaded_chunks[0].chunk_id == "c1"
        assert bm25_idx.get_scores("setup".split())[0] > 0
        # Qdrant collection persisted on disk
        infos = client.get_collections().collections
        names = {c.name for c in infos}
        assert "vlsi_docs" in names
    finally:
        _cleanup(d, client)


def test_hybrid_search_with_reloaded_bm25():
    d = tempfile.mkdtemp()
    try:
        client, chunks, texts, qdrant_path, bm25_path = _setup_on_disk(d)
        bm25_idx, loaded_chunks = load_bm25(bm25_path)
        results = hybrid_search(
            client=client,
            collection_name="vlsi_docs",
            embed_fn=_fake_embed_fn,
            bm25_index=bm25_idx,
            bm25_chunks=loaded_chunks,
            query="setup slack",
            top_k=3,
            hybrid_limit=10,
            rrf_k=60,
        )
        assert 1 <= len(results) <= 3
        assert all(hasattr(r, "chunk") and hasattr(r, "score") for r in results)
    finally:
        _cleanup(d, client)
