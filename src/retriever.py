"""Hybrid dense + BM25 retrieval with RRF fusion and FlashRank reranking.

CPU-lightweight: qdrant-client (dense), rank-bm25 (sparse), flashrank (rerank).
Heavy imports are lazy so ``import src.retriever`` works without packages.
"""

from __future__ import annotations

from typing import Callable

from src.config import Chunk, ChunkWithScore


def hybrid_search(
    client,
    collection_name: str,
    embed_fn: Callable[[list[str]], list[list[float]]] | None,
    bm25_index,
    bm25_chunks: list[Chunk],
    query: str,
    top_k: int = 8,
    hybrid_limit: int = 20,
    rrf_k: int = 60,
    reranker=None,
) -> list[ChunkWithScore]:
    """Dense Qdrant search + BM25, fused via RRF, reranked by FlashRank top-k.

    ``embed_fn`` may be ``None`` to run BM25-only retrieval (no dense search).
    """
    chunk_by_id = {c.chunk_id: c for c in bm25_chunks}

    # ---- Dense (Qdrant) ----
    dense_hits = []
    if embed_fn is not None:
        query_vector = embed_fn([query])[0]
        dense_hits = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=hybrid_limit,
        ).points

    # ---- Sparse (BM25) ----
    sparse_scores = bm25_index.get_scores(query.split())
    sparse_top = sorted(
        range(len(sparse_scores)), key=lambda i: sparse_scores[i], reverse=True
    )[:hybrid_limit]

    # ---- RRF fusion by chunk_id ----
    rrf: dict[str, float] = {}
    for rank, hit in enumerate(dense_hits):
        cid = None
        if hit.payload:
            cid = hit.payload.get("chunk_id")
        if cid is None and 0 <= hit.id < len(bm25_chunks):
            cid = bm25_chunks[hit.id].chunk_id
        if cid is None:
            continue
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
    for rank, idx in enumerate(sparse_top):
        cid = bm25_chunks[idx].chunk_id
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)

    ranked = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)
    candidate_ids = [cid for cid, _ in ranked[:hybrid_limit]]

    # ---- FlashRank rerank ----
    if reranker is None:
        from flashrank import Ranker, RerankRequest

        reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    passages = [{"id": cid, "text": chunk_by_id[cid].text} for cid in candidate_ids]
    try:
        from flashrank import RerankRequest  # noqa: F841

        reranked = reranker.rerank(RerankRequest(query=query, passages=passages))
    except TypeError:
        reranked = reranker.rerank(query=query, passages=passages)

    results: list[ChunkWithScore] = []
    for item in reranked[:top_k]:
        cid = item.get("id")
        if cid is None:
            text = item.get("text", "")
            cid = next((c.chunk_id for c in bm25_chunks if c.text == text), None)
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            continue
        results.append(
            ChunkWithScore(chunk=chunk, score=float(item.get("score", 0.0)))
        )
    return results