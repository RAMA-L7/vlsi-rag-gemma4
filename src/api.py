"""FastAPI service for the VLSI RAG application."""

from fastapi import FastAPI
from pydantic import BaseModel
from qdrant_client import QdrantClient

from src.config import load_contract, load_settings
from src.llm_client import LLMClient
from src.rag_pipeline import RAGPipeline

app = FastAPI()

_settings = load_settings()
_contract = load_contract()
_llm: LLMClient | None = None
_pipeline: RAGPipeline | None = None
_qdrant_client = None
# Whether document retrieval could be set up in this process (the embedded
# Qdrant store only allows one process at a time).
_retrieval_available: bool | None = None


def _get_qdrant() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient
        _qdrant_client = QdrantClient(path="storage/qdrant_db")
    return _qdrant_client


def _get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient(_settings, _contract)
    return _llm


class IngestBody(BaseModel):
    paths: list[str]


class QueryBody(BaseModel):
    question: str
    # Optional conversation history supplied by the client (the UI keeps the
    # per-session memory). When omitted, the service keeps its own history.
    history: list[dict] | None = None


def _build_pipeline() -> RAGPipeline:
    import pickle

    from src.ingest import ingest as ingest_fn, load_bm25
    from src.retriever import hybrid_search

    client = _get_qdrant()
    bm25_index, bm25_chunks = load_bm25("storage/bm25.pkl")
    _embedder = None

    def embed_fn(texts: list[str]) -> list[list[float]]:
        # Lazy-load the embedding model (same model used at ingest time).
        nonlocal _embedder
        if _embedder is None:
            from fastembed import TextEmbedding

            _embedder = TextEmbedding()
        return [vec.tolist() for vec in _embedder.embed(texts)]

    def retrieve_fn(query: str, top_k: int):
        return hybrid_search(
            client=client,
            collection_name="vlsi_docs",
            embed_fn=embed_fn,
            bm25_index=bm25_index,
            bm25_chunks=bm25_chunks,
            query=query,
            top_k=top_k,
            hybrid_limit=_contract.hybrid_limit,
        )

    return RAGPipeline(retrieve_fn, _get_llm(), _contract, memory_window=_contract.memory_window)


def get_pipeline() -> RAGPipeline:
    global _pipeline, _retrieval_available
    if _pipeline is None:
        try:
            _pipeline = _build_pipeline()
            _retrieval_available = True
        except Exception:  # pragma: no cover - runtime retrieval setup
            # Do not fail silently: log the reason (e.g. the Qdrant store is
            # locked by another process) and report it via /health.
            import logging

            logging.getLogger(__name__).exception(
                "Retrieval setup failed; running without document retrieval"
            )
            _retrieval_available = False
            _pipeline = RAGPipeline(
                lambda query, top_k: [], _get_llm(), _contract
            )
    return _pipeline


try:  # pragma: no cover - requires retrieval stack files at import time
    pipeline = _build_pipeline()
except Exception:
    pipeline = None


@app.get("/health")
def health() -> dict:
    get_pipeline()  # make sure the retrieval status has been determined
    return {"status": "ok", "retrieval": bool(_retrieval_available)}


@app.post("/ingest")
def ingest(body: IngestBody) -> dict:
    from qdrant_client import QdrantClient
    from fastembed import TextEmbedding
    from src.ingest import ingest as ingest_fn

    client = _get_qdrant()
    embedder = TextEmbedding()
    chunks = ingest_fn(
        body.paths, client=client, embed_fn=lambda texts: list(embedder.embed(texts))
    )
    return {"chunks": chunks}


@app.post("/query")
def query(body: QueryBody) -> dict:
    pipeline = get_pipeline()
    # Use the caller's conversation history when provided so memory is
    # per-session instead of shared between clients of this service.
    if body.history is not None:
        pipeline.chat_history = [dict(turn) for turn in body.history]
    result = pipeline.query(body.question)
    # Store the turn in chat history for memory (graceful if pipeline lacks it)
    if hasattr(pipeline, "add_turn"):
        pipeline.add_turn("user", body.question)
        pipeline.add_turn("assistant", result["answer"])
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "refused": result["refused"],
        "latency_s": result.get("latency_s"),
        "highlighted_answer": result.get("highlighted_answer"),
        "sources": [
            {
                "index": index,
                "source": chunk.source,
                "page": chunk.page,
                "text": chunk.text,
            }
            for index, chunk in enumerate(pipeline.last_chunks, start=1)
        ],
    }


@app.get("/stats")
def stats() -> dict:
    """Return document store statistics for the UI sidebar."""
    client = _get_qdrant()
    collections = client.get_collections()
    stats = {
        "collections": [],
        "total_chunks": 0,
        "total_files": 0,
        "files": {},
    }
    for c in collections.collections:
        info = client.get_collection(c.name)
        col_stats = {
            "name": c.name,
            "points_count": info.points_count,
            "vector_size": (
                info.config.params.vectors.size
                if info.config.params.vectors
                else None
            ),
            "distance": (
                info.config.params.vectors.distance.name
                if info.config.params.vectors
                else None
            ),
        }
        stats["collections"].append(col_stats)
        stats["total_chunks"] += info.points_count

        # Scroll through points to get source file breakdown
        all_points = []
        offset = None
        while True:
            result = client.scroll(
                collection_name=c.name,
                limit=200,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points, next_offset = result
            all_points.extend(points)
            if next_offset is None:
                break
            offset = next_offset

        sources = {}
        for pt in all_points:
            payload = pt.payload or {}
            source = payload.get("source", "unknown")
            if source not in sources:
                sources[source] = 0
            sources[source] += 1

        col_stats["files"] = sources
        stats["total_files"] = len(sources)
        stats["files"] = sources

    return stats