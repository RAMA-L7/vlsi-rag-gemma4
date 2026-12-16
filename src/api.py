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


def _build_pipeline() -> RAGPipeline:
    import pickle

    from src.ingest import ingest as ingest_fn, load_bm25
    from src.retriever import hybrid_search

    client = _get_qdrant()
    bm25_index, bm25_chunks = load_bm25("storage/bm25.pkl")

    def retrieve_fn(query: str, top_k: int):
        return hybrid_search(
            client=client,
            collection_name="vlsi_docs",
            embed_fn=None,
            bm25_index=bm25_index,
            bm25_chunks=bm25_chunks,
            query=query,
            top_k=top_k,
            hybrid_limit=_contract.hybrid_limit,
        )

    return RAGPipeline(retrieve_fn, _get_llm(), _contract)


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = _build_pipeline()
        except Exception:  # pragma: no cover - runtime retrieval setup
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
    return {"status": "ok"}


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