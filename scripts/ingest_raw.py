"""Real-corpus ingestion CLI: scans data/raw_docs/ and ingests into persistent
storage/qdrant_db + BM25 index via src/ingest.py. Prints per-file chunk counts
and total. Never touches eval/ or src/ RAG logic."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http.models import Distance, PointStruct, VectorParams  # noqa: E402

from src.config import Chunk  # noqa: E402
from src.ingest import (  # noqa: E402
    chunk_pages,
    ingest as ingest_fn,
    load_bm25,
    parse_markdown,
    save_bm25,
)
from src.retriever import hybrid_search  # noqa: E402

SUPPORTED = {".pdf", ".md", ".txt", ".v", ".sdc"}


def _try_pymupdf4llm(path: Path) -> str | None:
    """Best-effort PDF->Markdown via pymupdf4llm; returns None if unavailable."""
    try:
        import pymupdf4llm  # type: ignore

        return pymupdf4llm.to_markdown(str(path))
    except Exception:
        return None


def scan_and_ingest(
    raw_dir: str = "data/raw_docs",
    qdrant_path: str = "storage/qdrant_db",
    bm25_path: str = "storage/bm25.pkl",
    collection_name: str = "vlsi_docs",
) -> dict:
    from fastembed import TextEmbedding

    raw_path = Path(raw_dir)
    files = sorted(
        [p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED]
    )
    if not files:
        return {"files": {}, "total": 0, "message": f"No supported files in {raw_dir}"}

    embedder = TextEmbedding()
    client = QdrantClient(path=qdrant_path)

    all_chunks: list[Chunk] = []
    per_file: dict[str, int] = {}

    for f in files:
        suffix = f.suffix.lower()
        text: str | None = None
        if suffix == ".pdf":
            text = _try_pymupdf4llm(f)
            if text is None:
                text = f.read_text(encoding="utf-8", errors="replace")
        else:
            text = f.read_text(encoding="utf-8", errors="replace")

        if not text or not text.strip():
            per_file[f.name] = 0
            continue

        pages = [{"text": text.strip(), "source": f.name, "page": 1}]
        chunks = chunk_pages(pages)
        per_file[f.name] = len(chunks)
        all_chunks.extend(chunks)

    if not all_chunks:
        return {"files": per_file, "total": 0, "message": "No chunks produced"}

    texts = [c.text for c in all_chunks]
    vectors = list(embedder.embed(texts))
    dim = len(vectors[0])

    try:
        client.delete_collection(collection_name=collection_name)
    except Exception:
        pass
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=i,
                vector=vectors[i],
                payload={
                    "text": c.text,
                    "source": c.source,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                },
            )
            for i, c in enumerate(all_chunks)
        ],
    )

    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([t.split() for t in texts])
    bm25_p = Path(bm25_path)
    bm25_p.parent.mkdir(parents=True, exist_ok=True)
    save_bm25(bm25, all_chunks, str(bm25_p))

    return {"files": per_file, "total": len(all_chunks), "message": "OK"}


def retrieve_and_print(
    query: str,
    qdrant_path: str = "storage/qdrant_db",
    bm25_path: str = "storage/bm25.pkl",
    collection_name: str = "vlsi_docs",
    top_k: int = 4,
) -> None:
    from fastembed import TextEmbedding

    client = QdrantClient(path=qdrant_path)
    bm25_index, bm25_chunks = load_bm25(bm25_path)
    embedder = TextEmbedding()

    results = hybrid_search(
        client=client,
        collection_name=collection_name,
        embed_fn=lambda t: list(embedder.embed(t)),
        bm25_index=bm25_index,
        bm25_chunks=bm25_chunks,
        query=query,
        top_k=top_k,
    )
    print(f"\nQuery: {query}")
    for r in results:
        c = r.chunk
        print(f"  [{c.source}, p.{c.page}] {c.text[:120]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw VLSI corpus into persistent Qdrant+BM25")
    parser.add_argument("--raw-dir", default="data/raw_docs")
    parser.add_argument("--qdrant-path", default="storage/qdrant_db")
    parser.add_argument("--bm25-path", default="storage/bm25.pkl")
    parser.add_argument("--collection", default="vlsi_docs")
    parser.add_argument("--query", action="append", help="Retrieval query to run after ingest")
    args = parser.parse_args()

    result = scan_and_ingest(
        raw_dir=args.raw_dir,
        qdrant_path=args.qdrant_path,
        bm25_path=args.bm25_path,
        collection_name=args.collection,
    )
    print(json.dumps(result, indent=2))

    if result["total"] > 0:
        for q in (args.query or []):
            retrieve_and_print(q, args.qdrant_path, args.bm25_path, args.collection)


if __name__ == "__main__":
    main()
