"""PDF/Markdown ingestion and chunking into Qdrant + BM25.

CPU-lightweight stack: pymupdf4llm, langchain-text-splitters, rank-bm25,
fastembed (injected as embed_fn). Heavy imports are lazy so ``import src.ingest``
works without optional packages installed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from src.config import Chunk


def parse_markdown(path: str) -> list[dict[str, Any]]:
    """Read a markdown file and split into page blocks.

    A page is text between ``# Page N`` markers; if none exist the whole file is
    one page numbered 1.
    """
    text = Path(path).read_text(encoding="utf-8")
    source = Path(path).name
    pages: list[dict[str, Any]] = []
    parts = re.split(r"\n# Page (\d+)\n", text)
    if len(parts) == 1:
        if text.strip():
            pages.append({"text": text.strip(), "source": source, "page": 1})
    else:
        idx = 1
        while idx + 1 < len(parts):
            page_num = int(parts[idx])
            page_text = parts[idx + 1]
            if page_text.strip():
                pages.append(
                    {"text": page_text.strip(), "source": source, "page": page_num}
                )
            idx += 2
    return pages


def chunk_pages(
    pages: list[dict[str, Any]], chunk_size: int = 500, chunk_overlap: int = 70
) -> list[Chunk]:
    """MarkdownHeaderTextSplitter then RecursiveCharacterTextSplitter -> Chunks."""
    from langchain_text_splitters import (
        MarkdownHeaderTextSplitter,
        RecursiveCharacterTextSplitter,
    )

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks: list[Chunk] = []
    counter = 0
    for page in pages:
        docs = header_splitter.split_text(page["text"])
        for doc in docs:
            for sub in recursive_splitter.split_documents([doc]):
                counter += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{page['source']}::p{page['page']}::c{counter}",
                        text=sub.page_content,
                        source=page["source"],
                        page=page["page"],
                    )
                )
    return chunks


def _default_embed_fn(texts: list[str]) -> list[list[float]]:
    from fastembed import TextEmbedding

    model = TextEmbedding()
    return list(model.embed(texts))


def ingest(
    paths: list[str],
    client,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    collection_name: str = "vlsi_docs",
    qdrant_path: str = "storage/qdrant_db",
    bm25_path: str = "storage/bm25.pkl",
) -> int:
    """Parse + chunk all paths, embed, upsert to Qdrant, build + save BM25.

    Returns the number of chunks indexed.
    """
    if embed_fn is None:
        embed_fn = _default_embed_fn

    from qdrant_client.http.models import Distance, PointStruct, VectorParams

    all_chunks: list[Chunk] = []
    for path in paths:
        pages = parse_markdown(path)
        all_chunks.extend(chunk_pages(pages))

    if not all_chunks:
        return 0

    texts = [c.text for c in all_chunks]
    vectors = embed_fn(texts)
    dim = len(vectors[0])

    try:
        client.delete_collection(collection_name=collection_name)
    except Exception:
        pass
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = [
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
    ]
    client.upsert(collection_name=collection_name, points=points)

    from rank_bm25 import BM25Okapi
    import pickle

    bm25 = BM25Okapi([t.split() for t in texts])
    bm25_path_obj = Path(bm25_path)
    bm25_path_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_path_obj, "wb") as handle:
        pickle.dump((bm25, all_chunks), handle)

    return len(all_chunks)


def save_bm25(index, chunks: list[Chunk], path: str) -> None:
    import pickle
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as handle:
        pickle.dump((index, chunks), handle)


def load_bm25(path: str):
    import pickle
    with open(path, "rb") as handle:
        return pickle.load(handle)
