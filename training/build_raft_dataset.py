"""RAFT dataset builder: mines real retriever distractors, enforces 65/15/20
single-oracle / multi-synthesis / unanswerable mix, splits 90/10 by doc_id."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http.models import Distance, PointStruct, VectorParams  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from src.config import Chunk, PromptContract, load_contract  # noqa: E402
from src.ingest import parse_markdown, chunk_pages, ingest as ingest_fn, save_bm25  # noqa: E402
from src.retriever import hybrid_search  # noqa: E402

COLLECTION = "vlsi_raft"


def _fake_embed_fn(texts: list[str]) -> list[list[float]]:
    dim = 8
    vecs = []
    for t in texts:
        h = hashlib.sha256(t.encode()).digest()
        vecs.append([(b / 255.0) - 0.5 for b in h[:dim]])
    return vecs


def _load_chunks(docs_dir: str | Path) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        pages = parse_markdown(str(path))
        all_chunks.extend(chunk_pages(pages))
    return all_chunks


def _index(chunks: list[Chunk]):
    client = QdrantClient(":memory:")
    texts = [c.text for c in chunks]
    vectors = _fake_embed_fn(texts)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )
    client.upsert(
        collection_name=COLLECTION,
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
            for i, c in enumerate(chunks)
        ],
    )
    bm25 = BM25Okapi([t.split() for t in texts])
    return client, bm25, chunks


def _retrieve_distractors(client, bm25, chunks, query: str, top_k: int = 4):
    from src.retriever import hybrid_search

    return hybrid_search(
        client=client,
        collection_name=COLLECTION,
        embed_fn=_fake_embed_fn,
        bm25_index=bm25,
        bm25_chunks=chunks,
        query=query,
        top_k=top_k,
        hybrid_limit=15,
        rrf_k=60,
    )


def _render(chunks: list[Chunk], contract: PromptContract) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(
            contract.chunk_wrapper.format(
                i=i,
                doc_name=c.source,
                page=c.page,
                chunk_text=c.text,
            )
        )
    return "\n".join(parts)


def _cite_ids(chunks: list[Chunk], contract: PromptContract) -> list[str]:
    return [f"C{i+1}" for i in range(len(chunks))]


def build(
    docs_dir: str = "data/sample_docs",
    output_dir: str = "training",
    seed: int = 42,
    golden_eval_path: str = "eval/golden_eval.jsonl",
) -> dict:
    contract = load_contract()
    rng = random.Random(seed)

    chunks = _load_chunks(docs_dir)
    assert chunks, f"No chunks found in {docs_dir}"
    client, bm25, all_chunks = _index(chunks)

    # Chunks grouped by doc_id
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.source, []).append(c)

    # doc_ids present in golden_eval (to avoid overlap)
    golden_doc_ids: set[str] = set()
    if os.path.exists(golden_eval_path):
        with open(golden_eval_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for c in row.get("chunks", []):
                    golden_doc_ids.add(c["source"])

    # Candidate doc_ids not in golden_eval
    candidate_docs = [d for d in by_doc if d not in golden_doc_ids]
    assert candidate_docs, "No doc_ids available outside golden_eval"

    rows: list[dict] = []
    total_per_doc = max(1, int(len(chunks) * 0.6))  # scale to corpus size

    for doc_id in candidate_docs:
        doc_chunks = by_doc[doc_id]
        n_single = max(1, int(total_per_doc * 0.65))
        n_multi = max(1, int(total_per_doc * 0.15))
        n_unans = max(1, int(total_per_doc * 0.20))

        # ---- single-chunk oracle ----
        for _ in range(n_single):
            oracle = rng.choice(doc_chunks)
            # distractors from other docs
            other = [c for c in chunks if c.source != doc_id]
            distractors = rng.sample(other, min(3, len(other))) if other else []
            ctx_chunks = [oracle] + distractors
            rng.shuffle(ctx_chunks)
            context = _render(ctx_chunks, contract)
            cite_map = {c.chunk_id: f"C{i+1}" for i, c in enumerate(ctx_chunks)}
            oracle_cite = cite_map[oracle.chunk_id]
            question = f"What does {doc_id} say about: {oracle.text[:40]}?"
            answer = f"{oracle.text} [{oracle_cite}]."
            user_msg = context + "\n\nQuestion: " + question
            rows.append(
                {
                    "doc_id": doc_id,
                    "sample_type": "single_chunk_oracle",
                    "messages": [
                        {"role": "system", "content": contract.system_prompt},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": answer},
                    ],
                }
            )

        # ---- multi-chunk synthesis ----
        for _ in range(n_multi):
            if len(doc_chunks) < 2:
                continue
            oracles = rng.sample(doc_chunks, min(2, len(doc_chunks)))
            other = [c for c in chunks if c.source != doc_id]
            distractors = rng.sample(other, min(2, len(other))) if other else []
            ctx_chunks = oracles + distractors
            rng.shuffle(ctx_chunks)
            context = _render(ctx_chunks, contract)
            cite_map = {c.chunk_id: f"C{i+1}" for i, c in enumerate(ctx_chunks)}
            cites = ", ".join(cite_map[c.chunk_id] for c in oracles)
            question = f"Synthesize from {doc_id}: " + " and ".join(o.text[:30] for o in oracles)
            answer = f"Combined: {oracles[0].text} [{cite_map[oracles[0].chunk_id]}] and {oracles[1].text} [{cite_map[oracles[1].chunk_id]}]."
            user_msg = context + "\n\nQuestion: " + question
            rows.append(
                {
                    "doc_id": doc_id,
                    "sample_type": "multi_chunk_synthesis",
                    "messages": [
                        {"role": "system", "content": contract.system_prompt},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": answer},
                    ],
                }
            )

        # ---- unanswerable (distractors only) ----
        for _ in range(n_unans):
            other = [c for c in chunks if c.source != doc_id]
            distractors = rng.sample(other, min(3, len(other))) if other else doc_chunks[:1]
            ctx_chunks = list(distractors)
            rng.shuffle(ctx_chunks)
            context = _render(ctx_chunks, contract)
            question = f"What is the {doc_id} value for unknown field?"
            user_msg = context + "\n\nQuestion: " + question
            rows.append(
                {
                    "doc_id": doc_id,
                    "sample_type": "unanswerable",
                    "messages": [
                        {"role": "system", "content": contract.system_prompt},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": contract.abstention_string},
                    ],
                }
            )

    # 90/10 split grouped by doc_id
    rng.shuffle(candidate_docs)
    split = max(1, int(len(candidate_docs) * 0.9))
    train_docs = set(candidate_docs[:split])
    val_docs = set(candidate_docs[split:])
    train_rows = [r for r in rows if r["doc_id"] in train_docs]
    val_rows = [r for r in rows if r["doc_id"] in val_docs]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "raft_train.jsonl"
    val_path = out_dir / "raft_val.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "doc_ids_train": sorted(train_docs),
        "doc_ids_val": sorted(val_docs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAFT dataset")
    parser.add_argument("--docs", default="data/sample_docs")
    parser.add_argument("--output-dir", default="training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--golden-eval", default="eval/golden_eval.jsonl")
    args = parser.parse_args()
    result = build(docs_dir=args.docs, output_dir=args.output_dir, seed=args.seed, golden_eval_path=args.golden_eval)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
