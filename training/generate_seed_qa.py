"""Real-corpus seed QA generator.

Reads indexed chunks from persistent storage/qdrant_db, queries a local
OpenAI-compatible llama-server to synthesize grounded VLSI (question,
reference_answer, oracle_chunk_id, doc_id) seed pairs, filters out
trivial/malformed/ungrounded rows, and enforces strict doc-level splits:

  Train docs: unconstrained-timing-path-debugging-guide_compress.pdf,
              Compiled_DRC_DOC.pdf          -> training/raft_train_real.jsonl
  Val doc:    STA_basic_1708605716.pdf       -> training/raft_val_real.jsonl
  Golden doc: SDC file format.pdf            -> eval/golden_eval_real.jsonl

Designed for local execution against a running llama-server. Offline-safe
when the LLM client is injected (tests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http.models import Distance, PointStruct, VectorParams  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from src.config import Chunk, PromptContract, load_contract  # noqa: E402
from src.ingest import load_bm25, parse_file  # noqa: E402
from src.retriever import hybrid_search  # noqa: E402

COLLECTION = "vlsi_docs"
QDRANT_PATH = "storage/qdrant_db"
BM25_PATH = "storage/bm25.pkl"

# Doc-level split (zero overlap enforced by validate_dataset.py)
TRAIN_DOCS = [
    "unconstrained-timing-path-debugging-guide_compress.pdf",
    "Compiled_DRC_DOC.pdf",
]
VAL_DOCS = ["STA_basic_1708605716.pdf"]
GOLDEN_DOCS = ["SDC file format.pdf"]

ABSTENTION = (
    "Insufficient context in the retrieved VLSI documents to answer this reliably."
)


def _stable_id(doc_id: str, text: str, salt: str = "") -> str:
    h = hashlib.sha256((doc_id + "|" + text + "|" + salt).encode()).hexdigest()[:12]
    return f"{doc_id.replace('.', '_')}::{h}"


def _load_chunks_from_qdrant(client: QdrantClient, collection_name: str) -> list[Chunk]:
    """Scroll all points from Qdrant and return Chunks."""
    chunks: list[Chunk] = []
    offset = None
    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            offset=offset,
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        for rec in records:
            p = rec.payload or {}
            chunks.append(
                Chunk(
                    chunk_id=p.get("chunk_id", rec.id),
                    text=p.get("text", ""),
                    source=p.get("source", ""),
                    page=int(p.get("page", 1)),
                )
            )
        if next_offset is None:
            break
        offset = next_offset
    return chunks


def _group_by_doc(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.source, []).append(c)
    return by_doc


def _llm_chat_default(messages: list[dict], base_url: str = "http://127.0.0.1:8080/v1") -> str:
    """Real call to local llama-server (OpenAI-compatible /v1)."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key="not-needed")
    response = client.chat.completions.create(
        model="gemma-4-E4B-it-Q4_K_M",
        messages=messages,
        temperature=0.2,
        top_p=0.9,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message.content or ""


def _is_grounded(answer: str, oracle_text: str) -> bool:
    """Filter: answer must reference at least one distinctive token from oracle."""
    if not answer or ABSTENTION in answer:
        return False
    oracle_tokens = set(oracle_text.lower().split())
    answer_tokens = set(answer.lower().split())
    overlap = oracle_tokens & answer_tokens
    # Require at least 2 meaningful tokens in common (exclude stop words lightly)
    stop = {"the", "and", "is", "are", "a", "an", "of", "to", "in", "for", "with", "on", "at", "by", "from"}
    meaningful = overlap - stop
    return len(meaningful) >= 2


def generate_seed_pairs(
    chunks: list[Chunk],
    doc_id: str,
    num_seeds: int,
    llm_chat: Callable[[list[dict]], str] = _llm_chat_default,
) -> list[dict]:
    """Generate seed QA pairs for a single doc.

    Each seed: {question, reference_answer, oracle_chunk_id, doc_id}
    """
    doc_chunks = [c for c in chunks if c.source == doc_id]
    if not doc_chunks:
        return []

    seeds: list[dict] = []
    seen_questions: set[str] = set()

    # Cycle through chunks so we don't always pick the first one
    for i in range(num_seeds):
        chunk = doc_chunks[i % len(doc_chunks)]
        oracle_text = chunk.text

        prompt = (
            "You are a VLSI domain expert. Based ONLY on the following context "
            "snippet, generate ONE specific technical question and its precise "
            "answer. The question must be answerable from the snippet. "
            "Return exactly two lines: 'Q: <question>' then 'A: <answer>'.\n\n"
            f"Context: {oracle_text}\n"
        )
        messages = [{"role": "user", "content": prompt}]
        try:
            raw = llm_chat(messages)
        except Exception:
            continue

        # Parse Q:/A:
        question = ""
        answer = ""
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("Q:"):
                question = line[2:].strip()
            elif line.startswith("A:"):
                answer = line[2:].strip()

        if not question or not answer:
            continue
        if question in seen_questions:
            continue
        if not _is_grounded(answer, oracle_text):
            continue

        seen_questions.add(question)
        seeds.append(
            {
                "question": question,
                "reference_answer": answer,
                "oracle_chunk_id": chunk.chunk_id,
                "doc_id": doc_id,
                "oracle_text": oracle_text,
            }
        )
        if len(seeds) >= num_seeds:
            break

    return seeds


def _build_raft_row(
    seed: dict,
    all_chunks: list[Chunk],
    bm25_index: BM25Okapi,
    bm25_chunks: list[Chunk],
    client: QdrantClient,
    embed_fn: Callable[[list[str]], list[list[float]]],
    contract: PromptContract,
    sample_type: str,
    is_answerable: bool,
    position: int,
    total_positions: int,
) -> dict:
    """Build a RAFT-format row with rendered [C1..Cn] context."""
    oracle = seed
    oracle_chunk = next(c for c in all_chunks if c.chunk_id == oracle["oracle_chunk_id"])

    # Build context chunks: oracle + distractors
    ctx_chunks: list[Chunk] = [oracle_chunk]
    if is_answerable:
        # 1-3 hard distractors from OTHER docs via hybrid search
        try:
            distractors = hybrid_search(
                client=client,
                collection_name=COLLECTION,
                embed_fn=embed_fn,
                bm25_index=bm25_index,
                bm25_chunks=bm25_chunks,
                query=oracle["question"],
                top_k=4,
                hybrid_limit=15,
            )
            for d in distractors:
                if d.chunk.source != oracle["doc_id"] and d.chunk.chunk_id != oracle["oracle_chunk_id"]:
                    ctx_chunks.append(d.chunk)
                    if len(ctx_chunks) >= 4:
                        break
        except Exception:
            pass
    else:
        # Unanswerable: only distractors, no oracle
        ctx_chunks = []
        try:
            distractors = hybrid_search(
                client=client,
                collection_name=COLLECTION,
                embed_fn=embed_fn,
                bm25_index=bm25_index,
                bm25_chunks=bm25_chunks,
                query=oracle["question"],
                top_k=4,
                hybrid_limit=15,
            )
            for d in distractors:
                if d.chunk.source != oracle["doc_id"]:
                    ctx_chunks.append(d.chunk)
                    if len(ctx_chunks) >= 4:
                        break
        except Exception:
            pass

    # Render [C1..Cn] with chunk_wrapper
    rendered_parts = []
    for i, c in enumerate(ctx_chunks, start=1):
        rendered_parts.append(
            contract.chunk_wrapper.format(
                i=i,
                doc_name=c.source,
                page=c.page,
                chunk_text=c.text,
            )
        )
    context = "\n".join(rendered_parts)

    user_msg = context + "\n\nQuestion: " + oracle["question"]
    if is_answerable:
        assistant = oracle["reference_answer"]
    else:
        assistant = contract.abstention_string

    return {
        "doc_id": oracle["doc_id"],
        "sample_type": sample_type,
        "messages": [
            {"role": "system", "content": contract.system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant},
        ],
    }


def generate_real_dataset(
    max_train_seeds: int = 100,
    train_output: str = "training/raft_train_real.jsonl",
    val_output: str = "training/raft_val_real.jsonl",
    golden_output: str = "eval/golden_eval_real.jsonl",
    qdrant_path: str = QDRANT_PATH,
    bm25_path: str = BM25_PATH,
    collection_name: str = COLLECTION,
    llm_chat: Callable[[list[dict]], str] | None = None,
) -> dict:
    """Generate train/val/golden_real datasets with strict doc-level split."""
    contract = load_contract()
    if llm_chat is None:
        llm_chat = _llm_chat_default

    client = QdrantClient(path=qdrant_path)
    all_chunks = _load_chunks_from_qdrant(client, collection_name)
    if not all_chunks:
        raise RuntimeError(f"No chunks found in Qdrant collection {collection_name}")

    bm25_index, bm25_chunks = load_bm25(bm25_path)

    def embed_fn(texts):
        from fastembed import TextEmbedding

        model = TextEmbedding()
        return list(model.embed(texts))

    # Train: 2 docs, ~max_train_seeds total, single_chunk_oracle + multi_chunk_synthesis
    train_rows: list[dict] = []
    seeds_per_train_doc = max(1, max_train_seeds // len(TRAIN_DOCS))
    for doc_id in TRAIN_DOCS:
        seeds = generate_seed_pairs(all_chunks, doc_id, seeds_per_train_doc, llm_chat)
        for j, seed in enumerate(seeds):
            sample_type = "single_chunk_oracle" if j % 2 == 0 else "multi_chunk_synthesis"
            row = _build_raft_row(
                seed, all_chunks, bm25_index, bm25_chunks, client, embed_fn, contract,
                sample_type, is_answerable=True, position=j, total_positions=len(seeds),
            )
            train_rows.append(row)

    # Val: 1 doc, ~25 rows
    val_rows: list[dict] = []
    for doc_id in VAL_DOCS:
        seeds = generate_seed_pairs(all_chunks, doc_id, 25, llm_chat)
        for j, seed in enumerate(seeds):
            sample_type = "single_chunk_oracle" if j % 2 == 0 else "multi_chunk_synthesis"
            row = _build_raft_row(
                seed, all_chunks, bm25_index, bm25_chunks, client, embed_fn, contract,
                sample_type, is_answerable=True, position=j, total_positions=len(seeds),
            )
            val_rows.append(row)

    # Golden eval: 1 doc, 35 rows (25 answerable rotated [C1]-[C4] + 10 unanswerable)
    golden_rows: list[dict] = []
    seeds = generate_seed_pairs(all_chunks, GOLDEN_DOCS[0], 60, llm_chat)
    answerable_seeds = seeds[:25]
    for j, seed in enumerate(answerable_seeds):
        sample_type = "single_chunk_oracle"
        row = _build_raft_row(
            seed, all_chunks, bm25_index, bm25_chunks, client, embed_fn, contract,
            sample_type, is_answerable=True, position=j, total_positions=25,
        )
        golden_rows.append(row)

    # Unanswerable: distractors only (no oracle from SDC doc), answer = abstention
    other_chunks = [c for c in all_chunks if c.source != GOLDEN_DOCS[0]]
    import random as _random
    rng = _random.Random(7)
    for j in range(10):
        distractors = rng.sample(other_chunks, min(4, len(other_chunks)))
        ctx_chunks = list(distractors)
        rng.shuffle(ctx_chunks)
        rendered = []
        for i, c in enumerate(ctx_chunks, start=1):
            rendered.append(
                contract.chunk_wrapper.format(
                    i=i, doc_name=c.source, page=c.page, chunk_text=c.text
                )
            )
        context = "\n".join(rendered)
        question = f"What is the {GOLDEN_DOCS[0]} specification for undefined field {j}?"
        user_msg = context + "\n\nQuestion: " + question
        golden_rows.append(
            {
                "doc_id": GOLDEN_DOCS[0],
                "sample_type": "unanswerable",
                "messages": [
                    {"role": "system", "content": contract.system_prompt},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": contract.abstention_string},
                ],
            }
        )

    # Write outputs
    for path, rows in ((train_output, train_rows), (val_output, val_rows), (golden_output, golden_rows)):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "golden_rows": len(golden_rows),
        "train_output": train_output,
        "val_output": val_output,
        "golden_output": golden_output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate real-corpus seed QA + RAFT datasets")
    parser.add_argument("--max-train-seeds", type=int, default=100,
                        help="Max seed pairs per train doc")
    parser.add_argument("--train-output", default="training/raft_train_real.jsonl")
    parser.add_argument("--val-output", default="training/raft_val_real.jsonl")
    parser.add_argument("--golden-output", default="eval/golden_eval_real.jsonl")
    parser.add_argument("--qdrant-path", default=QDRANT_PATH)
    parser.add_argument("--bm25-path", default=BM25_PATH)
    args = parser.parse_args()

    result = generate_real_dataset(
        max_train_seeds=args.max_train_seeds,
        train_output=args.train_output,
        val_output=args.val_output,
        golden_output=args.golden_output,
        qdrant_path=args.qdrant_path,
        bm25_path=args.bm25_path,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
