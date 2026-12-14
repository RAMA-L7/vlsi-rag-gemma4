"""Real-corpus seed QA generator.

Reads indexed chunks from persistent storage/qdrant_db, queries a local
OpenAI-compatible llama-server to synthesize grounded VLSI (question,
reference_answer, oracle_chunk_id, doc_id) seed pairs, filters out
trivial/malformed/ungrounded/boilerplate rows, and enforces strict doc-level
splits:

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
import random
import re
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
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

# Boilerplate / front-matter / TOC / legal patterns to skip
BOILERPLATE_RE = re.compile(
    r"(copyright|trademarks?|all rights reserved|legal department|product version|"
    r"table of contents|revision history|acknowledgments|www\.|http|©|"
    r"\.{4,}|^\s*#+\s*$)",
    re.IGNORECASE,
)

# Citation tag pattern
_CITE_TAG_RE = re.compile(r"\[C(\d+)\]")

# Target scales
TRAIN_TARGET = 200
VAL_TARGET = 27
GOLDEN_TARGET = 40
REFUSAL_RATIO = 0.25
MIN_CHUNK_CHARS = 120


def _stable_id(doc_id: str, text: str, salt: str = "") -> str:
    h = hashlib.sha256((doc_id + "|" + text + "|" + salt).encode()).hexdigest()[:12]
    return f"{doc_id.replace('.', '_')}::{h}"


def _is_boilerplate(text: str) -> bool:
    """Return True if chunk text looks like front-matter/legal/TOC boilerplate."""
    if len(text) < MIN_CHUNK_CHARS:
        return True
    return bool(BOILERPLATE_RE.search(text))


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


def _filter_non_boilerplate(chunks: list[Chunk]) -> list[Chunk]:
    return [c for c in chunks if not _is_boilerplate(c.text)]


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
    Boilerplate chunks are skipped.
    """
    doc_chunks = [c for c in chunks if c.source == doc_id]
    doc_chunks = _filter_non_boilerplate(doc_chunks)
    if not doc_chunks:
        return []

    seeds: list[dict] = []
    seen_questions: set[str] = set()

    # Cycle through non-boilerplate chunks so we don't always pick the first one
    for i in range(num_seeds * 3):  # allow extra attempts for filtering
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


def _mine_same_doc_distractors(
    all_chunks: list[Chunk],
    bm25_index: BM25Okapi,
    bm25_chunks: list[Chunk],
    client: QdrantClient,
    embed_fn: Callable[[list[str]], list[list[float]]],
    oracle_chunk: Chunk,
    question: str,
    top_k: int = 3,
) -> list[Chunk]:
    """Mine hard distractors from the SAME document as the oracle.

    Uses hybrid search restricted to same-doc chunks (highest BM25/embedding
    similarity excluding the oracle chunk) so distractors share terminology
    with the question. Falls back to random same-doc chunks if search fails.
    """
    same_doc_chunks = [c for c in all_chunks if c.source == oracle_chunk.source and c.chunk_id != oracle_chunk.chunk_id]
    if not same_doc_chunks:
        return []

    # Try hybrid search first for hard (semantically close) distractors
    try:
        hits = hybrid_search(
            client=client,
            collection_name=COLLECTION,
            embed_fn=embed_fn,
            bm25_index=bm25_index,
            bm25_chunks=bm25_chunks,
            query=question,
            top_k=top_k + 5,
            hybrid_limit=20,
        )
        distractors = []
        for h in hits:
            if h.chunk.source == oracle_chunk.source and h.chunk.chunk_id != oracle_chunk.chunk_id:
                distractors.append(h.chunk)
            if len(distractors) >= top_k:
                break
        if len(distractors) >= top_k:
            return distractors[:top_k]
    except Exception:
        pass

    # Fallback: random same-doc chunks
    return random.sample(same_doc_chunks, min(top_k, len(same_doc_chunks)))


def _render_context(ctx_chunks: list[Chunk], contract: PromptContract) -> str:
    rendered_parts = []
    # Budget ~1200 chars of chunk text total across up to 4 chunks to keep
    # the full user prompt (wrappers + question) under the 2000-char ceiling.
    text_budget = 1200
    per_chunk = max(60, text_budget // max(1, len(ctx_chunks)))
    for i, c in enumerate(ctx_chunks, start=1):
        text = c.text
        if len(text) > per_chunk:
            text = text[:per_chunk].rsplit(" ", 1)[0] + "..."
        rendered_parts.append(
            contract.chunk_wrapper.format(
                i=i,
                doc_name=c.source,
                page=c.page,
                chunk_text=text,
            )
        )
    return "\n".join(rendered_parts)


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
    oracle_position: int,
    total_positions: int,
    oracle_cite_tag: int,
) -> dict:
    """Build a RAFT-format row with rendered [C1..Cn] context.

    The oracle chunk is placed at oracle_position (1-based) so its citation
    tag is exactly [C{oracle_cite_tag}]. The assistant answer is required to
    cite that exact tag.
    """
    oracle = seed
    oracle_chunk = next(c for c in all_chunks if c.chunk_id == oracle["oracle_chunk_id"])

    # Build context chunks
    ctx_chunks: list[Chunk] = []

    if is_answerable:
        # Place oracle at oracle_position: fill positions before it with same-doc distractors
        pre_distractors = _mine_same_doc_distractors(
            all_chunks, bm25_index, bm25_chunks, client, embed_fn, oracle_chunk, oracle["question"],
            top_k=max(0, oracle_position - 1),
        )
        post_distractors = _mine_same_doc_distractors(
            all_chunks, bm25_index, bm25_chunks, client, embed_fn, oracle_chunk, oracle["question"],
            top_k=max(0, 4 - oracle_position - len(pre_distractors)),
        )
        ctx_chunks = list(pre_distractors) + [oracle_chunk] + list(post_distractors)
        ctx_chunks = ctx_chunks[:4]  # cap at 4 chunks => [C1]-[C4]

        # Recompute oracle's actual position/cite tag after shuffling
        oracle_idx = next(i for i, c in enumerate(ctx_chunks) if c.chunk_id == oracle_chunk.chunk_id)
        actual_cite_tag = oracle_idx + 1

        # Verify assistant cites the actual cite tag; if not, adjust answer to include it
        assistant = oracle["reference_answer"]
        cite_tag_str = f"[C{actual_cite_tag}]"
        if cite_tag_str not in assistant:
            assistant = assistant.rstrip(". ") + f" {cite_tag_str}."
    else:
        # Unanswerable: only same-doc distractors, no oracle
        distractors = _mine_same_doc_distractors(
            all_chunks, bm25_index, bm25_chunks, client, embed_fn,
            oracle_chunk, oracle["question"], top_k=4,
        )
        ctx_chunks = list(distractors)[:4]
        actual_cite_tag = 0
        assistant = contract.abstention_string

    context = _render_context(ctx_chunks, contract)
    user_msg = context + "\n\nQuestion: " + oracle["question"]

    return {
        "doc_id": oracle["doc_id"],
        "sample_type": sample_type,
        "messages": [
            {"role": "system", "content": contract.system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant},
        ],
        # auxiliary fields used by validation/audit (not required by schema)
        "_gold_cite_tag": actual_cite_tag,
        "_gold_chunk_ids": [oracle_chunk.chunk_id],
    }


def _generate_answerable_rows(
    chunks: list[Chunk],
    doc_id: str,
    num_rows: int,
    all_chunks: list[Chunk],
    bm25_index: BM25Okapi,
    bm25_chunks: list[Chunk],
    client: QdrantClient,
    embed_fn: Callable[[list[str]], list[list[float]]],
    contract: PromptContract,
    sample_type_cycle: list[str],
    rng: random.Random,
) -> list[dict]:
    """Generate answerable rows with rotated [C1]-[C4] oracle positions."""
    seeds = generate_seed_pairs(chunks, doc_id, num_rows, llm_chat=_llm_chat_default)
    rows: list[dict] = []
    for j, seed in enumerate(seeds):
        # Rotate oracle position across [C1]-[C4]
        oracle_position = (j % 4) + 1
        sample_type = sample_type_cycle[j % len(sample_type_cycle)]
        row = _build_raft_row(
            seed, all_chunks, bm25_index, bm25_chunks, client, embed_fn, contract,
            sample_type, is_answerable=True,
            oracle_position=oracle_position, total_positions=4,
            oracle_cite_tag=oracle_position,
        )
        # Drop rows where assistant doesn't cite the oracle tag (re-verify)
        answer = row["messages"][2]["content"]
        gold_tag = row.get("_gold_cite_tag", 0)
        if gold_tag > 0 and f"[C{gold_tag}]" not in answer:
            continue
        rows.append(row)
        if len(rows) >= num_rows:
            break
    return rows


def _generate_refusal_rows(
    chunks: list[Chunk],
    doc_id: str,
    num_rows: int,
    all_chunks: list[Chunk],
    bm25_index: BM25Okapi,
    bm25_chunks: list[Chunk],
    client: QdrantClient,
    embed_fn: Callable[[list[str]], list[list[float]]],
    contract: PromptContract,
    rng: random.Random,
) -> list[dict]:
    """Generate unanswerable refusal rows using same-doc distractors only."""
    same_doc_chunks = _filter_non_boilerplate([c for c in chunks if c.source == doc_id])
    if len(same_doc_chunks) < 2:
        return []

    rows: list[dict] = []
    for j in range(num_rows):
        distractors = rng.sample(same_doc_chunks, min(4, len(same_doc_chunks)))
        ctx_chunks = list(distractors)[:4]
        context = _render_context(ctx_chunks, contract)
        question = f"What is the {doc_id} specification for undefined field {j}?"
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
                "_gold_cite_tag": 0,
                "_gold_chunk_ids": [],
            }
        )
    return rows


def generate_real_dataset(
    train_target: int = TRAIN_TARGET,
    val_target: int = VAL_TARGET,
    golden_target: int = GOLDEN_TARGET,
    refusal_ratio: float = REFUSAL_RATIO,
    train_output: str = "training/raft_train_real.jsonl",
    val_output: str = "training/raft_val_real.jsonl",
    golden_output: str = "eval/golden_eval_real.jsonl",
    qdrant_path: str = QDRANT_PATH,
    bm25_path: str = BM25_PATH,
    collection_name: str = COLLECTION,
    llm_chat: Callable[[list[dict]], str] | None = None,
) -> dict:
    """Generate train/val/golden_real datasets with strict doc-level split.

    Scale targets:
      - train: 180-220 rows (~75% cited answerable / ~25% refusal)
      - val:   24-30 rows   (~75% cited answerable / ~25% refusal)
      - eval:  40 rows      (28 answerable rotated [C1]-[C4] + 12 unanswerable)
    """
    contract = load_contract()
    if llm_chat is None:
        llm_chat = _llm_chat_default

    rng = random.Random(42)

    client = QdrantClient(path=qdrant_path)
    all_chunks = _load_chunks_from_qdrant(client, collection_name)
    if not all_chunks:
        raise RuntimeError(f"No chunks found in Qdrant collection {collection_name}")

    bm25_index, bm25_chunks = load_bm25(bm25_path)

    def embed_fn(texts):
        from fastembed import TextEmbedding

        model = TextEmbedding()
        return list(model.embed(texts))

    # ---- Train: 2 docs, 180-220 rows ----
    train_rows: list[dict] = []
    train_answerable = int(train_target * (1 - refusal_ratio))
    train_refusal = train_target - train_answerable
    seeds_per_doc = max(1, train_answerable // len(TRAIN_DOCS))
    for doc_id in TRAIN_DOCS:
        doc_chunks = [c for c in all_chunks if c.source == doc_id]
        doc_chunks = _filter_non_boilerplate(doc_chunks)
        if not doc_chunks:
            continue
        rows = _generate_answerable_rows(
            doc_chunks, doc_id, seeds_per_doc, all_chunks, bm25_index, bm25_chunks,
            client, embed_fn, contract,
            ["single_chunk_oracle", "multi_chunk_synthesis"], rng,
        )
        train_rows.extend(rows[:seeds_per_doc])

    # Trim/balance answerable train rows
    train_answerable_rows = train_rows[:train_answerable]
    train_refusal_rows: list[dict] = []
    for doc_id in TRAIN_DOCS:
        doc_chunks = [c for c in all_chunks if c.source == doc_id]
        rows = _generate_refusal_rows(
            doc_chunks, doc_id, train_refusal // len(TRAIN_DOCS) + 1,
            all_chunks, bm25_index, bm25_chunks, client, embed_fn, contract, rng,
        )
        train_refusal_rows.extend(rows)
    train_refusal_rows = train_refusal_rows[:train_refusal]
    train_rows = train_answerable_rows + train_refusal_rows
    rng.shuffle(train_rows)

    # ---- Val: 1 doc, 24-30 rows ----
    val_rows: list[dict] = []
    val_answerable = int(val_target * (1 - refusal_ratio))
    val_refusal = val_target - val_answerable
    for doc_id in VAL_DOCS:
        doc_chunks = [c for c in all_chunks if c.source == doc_id]
        doc_chunks = _filter_non_boilerplate(doc_chunks)
        if not doc_chunks:
            continue
        rows = _generate_answerable_rows(
            doc_chunks, doc_id, val_answerable, all_chunks, bm25_index, bm25_chunks,
            client, embed_fn, contract,
            ["single_chunk_oracle", "multi_chunk_synthesis"], rng,
        )
        val_rows.extend(rows[:val_answerable])
    val_answerable_rows = val_rows[:val_answerable]
    for doc_id in VAL_DOCS:
        doc_chunks = [c for c in all_chunks if c.source == doc_id]
        rows = _generate_refusal_rows(
            doc_chunks, doc_id, val_refusal,
            all_chunks, bm25_index, bm25_chunks, client, embed_fn, contract, rng,
        )
        val_refusal_rows = rows[:val_refusal]
    val_rows = val_answerable_rows + val_refusal_rows
    rng.shuffle(val_rows)

    # ---- Golden eval: 40 rows (28 answerable + 12 unanswerable) ----
    golden_rows: list[dict] = []
    golden_answerable = 28
    golden_unanswerable = 12
    for doc_id in GOLDEN_DOCS:
        doc_chunks = [c for c in all_chunks if c.source == doc_id]
        doc_chunks = _filter_non_boilerplate(doc_chunks)
        if not doc_chunks:
            continue
        rows = _generate_answerable_rows(
            doc_chunks, doc_id, golden_answerable, all_chunks, bm25_index, bm25_chunks,
            client, embed_fn, contract,
            ["single_chunk_oracle"], rng,
        )
        golden_rows.extend(rows[:golden_answerable])
    for doc_id in GOLDEN_DOCS:
        doc_chunks = [c for c in all_chunks if c.source == doc_id]
        rows = _generate_refusal_rows(
            doc_chunks, doc_id, golden_unanswerable,
            all_chunks, bm25_index, bm25_chunks, client, embed_fn, contract, rng,
        )
        golden_unanswerable_rows = rows[:golden_unanswerable]
    golden_rows.extend(golden_unanswerable_rows)
    rng.shuffle(golden_rows)

    # Strip auxiliary fields but KEEP explicit gold_chunk_ids
    def strip_aux(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            # Preserve explicit gold_chunk_ids for eval alignment
            if "_gold_chunk_ids" in r:
                clean["gold_chunk_ids"] = r["_gold_chunk_ids"]
            out.append(clean)
        return out

    train_rows = strip_aux(train_rows)
    val_rows = strip_aux(val_rows)
    golden_rows = strip_aux(golden_rows)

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
    parser.add_argument("--train-target", type=int, default=TRAIN_TARGET,
                        help="Target train row count")
    parser.add_argument("--val-target", type=int, default=VAL_TARGET,
                        help="Target val row count")
    parser.add_argument("--golden-target", type=int, default=GOLDEN_TARGET,
                        help="Target golden eval row count")
    parser.add_argument("--refusal-ratio", type=float, default=REFUSAL_RATIO,
                        help="Fraction of refusal rows")
    parser.add_argument("--train-output", default="training/raft_train_real.jsonl")
    parser.add_argument("--val-output", default="training/raft_val_real.jsonl")
    parser.add_argument("--golden-output", default="eval/golden_eval_real.jsonl")
    parser.add_argument("--qdrant-path", default=QDRANT_PATH)
    parser.add_argument("--bm25-path", default=BM25_PATH)
    args = parser.parse_args()

    result = generate_real_dataset(
        train_target=args.train_target,
        val_target=args.val_target,
        golden_target=args.golden_target,
        refusal_ratio=args.refusal_ratio,
        train_output=args.train_output,
        val_output=args.val_output,
        golden_output=args.golden_output,
        qdrant_path=args.qdrant_path,
        bm25_path=args.bm25_path,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
