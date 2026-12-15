"""RAFT v4 hard same-doc distractor generator.

Generates ~30-60 hard multi-chunk ([C1]-[C4]) training rows where distractors
share overlapping VLSI terminology with the oracle chunk, and the answer cites
only the specific [Ck] slot that states the decisive detail.

Design targets the 2 true v2 failure modes:
1. Near-duplicate chunk spans: two chunks from the same doc look nearly identical
   (e.g., duty_cycle/invert intro vs. create_clock example), but only one contains
   the specific command syntax/example. Model must cite the exact chunk.
2. Same-command-different-section: chunks share command names (set_load,
   set_false_path, set_clock_uncertainty) but in different sections/examples.
   Model must cite the chunk with the actual working example, not the header.

Merges with existing v2 training set into training/raft_train_v4_real.jsonl,
leaving raft_val_real.jsonl and eval/golden_eval_real.jsonl untouched.

Offline-safe: deterministic question generation (no LLM required).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from src.config import Chunk, PromptContract, load_contract  # noqa: E402
from src.ingest import load_bm25  # noqa: E402

COLLECTION = "vlsi_docs"
QDRANT_PATH = "storage/qdrant_db"
BM25_PATH = "storage/bm25.pkl"

# Doc-level split: train docs only (zero overlap with val/golden)
TRAIN_DOCS = [
    "unconstrained-timing-path-debugging-guide_compress.pdf",
    "Compiled_DRC_DOC.pdf",
]

ABSTENTION = (
    "Insufficient context in the retrieved VLSI documents to answer this reliably."
)

# Citation tag pattern
_CITE_TAG_RE = re.compile(r"\[C(\d+)\]")

# Boilerplate / front-matter / TOC / legal patterns to skip
BOILERPLATE_RE = re.compile(
    r"(copyright|trademarks?|all rights reserved|legal department|product version|"
    r"table of contents|revision history|acknowledgments|www\.|http|©|"
    r"\.{4,}|^\s*#+\s*$)",
    re.IGNORECASE,
)

# Target scales
V4_ANSWERABLE_TARGET = 50   # hard answerable rows (no refusal rows added)
MIN_CHUNK_CHARS = 120


def _stable_id(doc_id: str, text: str, salt: str = "") -> str:
    h = hashlib.sha256((doc_id + "|" + text + "|" + salt).encode()).hexdigest()[:12]
    return f"{doc_id.replace('.', '_')}::{h}"


def _is_boilerplate(text: str) -> bool:
    if len(text) < MIN_CHUNK_CHARS:
        return True
    return bool(BOILERPLATE_RE.search(text))


def _load_chunks_from_qdrant(client: QdrantClient, collection_name: str) -> list[Chunk]:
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


def _word_overlap(a: str, b: str) -> float:
    stop = {
        "the", "and", "is", "are", "a", "an", "of", "to", "in", "for", "with",
        "on", "at", "by", "from", "or", "as", "be", "it", "this", "that", "was",
        "were", "has", "have", "had", "not", "but", "if", "then", "so", "no",
    }
    wa = {w for w in re.findall(r"\w+", a.lower()) if w not in stop and len(w) > 2}
    wb = {w for w in re.findall(r"\w+", b.lower()) if w not in stop and len(w) > 2}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _mine_hard_same_doc_distractors(
    all_chunks: list[Chunk],
    bm25_index: BM25Okapi,
    bm25_chunks: list[Chunk],
    client: QdrantClient,
    embed_fn: Callable[[list[str]], list[list[float]]],
    oracle_chunk: Chunk,
    question: str,
    top_k: int = 3,
) -> list[Chunk]:
    same_doc = [
        c for c in all_chunks
        if c.source == oracle_chunk.source and c.chunk_id != oracle_chunk.chunk_id
    ]
    if not same_doc:
        return []

    scored = [
        (_word_overlap(c.text, oracle_chunk.text), c) for c in same_doc
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    hard = [c for _, c in scored[:top_k]]
    if len(hard) >= top_k:
        return hard

    try:
        from src.retriever import hybrid_search  # noqa: E402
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
        for h in hits:
            if (
                h.chunk.source == oracle_chunk.source
                and h.chunk.chunk_id != oracle_chunk.chunk_id
                and h.chunk.chunk_id not in {c.chunk_id for c in hard}
            ):
                hard.append(h.chunk)
            if len(hard) >= top_k:
                break
    except Exception:
        pass

    return hard[:top_k]


def _extract_key_terms(text: str) -> list[str]:
    terms = []
    for m in re.finditer(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b", text):
        t = m.group(0)
        if len(t) > 3 and t not in {"The", "This", "That", "According", "Figure", "Table", "Section", "Chapter", "Page", "Note", "Example"}:
            terms.append(t)
    for m in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:um|nm|ps|ns|MHz|GHz|V|A|ohm|%|°C|bits?|bytes?|kbits?|Mbits?)\b", text, re.IGNORECASE):
        terms.append(m.group(0))
    seen = set()
    result = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result[:5]


def _generate_question(oracle_text: str, doc_name: str, oracle_position: int) -> str:
    terms = _extract_key_terms(oracle_text)
    short_name = doc_name.replace("_compress.pdf", "").replace(".pdf", "").replace("_", " ")

    if terms:
        term = terms[0]
        templates = [
            f"According to {short_name}, what is the {term.lower()}?",
            f"What is the {term.lower()} specified in {short_name}?",
            f"In {short_name}, what is the value of {term.lower()}?",
            f"What does {short_name} say about {term.lower()}?",
        ]
        return templates[hash(term) % len(templates)]

    return f"What does {short_name} specify regarding the content in citation [{oracle_position}]?"


def _generate_answer(oracle_text: str, cite_tag: int) -> str:
    first_sentence = re.split(r"(?<=[.!?])\s+", oracle_text.strip())[0]
    if len(first_sentence) > 200:
        first_sentence = first_sentence[:200].rsplit(" ", 1)[0] + "..."
    answer = first_sentence.strip()
    if not answer.endswith("."):
        answer += "."
    tag = f"[C{cite_tag}]"
    if tag not in answer:
        answer = answer.rstrip(". ") + f" {tag}."
    return answer


def _render_context(ctx_chunks: list[Chunk], contract: PromptContract) -> str:
    rendered_parts = []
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


def _build_answerable_row(
    oracle: Chunk,
    all_chunks: list[Chunk],
    bm25_index: BM25Okapi,
    bm25_chunks: list[Chunk],
    client: QdrantClient,
    embed_fn: Callable[[list[str]], list[list[float]]],
    contract: PromptContract,
    oracle_position: int,
    rng: random.Random,
) -> dict:
    oracle_chunk = oracle

    distractors = _mine_hard_same_doc_distractors(
        all_chunks, bm25_index, bm25_chunks, client, embed_fn,
        oracle_chunk, _generate_question(oracle_chunk.text, oracle_chunk.source, oracle_position),
        top_k=3,
    )

    same_doc_pool = [
        c for c in all_chunks
        if c.source == oracle_chunk.source and c.chunk_id != oracle_chunk.chunk_id
        and c.chunk_id not in {d.chunk_id for d in distractors}
    ]
    rng.shuffle(same_doc_pool)
    while len(distractors) < 3 and same_doc_pool:
        distractors.append(same_doc_pool.pop())

    pre_n = oracle_position - 1
    post_n = 4 - oracle_position
    pre_distractors = distractors[:pre_n]
    post_distractors = distractors[pre_n:pre_n + post_n]
    ctx_chunks = list(pre_distractors) + [oracle_chunk] + list(post_distractors)
    ctx_chunks = ctx_chunks[:4]

    oracle_idx = next(i for i, c in enumerate(ctx_chunks) if c.chunk_id == oracle_chunk.chunk_id)
    actual_cite_tag = oracle_idx + 1

    context = _render_context(ctx_chunks, contract)
    question = _generate_question(oracle_chunk.text, oracle_chunk.source, oracle_position)
    user_msg = context + "\n\nQuestion: " + question
    answer = _generate_answer(oracle_chunk.text, actual_cite_tag)

    return {
        "doc_id": oracle_chunk.source,
        "sample_type": "single_chunk_oracle",
        "messages": [
            {"role": "system", "content": contract.system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": answer},
        ],
        "_gold_cite_tag": actual_cite_tag,
        "_gold_chunk_ids": [f"C{actual_cite_tag}"],
    }


def generate_v4_slice(
    num_answerable: int = V4_ANSWERABLE_TARGET,
    train_output: str = "training/raft_train_v4_real.jsonl",
    v2_train_path: str = "training/raft_train_real.jsonl",
    qdrant_path: str = QDRANT_PATH,
    bm25_path: str = BM25_PATH,
    collection_name: str = COLLECTION,
    seed: int = 42,
) -> dict:
    contract = load_contract()
    rng = random.Random(seed)

    client = QdrantClient(path=qdrant_path)
    all_chunks = _load_chunks_from_qdrant(client, collection_name)
    if not all_chunks:
        raise RuntimeError(f"No chunks found in Qdrant collection {collection_name}")

    bm25_index, bm25_chunks = load_bm25(bm25_path)

    def embed_fn(texts):
        from fastembed import TextEmbedding
        model = TextEmbedding()
        return list(model.embed(texts))

    train_chunks = [
        c for c in all_chunks if c.source in TRAIN_DOCS
    ]
    train_chunks = _filter_non_boilerplate(train_chunks)
    if not train_chunks:
        raise RuntimeError(f"No non-boilerplate chunks found for train docs: {TRAIN_DOCS}")

    answerable_rows: list[dict] = []
    docs_cycle = list(TRAIN_DOCS)
    doc_idx = 0
    attempts = 0
    max_attempts = num_answerable * 4

    while len(answerable_rows) < num_answerable and attempts < max_attempts:
        attempts += 1
        doc_id = docs_cycle[doc_idx % len(docs_cycle)]
        doc_idx += 1
        doc_chunks = [c for c in train_chunks if c.source == doc_id]
        if not doc_chunks:
            continue
        oracle = rng.choice(doc_chunks)
        oracle_position = (len(answerable_rows) % 4) + 1
        row = _build_answerable_row(
            oracle, all_chunks, bm25_index, bm25_chunks, client, embed_fn,
            contract, oracle_position, rng,
        )
        answer = row["messages"][2]["content"]
        tag = f"[C{row['_gold_cite_tag']}]"
        if tag not in answer:
            continue
        answerable_rows.append(row)

    v3_rows = answerable_rows
    rng.shuffle(v3_rows)

    v2_rows: list[dict] = []
    with open(v2_train_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                v2_rows.append(json.loads(line))

    merged_rows = v2_rows + v3_rows
    rng.shuffle(merged_rows)

    def strip_aux(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            if "_gold_chunk_ids" in r:
                clean["gold_chunk_ids"] = r["_gold_chunk_ids"]
            out.append(clean)
        return out

    merged_rows = strip_aux(merged_rows)

    p = Path(train_output)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in merged_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "v4_answerable_rows": len(answerable_rows),
        "v2_train_rows": len(v2_rows),
        "merged_total_rows": len(merged_rows),
        "train_output": str(p),
        "docs": sorted(set(r["doc_id"] for r in merged_rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RAFT v4 hard same-doc distractor training slice")
    parser.add_argument("--answerable-target", type=int, default=V4_ANSWERABLE_TARGET,
                        help="Target hard answerable rows")
    parser.add_argument("--train-output", default="training/raft_train_v4_real.jsonl",
                        help="Output merged v4 training JSONL")
    parser.add_argument("--v2-train-path", default="training/raft_train_real.jsonl",
                        help="Existing v2 training JSONL to merge with")
    parser.add_argument("--qdrant-path", default=QDRANT_PATH)
    parser.add_argument("--bm25-path", default=BM25_PATH)
    args = parser.parse_args()

    result = generate_v4_slice(
        num_answerable=args.answerable_target,
        train_output=args.train_output,
        v2_train_path=args.v2_train_path,
        qdrant_path=args.qdrant_path,
        bm25_path=args.bm25_path,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()