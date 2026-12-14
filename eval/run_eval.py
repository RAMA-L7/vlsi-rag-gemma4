"""Offline-safe eval harness: replays saved (query, chunks) rows through the LLM
and scores citation validity, refusal accuracy, false-refusal rate, latency."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

# Ensure package imports when run as `python eval/run_eval.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_contract, load_settings  # noqa: E402
from src.llm_client import LLMClient, AppSettings  # noqa: E402


def _extract_all_citations(answer: str) -> set[int]:
    r"""Parse ALL emitted [C\d+] tags (incl. hallucinated out-of-range like [C9])."""
    import re

    return {int(m.group(1)) for m in re.finditer(r"\[C(\d+)\]", answer)}


def _extract_citations(answer: str, n: int) -> list[int]:
    """Return citation indices bounded to the prompt's chunk count (1..n)."""
    all_cites = _extract_all_citations(answer)
    return sorted(k for k in all_cites if 1 <= k <= n)


def _gold_chunk_ids_from_positions(positions: set[int]) -> list[str]:
    """Convert a set of 1-based positions to ["C1", "C4", ...] format."""
    return [f"C{p}" for p in sorted(positions)]


def _positions_from_gold_chunk_ids(gold_chunk_ids: list, n_chunks: int) -> set[int]:
    """Convert gold_chunk_ids (["C1", ...] or chunk IDs) to a set of 1-based positions."""
    positions: set[int] = set()
    for gid in gold_chunk_ids or []:
        if isinstance(gid, str) and gid.startswith("C"):
            try:
                p = int(gid[1:])
                if p >= 1:
                    positions.add(p)
            except ValueError:
                pass
        else:
            gid_str = str(gid)
            # Will be resolved against chunks by caller if needed
            positions.add(-1)  # sentinel: unresolved chunk ID
    return positions


def _normalize_row(row: dict) -> dict:
    r"""Normalize a row to have top-level query/chunks/answerable/gold_chunk_ids fields.

    Supports both the original golden_eval format (query + chunks) and the
    generate_seed_qa.py format (messages with embedded context + question).

    Always prefers explicit top-level `gold_chunk_ids` when present. When a
    messages-format row lacks top-level `gold_chunk_ids`, derives them from the
    reference assistant message's [C\d+] citations — NEVER by matching doc_id
    or chunk headers in the user message.
    """
    if row.get("query") and row.get("chunks") is not None:
        if "gold_chunk_ids" not in row:
            row["gold_chunk_ids"] = []
        return row

    if "messages" in row and len(row["messages"]) >= 2:
        user_content = row["messages"][1].get("content", "")
        assistant_content = (
            row["messages"][2].get("content", "") if len(row["messages"]) >= 3 else ""
        )
        query = ""
        chunks = []
        if "\n\nQuestion: " in user_content:
            query = user_content.split("\n\nQuestion: ", 1)[1]
        import re as _re

        # Parse ALL chunk headers from user message (confirming [C1]-[C4] for 4-chunk prompts)
        for m in _re.finditer(
            r"\[C(\d+) \| source: ([^,]+), p\.(\d+)\] (.+?)(?=\n\[C\d+ \||\Z)",
            user_content,
            _re.DOTALL,
        ):
            chunks.append(
                {
                    "source": m.group(2).strip(),
                    "page": int(m.group(3)),
                    "text": m.group(4).strip(),
                }
            )
        answerable = row.get("sample_type", "") != "unanswerable"
        stable_id = hashlib.md5(user_content.encode()).hexdigest()[:12]

        # Derive gold_chunk_ids from assistant message's [C\d+] citations only.
        # Empty list for refusal rows. NEVER derive from user-message chunk headers.
        gold_chunk_ids: list[str] = []
        if answerable:
            cited = _extract_all_citations(assistant_content)
            gold_chunk_ids = [f"C{p}" for p in sorted(cited)]

        return {
            **row,
            "query": query,
            "chunks": chunks,
            "answerable": answerable,
            "id": f"{row.get('doc_id','doc')}::{stable_id}",
            "gold_chunk_ids": gold_chunk_ids,
        }

    return row


def _compute_metrics(rows: list[dict], answers: dict[str, str]) -> dict:
    r"""Non-tautological citation metrics computed from saved predictions.

    Parses ALL emitted [C\d+] tags (before range filtering) so hallucinated
    [C9] tags and distractor citations are caught rather than silently dropped.
    """
    contract = load_contract()

    refusal_hits = 0
    false_refusals = 0
    non_refused_answerable = 0
    uncited_answerable = 0

    total_emitted = 0
    total_valid_emitted = 0
    total_gold_emitted = 0
    total_gold_positions = 0

    for row in rows:
        rid = row["id"]
        answer = answers.get(rid, "")
        chunks = row.get("chunks", [])
        n = len(chunks)
        answerable = row.get("answerable", False)
        gold_chunk_ids = row.get("gold_chunk_ids", [])

        # Convert gold_chunk_ids to 1-based positions.
        # Supports two formats:
        #   1. ["C1", "C4", ...] → position = int after "C"
        #   2. Raw chunk IDs → match against chunks' chunk_id fields
        gold_positions: set[int] = set()
        chunk_id_to_pos = {c.get("chunk_id", ""): i for i, c in enumerate(chunks, start=1)}
        for gid in gold_chunk_ids or []:
            if isinstance(gid, str) and gid.startswith("C"):
                try:
                    p = int(gid[1:])
                    if 1 <= p <= n:
                        gold_positions.add(p)
                except ValueError:
                    pass
            else:
                # Raw chunk ID: look up its position in the rendered chunks
                gid_str = str(gid)
                if gid_str in chunk_id_to_pos:
                    gold_positions.add(chunk_id_to_pos[gid_str])

        emitted = _extract_all_citations(answer)
        refused = answer.strip() == contract.abstention_string

        if not answerable:
            if refused:
                refusal_hits += 1
        else:
            if refused:
                false_refusals += 1
            else:
                non_refused_answerable += 1
                if not emitted:
                    uncited_answerable += 1

        prompt_chunk_ids = set(range(1, n + 1))
        valid_emitted = emitted & prompt_chunk_ids
        gold_emitted = emitted & gold_positions

        total_emitted += len(emitted)
        total_valid_emitted += len(valid_emitted)
        total_gold_emitted += len(gold_emitted)
        total_gold_positions += len(gold_positions)

    unanswerable_total = sum(1 for r in rows if not r.get("answerable", False))
    answerable_total = sum(1 for r in rows if r.get("answerable", False))

    return {
        "rows": len(rows),
        "answerable": answerable_total,
        "unanswerable": unanswerable_total,
        "refusal_accuracy": round(refusal_hits / unanswerable_total, 4) if unanswerable_total else None,
        "false_refusal_rate": round(false_refusals / answerable_total, 4) if answerable_total else None,
        "valid_citation_precision": round(total_valid_emitted / total_emitted, 4) if total_emitted else 0.0,
        "gold_citation_precision": round(total_gold_emitted / total_emitted, 4) if total_emitted else 0.0,
        "gold_citation_recall": round(total_gold_emitted / total_gold_positions, 4) if total_gold_positions else 0.0,
        "uncited_answer_rate": round(uncited_answerable / non_refused_answerable, 4) if non_refused_answerable else 0.0,
    }


def run_eval(
    input_path: str = "eval/golden_eval.jsonl",
    output_path: str = "eval/baseline_results.json",
    compare_path: str | None = None,
    llm_chat: Callable[[list[dict]], str] | None = None,
) -> dict:
    contract = load_contract()
    settings = load_settings()
    if llm_chat is None:
        client = LLMClient(settings, contract)
        llm_chat = client.chat  # type: ignore[assignment]

    rows: list[dict] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    rows = [_normalize_row(r) for r in rows]

    answers: dict[str, str] = {}
    results: list[dict] = []
    latencies: list[float] = []

    for row in rows:
        chunks = row.get("chunks", [])
        n = len(chunks)
        answerable = row.get("answerable", False)
        query = row.get("query", "")

        # Support rows generated by training/generate_seed_qa.py which store
        # the full prompt in messages[1]["content"] instead of top-level
        # query/chunks fields.
        if not query and "messages" in row and len(row["messages"]) >= 2:
            user_content = row["messages"][1].get("content", "")
            # Extract question after "\n\nQuestion: "
            if "\n\nQuestion: " in user_content:
                query = user_content.split("\n\nQuestion: ", 1)[1]
            # Reconstruct chunks from rendered [C{i} | source: ..., p.N] wrappers
            if not chunks:
                import re as _re

                for m in _re.finditer(
                    r"\[C(\d+) \| source: ([^,]+), p\.(\d+)\] (.+?)(?=\n\[C\d+ \||\Z)",
                    user_content,
                    _re.DOTALL,
                ):
                    chunks.append(
                        {
                            "source": m.group(2).strip(),
                            "page": int(m.group(3)),
                            "text": m.group(4).strip(),
                        }
                    )
            n = len(chunks)
            answerable = row.get("sample_type", "") != "unanswerable"

        formatted = []
        for i, c in enumerate(chunks, start=1):
            formatted.append(
                contract.chunk_wrapper.format(
                    i=i,
                    doc_name=c["source"],
                    page=c["page"],
                    chunk_text=c["text"],
                )
            )
        context = "\n".join(formatted)
        user_message = context + "\n\nQuestion: " + query
        messages = [
            {"role": "system", "content": contract.system_prompt},
            {"role": "user", "content": user_message},
        ]

        start = time.perf_counter()
        answer = llm_chat(messages)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)
        answers[row["id"]] = answer

        cited = _extract_citations(answer, n)
        refused = answer.strip() == contract.abstention_string

        results.append(
            {
                "id": row["id"],
                "answer": answer,
                "refused": refused,
                "citations": [f"[C{k}]" for k in cited],
                "latency_s": round(elapsed, 4),
                "answerable": row["answerable"],
            }
        )

    summary = _compute_metrics(rows, answers)
    summary["median_latency_s"] = round(statistics.median(latencies), 4) if latencies else None

    out = {"summary": summary, "results": results}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    md = _markdown(out, compare_path)
    print(md)
    return out


def rescore(input_path: str, results_path: str, output_path: str | None = None,
            write_back: bool = False) -> dict:
    """Recompute metrics offline from saved predictions without querying the LLM.

    Reads chunks/gold_chunk_ids from --input and answers from --rescore results
    file, matched by row id. If write_back is True, also updates the recomputed
    summary back into results_path in place.
    """
    rows: list[dict] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    rows = [_normalize_row(r) for r in rows]

    with open(results_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    saved_results = saved.get("results", [])
    answers = {r["id"]: r["answer"] for r in saved_results}

    summary = _compute_metrics(rows, answers)
    summary["median_latency_s"] = (
        round(statistics.median([r.get("latency_s", 0) for r in saved_results]), 4)
        if saved_results
        else None
    )

    out = {"summary": summary, "results": saved_results}
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    if write_back:
        saved["summary"] = summary
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(saved, f, indent=2)

    md = _markdown(out, None)
    print(md)
    return out


def _markdown(out: dict, compare_path: str | None) -> str:
    s = out["summary"]
    lines = [
        "# Eval Scorecard",
        f"- Rows: {s['rows']} (answerable={s['answerable']}, unanswerable={s['unanswerable']})",
        f"- Refusal Accuracy: {s['refusal_accuracy']}",
        f"- False Refusal Rate: {s['false_refusal_rate']}",
        f"- Valid Citation Precision: {s['valid_citation_precision']}",
        f"- Gold Citation Precision: {s['gold_citation_precision']}",
        f"- Gold Citation Recall: {s['gold_citation_recall']}",
        f"- Uncited Answer Rate: {s['uncited_answer_rate']}",
        f"- Median Latency (s): {s['median_latency_s']}",
    ]
    if compare_path:
        try:
            with open(compare_path, "r", encoding="utf-8") as f:
                base = json.load(f)
            bs = base.get("summary", {})
            lines.append("")
            lines.append("## Comparison vs Baseline")
            for key in (
                "refusal_accuracy",
                "false_refusal_rate",
                "valid_citation_precision",
                "gold_citation_precision",
                "gold_citation_recall",
                "uncited_answer_rate",
                "median_latency_s",
            ):
                a = s.get(key)
                b = bs.get(key)
                lines.append(f"- {key}: {b} -> {a}")
        except FileNotFoundError:
            lines.append(f"\nBaseline file not found: {compare_path}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="VLSI RAG eval harness")
    parser.add_argument("--input", default="eval/golden_eval.jsonl")
    parser.add_argument("--output", default="eval/baseline_results.json")
    parser.add_argument("--compare", default=None)
    parser.add_argument(
        "--rescore",
        default=None,
        help="Recompute metrics offline from a saved results JSON (no LLM calls)",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        default=False,
        help="With --rescore, write recomputed summary back into results_path in place",
    )
    args = parser.parse_args()
    if args.rescore:
        rescore(input_path=args.input, results_path=args.rescore, output_path=args.output,
                write_back=args.write)
    else:
        run_eval(input_path=args.input, output_path=args.output, compare_path=args.compare)


if __name__ == "__main__":
    main()
