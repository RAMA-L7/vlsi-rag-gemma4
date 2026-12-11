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


def _normalize_row(row: dict) -> dict:
    """Normalize a row to have top-level query/chunks/answerable fields.

    Supports both the original golden_eval format (query + chunks) and the
    generate_seed_qa.py format (messages with embedded context + question).
    """
    if row.get("query") and row.get("chunks") is not None:
        return row

    if "messages" in row and len(row["messages"]) >= 2:
        user_content = row["messages"][1].get("content", "")
        query = ""
        chunks = []
        if "\n\nQuestion: " in user_content:
            query = user_content.split("\n\nQuestion: ", 1)[1]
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
        answerable = row.get("sample_type", "") != "unanswerable"
        stable_id = hashlib.md5(user_content.encode()).hexdigest()[:12]
        # Oracle chunk is always rendered first ([C1]); gold positions derived from it.
        gold_positions = {1} if (answerable and chunks) else set()
        return {**row, "query": query, "chunks": chunks, "answerable": answerable,
                "id": f"{row.get('doc_id','doc')}::{stable_id}", "_gold_positions": gold_positions}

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
        gold_chunk_ids = set(row.get("gold_chunk_ids", []))

        # gold positions: 1-based prompt indices of chunks whose chunk_id is gold
        if "_gold_positions" in row:
            gold_positions = set(row["_gold_positions"])
        else:
            gold_positions = {
                i for i, c in enumerate(chunks, start=1) if c.get("chunk_id") in gold_chunk_ids
            }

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


def rescore(input_path: str, results_path: str, output_path: str | None = None) -> dict:
    """Recompute metrics offline from saved predictions without querying the LLM.

    Reads chunks/gold_chunk_ids from --input and answers from --rescore results
    file, matched by row id.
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
    args = parser.parse_args()
    if args.rescore:
        rescore(input_path=args.input, results_path=args.rescore, output_path=args.output)
    else:
        run_eval(input_path=args.input, output_path=args.output, compare_path=args.compare)


if __name__ == "__main__":
    main()
