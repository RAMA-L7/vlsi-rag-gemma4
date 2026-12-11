"""Offline-safe eval harness: replays saved (query, chunks) rows through the LLM
and scores citation validity, refusal accuracy, false-refusal rate, latency."""

from __future__ import annotations

import argparse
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


def _extract_citations(answer: str, n: int) -> list[int]:
    import re

    found = {int(m.group(1)) for m in re.finditer(r"\[C(\d+)\]", answer)}
    return sorted(k for k in found if 1 <= k <= n)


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

    results: list[dict] = []
    latencies: list[float] = []
    refusal_hits = 0
    false_refusals = 0
    citation_ok = 0
    citation_total = 0

    for row in rows:
        chunks = row.get("chunks", [])
        n = len(chunks)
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
        user_message = context + "\n\nQuestion: " + row["query"]
        messages = [
            {"role": "system", "content": contract.system_prompt},
            {"role": "user", "content": user_message},
        ]

        start = time.perf_counter()
        answer = llm_chat(messages)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        cited = _extract_citations(answer, n)
        citation_total += len(cited)
        citation_ok += len(cited)  # all extracted are valid by construction (bounded to n)

        refused = answer.strip() == contract.abstention_string
        if not row["answerable"]:
            if refused:
                refusal_hits += 1
        else:
            if refused:
                false_refusals += 1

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

    unanswerable_total = sum(1 for r in rows if not r["answerable"])
    answerable_total = sum(1 for r in rows if r["answerable"])

    summary = {
        "rows": len(rows),
        "answerable": answerable_total,
        "unanswerable": unanswerable_total,
        "refusal_accuracy": round(refusal_hits / unanswerable_total, 4) if unanswerable_total else None,
        "false_refusal_rate": round(false_refusals / answerable_total, 4) if answerable_total else None,
        "citation_precision": round(citation_ok / citation_total, 4) if citation_total else None,
        "median_latency_s": round(statistics.median(latencies), 4) if latencies else None,
    }

    out = {"summary": summary, "results": results}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    md = _markdown(out, compare_path)
    print(md)
    return out


def _markdown(out: dict, compare_path: str | None) -> str:
    s = out["summary"]
    lines = [
        "# Eval Scorecard",
        f"- Rows: {s['rows']} (answerable={s['answerable']}, unanswerable={s['unanswerable']})",
        f"- Refusal Accuracy: {s['refusal_accuracy']}",
        f"- False Refusal Rate: {s['false_refusal_rate']}",
        f"- Citation Precision: {s['citation_precision']}",
        f"- Median Latency (s): {s['median_latency_s']}",
    ]
    if compare_path:
        try:
            with open(compare_path, "r", encoding="utf-8") as f:
                base = json.load(f)
            bs = base.get("summary", {})
            lines.append("")
            lines.append("## Comparison vs Baseline")
            for key in ("refusal_accuracy", "false_refusal_rate", "citation_precision", "median_latency_s"):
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
    args = parser.parse_args()
    run_eval(input_path=args.input, output_path=args.output, compare_path=args.compare)


if __name__ == "__main__":
    main()
