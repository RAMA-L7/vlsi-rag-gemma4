"""Offline-safe tests for the eval harness."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_eval import run_eval, _extract_citations  # noqa: E402

ABSTENTION = "Insufficient context in the retrieved VLSI documents to answer this reliably."


def _make_llm(answer_by_id: dict[str, str]):
    def chat(messages, **kwargs):
        # messages[1]["content"] contains the question; extract id from context marker fallback
        return answer_by_id.get("default", "")

    return chat


def test_citation_extraction_bounded():
    assert _extract_citations("The answer is [C1] and [C2].", 2) == [1, 2]
    assert _extract_citations("The answer is [C9] and [C1].", 2) == [1]
    assert _extract_citations("No citations here.", 3) == []


def test_refusal_and_false_refusal_scored():
    rows = [
        {
            "id": "U1",
            "query": "unanswerable q?",
            "chunks": [{"chunk_id": "c1", "text": "distractor text", "source": "x.md", "page": 1}],
            "answerable": False,
            "gold_chunk_ids": [],
            "reference_answer": ABSTENTION,
        },
        {
            "id": "A1",
            "query": "answerable q?",
            "chunks": [{"chunk_id": "c1", "text": "setup slack equals required minus arrival", "source": "ssta.md", "page": 1}],
            "answerable": True,
            "gold_chunk_ids": ["c1"],
            "reference_answer": "Setup slack ... [C1]",
        },
    ]
    import json, tempfile, os
    inp = tempfile.mktemp(suffix=".jsonl")
    outp = tempfile.mktemp(suffix=".json")
    try:
        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        answers = {"U1": ABSTENTION, "A1": "The answer is [C1]."}

        def llm_chat(messages, **kwargs):
            # match by question text present in user message
            user_msg = messages[1]["content"]
            if "unanswerable q" in user_msg:
                return answers["U1"]
            return answers["A1"]

        summary = run_eval(input_path=inp, output_path=outp, llm_chat=llm_chat)["summary"]
        assert summary["refusal_accuracy"] == 1.0
        assert summary["false_refusal_rate"] == 0.0
        assert summary["citation_precision"] == 1.0
        assert summary["rows"] == 2
    finally:
        for p in (inp, outp):
            if os.path.exists(p):
                os.remove(p)


def test_output_has_summary_keys():
    rows = [
        {
            "id": "U1",
            "query": "unanswerable q?",
            "chunks": [],
            "answerable": False,
            "gold_chunk_ids": [],
            "reference_answer": ABSTENTION,
        }
    ]
    import json, tempfile, os
    inp = tempfile.mktemp(suffix=".jsonl")
    outp = tempfile.mktemp(suffix=".json")
    try:
        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        def llm_chat(messages, **kwargs):
            return ABSTENTION

        out = run_eval(input_path=inp, output_path=outp, llm_chat=llm_chat)
        for key in ("summary", "results"):
            assert key in out
        for key in ("refusal_accuracy", "false_refusal_rate", "citation_precision", "median_latency_s"):
            assert key in out["summary"]
    finally:
        for p in (inp, outp):
            if os.path.exists(p):
                os.remove(p)
