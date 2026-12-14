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
        assert summary["valid_citation_precision"] == 1.0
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
        for key in ("refusal_accuracy", "false_refusal_rate", "valid_citation_precision", "median_latency_s"):
            assert key in out["summary"]
    finally:
        for p in (inp, outp):
            if os.path.exists(p):
                os.remove(p)


def _row(qid, answerable, chunks, gold_ids, query="q?"):
    return {
        "id": qid,
        "query": query,
        "chunks": chunks,
        "answerable": answerable,
        "gold_chunk_ids": gold_ids,
        "reference_answer": "ans",
    }


def test_hallucinated_c9_lowers_valid_citation_precision():
    # Row emits [C1] (valid) and [C9] (hallucinated, out of range) -> precision 0.5
    rows = [_row("A1", True,
                 [{"chunk_id": "c1", "text": "t1", "source": "s.md", "page": 1}],
                 ["c1"])]
    import json, tempfile, os
    inp = tempfile.mktemp(suffix=".jsonl")
    outp = tempfile.mktemp(suffix=".json")
    try:
        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        def llm_chat(messages, **kwargs):
            return "The answer is [C1] and [C9]."
        summary = run_eval(input_path=inp, output_path=outp, llm_chat=llm_chat)["summary"]
        assert summary["valid_citation_precision"] == 0.5
    finally:
        for p in (inp, outp):
            if os.path.exists(p):
                os.remove(p)


def test_citing_distractor_lowers_gold_citation_precision():
    # 2 chunks: c1=gold at C1, c2=distractor at C2. Answer cites [C2] only -> gold prec 0.0
    rows = [_row("A1", True,
                 [{"chunk_id": "c1", "text": "gold text", "source": "s.md", "page": 1},
                  {"chunk_id": "c2", "text": "distractor text", "source": "s.md", "page": 2}],
                 ["c1"])]
    import json, tempfile, os
    inp = tempfile.mktemp(suffix=".jsonl")
    outp = tempfile.mktemp(suffix=".json")
    try:
        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        def llm_chat(messages, **kwargs):
            return "The answer is [C2]."
        summary = run_eval(input_path=inp, output_path=outp, llm_chat=llm_chat)["summary"]
        assert summary["gold_citation_precision"] == 0.0
        assert summary["valid_citation_precision"] == 1.0
    finally:
        for p in (inp, outp):
            if os.path.exists(p):
                os.remove(p)


def test_uncited_answers_increase_uncited_answer_rate():
    # 2 answerable rows: one cites [C1], one cites nothing -> uncited rate 0.5
    rows = [
        _row("A1", True, [{"chunk_id": "c1", "text": "gold text", "source": "s.md", "page": 1}], ["c1"], query="answerable q1?"),
        _row("A2", True, [{"chunk_id": "c1", "text": "gold text", "source": "s.md", "page": 1}], ["c1"], query="answerable q2?"),
    ]
    import json, tempfile, os
    inp = tempfile.mktemp(suffix=".jsonl")
    outp = tempfile.mktemp(suffix=".json")
    try:
        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        answers = {"A1": "The answer is [C1].", "A2": "No citations."}

        def llm_chat(messages, **kwargs):
            user_msg = messages[1]["content"]
            return answers["A1"] if "q1?" in user_msg else answers["A2"]

        summary = run_eval(input_path=inp, output_path=outp, llm_chat=llm_chat)["summary"]
        assert summary["uncited_answer_rate"] == 0.5
    finally:
        for p in (inp, outp):
            if os.path.exists(p):
                os.remove(p)


def test_rescore_works_offline():
    import json, tempfile, os
    rows = [_row("A1", True,
                 [{"chunk_id": "c1", "text": "gold text", "source": "s.md", "page": 1}],
                 ["c1"])]
    inp = tempfile.mktemp(suffix=".jsonl")
    saved = tempfile.mktemp(suffix=".json")
    outp = tempfile.mktemp(suffix=".json")
    try:
        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(saved, "w", encoding="utf-8") as f:
            json.dump({"results": [{"id": "A1", "answer": "The answer is [C1] and [C9].",
                                    "latency_s": 0.5, "refused": False, "answerable": True}]}, f)

        from eval.run_eval import rescore  # noqa: E402
        summary = rescore(input_path=inp, results_path=saved, output_path=outp)["summary"]
        # [C1] valid+gold, [C9] hallucinated -> valid prec 0.5, gold prec 0.5, recall 1.0
        assert summary["valid_citation_precision"] == 0.5
        assert summary["gold_citation_precision"] == 0.5
        assert summary["gold_citation_recall"] == 1.0
        assert os.path.exists(outp)
    finally:
        for p in (inp, saved, outp):
            if os.path.exists(p):
                os.remove(p)


def test_rescore_write_back_updates_results_file():
    """--write with --rescore writes recomputed summary back into results file."""
    import json, tempfile, os
    rows = [_row("A1", True,
                 [{"chunk_id": "c1", "text": "gold text", "source": "s.md", "page": 1}],
                 ["c1"])]
    inp = tempfile.mktemp(suffix=".jsonl")
    saved = tempfile.mktemp(suffix=".json")
    try:
        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(saved, "w", encoding="utf-8") as f:
            json.dump({"results": [{"id": "A1", "answer": "The answer is [C1].",
                                    "latency_s": 0.5, "refused": False, "answerable": True}],
                       "summary": {"stale": True}}, f)

        from eval.run_eval import rescore  # noqa: E402
        rescore(input_path=inp, results_path=saved, output_path=None, write_back=True)

        with open(saved, "r", encoding="utf-8") as f:
            updated = json.load(f)
        # Summary was recomputed: [C1] valid and gold [C1] -> both precisions 1.0
        assert updated["summary"]["gold_citation_precision"] == 1.0
        assert updated["summary"]["valid_citation_precision"] == 1.0
        assert "stale" not in updated["summary"]
    finally:
        for p in (inp, saved):
            if os.path.exists(p):
                os.remove(p)


def test_golden_eval_oracle_not_all_c1():
    """All oracle chunks must not sit at [C1]; positions must be rotated."""
    import json
    positions = set()
    with open("eval/golden_eval.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("answerable", False):
                continue
            gold_ids = set(row.get("gold_chunk_ids", []))
            for i, c in enumerate(row.get("chunks", []), start=1):
                if c.get("chunk_id") in gold_ids:
                    positions.add(i)
    assert positions, "no oracle positions found"
    assert positions != {1}, f"all oracles at [C1]: {positions}"


def test_messages_format_gold_chunk_ids_from_assistant():
    """messages-format row with oracle at [C4] resolves gold_chunk_ids to [C4] only."""
    from eval.run_eval import _normalize_row

    row = {
        "doc_id": "ssta.md",
        "sample_type": "single_chunk_oracle",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "[C1 | source: d1.md, p.1] distractor1\n[C2 | source: d1.md, p.2] distractor2\n[C3 | source: d1.md, p.3] distractor3\n[C4 | source: ssta.md, p.1] oracle text"},
            {"role": "assistant", "content": "The answer is [C4]."},
        ],
    }
    normalized = _normalize_row(row)
    assert normalized["gold_chunk_ids"] == ["C4"], f"expected ['C4'], got {normalized.get('gold_chunk_ids')}"
    assert normalized["answerable"] is True


def test_messages_format_refusal_row_empty_gold():
    """unanswerable messages-format row gets gold_chunk_ids=[]."""
    from eval.run_eval import _normalize_row

    row = {
        "doc_id": "ssta.md",
        "sample_type": "unanswerable",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "[C1 | source: d1.md, p.1] distractor\n[C2 | source: d1.md, p.2] distractor"},
            {"role": "assistant", "content": "Insufficient context in the retrieved VLSI documents to answer this reliably."},
        ],
    }
    normalized = _normalize_row(row)
    assert normalized["gold_chunk_ids"] == [], f"expected [], got {normalized.get('gold_chunk_ids')}"
    assert normalized["answerable"] is False


def test_top_level_gold_chunk_ids_takes_precedence():
    """Explicit top-level gold_chunk_ids is preferred over assistant-derived."""
    from eval.run_eval import _normalize_row

    row = {
        "id": "X1",
        "query": "q?",
        "chunks": [{"chunk_id": "c1", "text": "t1", "source": "s.md", "page": 1}],
        "answerable": True,
        "gold_chunk_ids": ["C1"],
        "reference_answer": "The answer is [C1].",
    }
    normalized = _normalize_row(row)
    assert normalized["gold_chunk_ids"] == ["C1"]


def test_rescore_with_input_recomputes_offline():
    """--rescore with --input recomputes exact precision/recall offline."""
    from eval.run_eval import rescore
    import json, tempfile, os

    rows = [
        {
            "id": "A1",
            "query": "q?",
            "chunks": [
                {"chunk_id": "c1", "text": "gold text", "source": "s.md", "page": 1},
                {"chunk_id": "c2", "text": "distractor text", "source": "s.md", "page": 2},
            ],
            "answerable": True,
            "gold_chunk_ids": ["C1"],
            "reference_answer": "ans",
        },
    ]
    inp = tempfile.mktemp(suffix=".jsonl")
    saved = tempfile.mktemp(suffix=".json")
    outp = tempfile.mktemp(suffix=".json")
    try:
        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(saved, "w", encoding="utf-8") as f:
            json.dump({"results": [{"id": "A1", "answer": "The answer is [C2].",
                                    "latency_s": 0.5, "refused": False, "answerable": True}]}, f)

        summary = rescore(input_path=inp, results_path=saved, output_path=outp)["summary"]
        # cited [C2] is not in gold [C1] -> gold precision 0.0, recall 0.0
        assert summary["gold_citation_precision"] == 0.0, summary
        assert summary["gold_citation_recall"] == 0.0, summary
        assert summary["valid_citation_precision"] == 1.0, summary  # [C2] is a valid position
        assert os.path.exists(outp)
    finally:
        for p in (inp, saved, outp):
            if os.path.exists(p):
                os.remove(p)

