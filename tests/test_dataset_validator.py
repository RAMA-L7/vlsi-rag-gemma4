"""Offline-safe tests for the RAFT dataset validator."""

from __future__ import annotations

import json
import sys
import tempfile
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.validate_dataset import validate  # noqa: E402
from src.config import load_contract  # noqa: E402

_CONTRACT = load_contract()


def _write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _row(doc_id, sample_type, answer, user_text, system_prompt=None):
    if system_prompt is None:
        system_prompt = _CONTRACT.system_prompt
    return {
        "doc_id": doc_id,
        "sample_type": sample_type,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ],
    }


def test_valid_rows_pass():
    with tempfile.TemporaryDirectory() as d:
        train = os.path.join(d, "train.jsonl")
        val = os.path.join(d, "val.jsonl")
        _write_jsonl(train, [
            _row("d1.md", "single_chunk_oracle", "Ans [C1].", "[C1 | source: d1.md, p.1] text here"),
        ])
        _write_jsonl(val, [
            _row("d2.md", "unanswerable", "Insufficient context in the retrieved VLSI documents to answer this reliably.", "[C1 | source: d2.md, p.1] distractor"),
        ])
        report = validate(train_path=train, val_path=val, golden_eval_path=None)
        assert report["passed"] is True, report["errors"]


def test_invalid_citation_fails():
    with tempfile.TemporaryDirectory() as d:
        train = os.path.join(d, "train.jsonl")
        val = os.path.join(d, "val.jsonl")
        # cites [C5] but only 2 chunks rendered
        _write_jsonl(train, [
            _row("d1.md", "single_chunk_oracle", "Ans [C1] and [C5].", "[C1 | source: d1.md, p.1] t1\n[C2 | source: d1.md, p.2] t2"),
        ])
        _write_jsonl(val, [])
        report = validate(train_path=train, val_path=val, golden_eval_path=None)
        assert report["passed"] is False
        assert any("cites [C5]" in e for e in report["errors"]), report["errors"]


def test_doc_id_leak_train_val_fails():
    with tempfile.TemporaryDirectory() as d:
        train = os.path.join(d, "train.jsonl")
        val = os.path.join(d, "val.jsonl")
        _write_jsonl(train, [_row("d1.md", "single_chunk_oracle", "A [C1].", "[C1 | source: d1.md, p.1] t")])
        _write_jsonl(val, [_row("d1.md", "unanswerable", "Insufficient context in the retrieved VLSI documents to answer this reliably.", "[C1 | source: d1.md, p.1] t")])
        report = validate(train_path=train, val_path=val, golden_eval_path=None)
        assert report["passed"] is False
        assert any("overlap train/val" in e for e in report["errors"]), report["errors"]


def test_wrong_refusal_text_fails():
    with tempfile.TemporaryDirectory() as d:
        train = os.path.join(d, "train.jsonl")
        val = os.path.join(d, "val.jsonl")
        _write_jsonl(train, [_row("d1.md", "unanswerable", "I don't know.", "[C1 | source: d1.md, p.1] t")])
        _write_jsonl(val, [])
        report = validate(train_path=train, val_path=val, golden_eval_path=None)
        assert report["passed"] is False
        assert any("abstention string" in e for e in report["errors"]), report["errors"]


def test_token_ceiling_fails():
    with tempfile.TemporaryDirectory() as d:
        train = os.path.join(d, "train.jsonl")
        val = os.path.join(d, "val.jsonl")
        long_text = "x" * 2500
        _write_jsonl(train, [_row("d1.md", "single_chunk_oracle", "A [C1].", "[C1 | source: d1.md, p.1] " + long_text)])
        _write_jsonl(val, [])
        report = validate(train_path=train, val_path=val, golden_eval_path=None)
        assert report["passed"] is False
        assert any("chars >" in e for e in report["errors"]), report["errors"]


def test_uncited_non_refusal_row_fails():
    """A non-refusal answer with zero [Ck] tags must fail validation."""
    with tempfile.TemporaryDirectory() as d:
        train = os.path.join(d, "train.jsonl")
        val = os.path.join(d, "val.jsonl")
        _write_jsonl(train, [
            _row("d1.md", "single_chunk_oracle", "No citations here at all.", "[C1 | source: d1.md, p.1] text here"),
        ])
        _write_jsonl(val, [])
        report = validate(train_path=train, val_path=val, golden_eval_path=None)
        assert report["passed"] is False
        assert any("zero [Ck] citations" in e for e in report["errors"]), report["errors"]


def test_refusal_row_minimum_train_fails():
    """train with >=20 rows and 0 refusal rows must fail validation."""
    with tempfile.TemporaryDirectory() as d:
        train = os.path.join(d, "train.jsonl")
        val = os.path.join(d, "val.jsonl")
        rows = []
        for i in range(20):
            rows.append(_row("d1.md", "single_chunk_oracle", f"Ans [C{i%4+1}].", f"[C{i%4+1} | source: d1.md, p.1] t{i}"))
        _write_jsonl(train, rows)
        _write_jsonl(val, [])
        report = validate(train_path=train, val_path=val, golden_eval_path=None)
        assert report["passed"] is False
        assert any("0 refusal rows" in e for e in report["errors"]), report["errors"]
