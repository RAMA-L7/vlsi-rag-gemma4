"""RAFT dataset validator: schema, [Ck] citation validity, refusal string,
zero doc_id leaks across train/val/golden_eval, token-length ceiling."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_contract  # noqa: E402

_CITATION_RE = re.compile(r"\[C(\d+)\]")
MAX_PROMPT_CHARS = 2000


def _load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _n_chunks_in_user(user_msg: str) -> int:
    # count rendered [C{i} | source: ...] wrappers
    return len(re.findall(r"\[C\d+ \| source: ", user_msg))


def validate(
    train_path: str = "training/raft_train.jsonl",
    val_path: str = "training/raft_val.jsonl",
    golden_eval_path: str | None = "eval/golden_eval.jsonl",
) -> dict:
    contract = load_contract()
    train_rows = _load_jsonl(train_path)
    val_rows = _load_jsonl(val_path)
    golden_rows = _load_jsonl(golden_eval_path) if golden_eval_path and Path(golden_eval_path).exists() else []

    errors: list[str] = []
    all_doc_ids: dict[str, str] = {}  # doc_id -> file
    golden_doc_ids: set[str] = set()

    for c in (r for r in golden_rows for r in r.get("chunks", [])):
        golden_doc_ids.add(c["source"])

    def check_rows(rows: list[dict], label: str):
        for idx, row in enumerate(rows):
            rid = row.get("doc_id", f"row{idx}")
            # schema
            if not isinstance(row.get("doc_id"), str) or not row["doc_id"]:
                errors.append(f"{label}[{idx}]: missing doc_id")
                continue
            if row.get("sample_type") not in ("single_chunk_oracle", "multi_chunk_synthesis", "unanswerable"):
                errors.append(f"{label}[{idx}]: invalid sample_type {row.get('sample_type')}")
            msgs = row.get("messages")
            if not (isinstance(msgs, list) and len(msgs) == 3):
                errors.append(f"{label}[{idx}]: messages must be 3 chat rows")
                continue
            if msgs[0].get("role") != "system" or msgs[1].get("role") != "user" or msgs[2].get("role") != "assistant":
                errors.append(f"{label}[{idx}]: wrong message roles")
            user_msg = msgs[1].get("content", "")
            answer = msgs[2].get("content", "")
            system_msg = msgs[0].get("content", "")
            if system_msg != contract.system_prompt:
                errors.append(f"{label}[{idx}]: system prompt mismatch")
            # token-length ceiling
            if len(user_msg) > MAX_PROMPT_CHARS:
                errors.append(f"{label}[{idx}]: user prompt {len(user_msg)} chars > {MAX_PROMPT_CHARS}")
            # [Ck] validity: every cited [Ck] in assistant answer must exist in user prompt (1<=k<=n)
            n = _n_chunks_in_user(user_msg)
            cited = {int(m.group(1)) for m in _CITATION_RE.finditer(answer)}
            # gold chunk ids for this row (from messages if present)
            gold_chunk_ids = set(row.get("gold_chunk_ids", []))
            # Non-refusal rows must cite at least one [Ck]
            is_refusal = answer.strip() == contract.abstention_string
            if not is_refusal and not cited:
                errors.append(f"{label}[{idx}]: non-refusal answer has zero [Ck] citations")
            # every cited [Ck] must be in range
            for k in cited:
                if not (1 <= k <= n):
                    errors.append(f"{label}[{idx}]: assistant cites [C{k}] but only {n} chunks rendered")
                # cited indices must match gold_chunk_ids when present
                if gold_chunk_ids:
                    gold_positions = set()
                    for g in gold_chunk_ids:
                        if isinstance(g, str) and g.startswith("C"):
                            try:
                                gold_positions.add(int(g[1:]))
                            except ValueError:
                                pass
                        else:
                            try:
                                gsplit = str(g).split("::")[-1]
                                gold_positions.add(int(gsplit))
                            except ValueError:
                                pass
                    if k not in gold_positions:
                        errors.append(f"{label}[{idx}]: assistant cites [C{k}] not in gold_chunk_ids {sorted(gold_chunk_ids)}")
            # refusal string on unanswerable
            if row.get("sample_type") == "unanswerable":
                if answer.strip() != contract.abstention_string:
                    errors.append(f"{label}[{idx}]: unanswerable row did not use exact abstention string")
            # doc_id tracking
            all_doc_ids.setdefault(row["doc_id"], label)

    check_rows(train_rows, "train")
    check_rows(val_rows, "val")

    # zero doc_id overlap train/val/golden
    train_ids = {r["doc_id"] for r in train_rows if isinstance(r.get("doc_id"), str)}
    val_ids = {r["doc_id"] for r in val_rows if isinstance(r.get("doc_id"), str)}
    overlap = train_ids & val_ids
    if overlap:
        errors.append(f"doc_id overlap train/val: {sorted(overlap)}")
    leak_train = train_ids & golden_doc_ids
    leak_val = val_ids & golden_doc_ids
    if leak_train:
        errors.append(f"doc_id leak train vs golden_eval: {sorted(leak_train)}")
    if leak_val:
        errors.append(f"doc_id leak val vs golden_eval: {sorted(leak_val)}")

    # Refusal row minimum: train must have >=1 refusal row when len(train) >= 20
    train_refusal_rows = [r for r in train_rows if r.get("sample_type") == "unanswerable"]
    if len(train_rows) >= 20 and len(train_refusal_rows) == 0:
        errors.append("train has 0 refusal rows but len(train) >= 20")

    passed = len(errors) == 0
    report = {
        "passed": passed,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "golden_rows": len(golden_rows),
        "errors": errors,
    }
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] train={len(train_rows)} val={len(val_rows)} golden={len(golden_rows)} errors={len(errors)}")
    for e in errors[:50]:
        print("  -", e)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate RAFT dataset")
    parser.add_argument("--train", default="training/raft_train.jsonl")
    parser.add_argument("--val", default="training/raft_val.jsonl")
    parser.add_argument("--golden-eval", default="eval/golden_eval.jsonl")
    args = parser.parse_args()
    report = validate(train_path=args.train, val_path=args.val, golden_eval_path=args.golden_eval)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
