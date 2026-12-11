"""Offline smoke test for scripts/ingest_raw.py using data/sample_docs/."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ingest_raw import scan_and_ingest  # noqa: E402


def test_ingest_sample_docs_to_temp_disk():
    with tempfile.TemporaryDirectory() as d:
        qdrant_path = os.path.join(d, "qdrant_db")
        bm25_path = os.path.join(d, "bm25.pkl")
        result = scan_and_ingest(
            raw_dir="data/sample_docs",
            qdrant_path=qdrant_path,
            bm25_path=bm25_path,
        )
        assert result["total"] > 0, result
        assert result["message"] == "OK"
        # every sample doc produced chunks
        for name in ("ssta_guide.md", "drc_manual.md"):
            assert name in result["files"], result["files"]
            assert result["files"][name] > 0
        # verify summary JSON is printable
        json.dumps(result)
