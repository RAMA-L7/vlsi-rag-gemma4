"""Static (AST) tests for the Kaggle training script — no torch/unsloth needed."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCRIPT = Path(__file__).resolve().parents[1] / "training" / "train_gemma4_e4b_kaggle.py"


def _source() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def test_valid_syntax():
    tree = ast.parse(_source())
    assert isinstance(tree, ast.Module)


def test_load_in_4bit_true():
    src = _source()
    assert 'load_in_4bit=True' in src


def test_finetune_vision_layers_false():
    src = _source()
    assert 'finetune_vision_layers=False' in src


def test_gemma4_chat_template():
    src = _source()
    assert 'chat_template="gemma-4"' in src


def test_no_llama3():
    src = _source()
    assert "llama-3" not in src


def test_cli_flags():
    src = _source()
    for flag in ("--smoke-test", "--full-run", "--export-gguf"):
        assert flag in src, f"missing flag {flag}"


def test_no_hardcoded_token():
    src = _source()
    # must read HF_TOKEN from env only, no hardcoded token literal
    assert 'os.environ.get("HF_TOKEN")' in src or "os.environ.get('HF_TOKEN')" in src
    import re
    # no hf_ followed by 20+ alphanumerics (a real token literal)
    assert not re.search(r'hf_[A-Za-z0-9]{20,}', src)


def test_single_bos_assertion():
    src = _source()
    assert "single BOS token" in src


def test_train_on_responses_only():
    src = _source()
    assert "train_on_responses_only" in src


def test_gemma_turn_markers():
    src = _source()
    assert "<|turn>user" in src
    assert "<|turn>model" in src


def test_optim_adamw_8bit():
    src = _source()
    assert 'optim="adamw_8bit"' in src


def test_max_grad_norm_0_3():
    src = _source()
    assert "max_grad_norm=0.3" in src


def test_lr_1e_4():
    src = _source()
    assert "learning_rate=1e-4" in src


def test_r_16_alpha_16():
    src = _source()
    assert "lora_alpha=16" in src
    assert "r=16" in src


def test_user_secrets_client_fallback():
    src = _source()
    # Kaggle User Secrets client with HF_TOKEN, fallback to env
    assert "UserSecretsClient" in src
    assert 'get_secret("HF_TOKEN")' in src
    assert "os.environ.get(\"HF_TOKEN\")" in src


def test_kaggle_input_resolution():
    src = _source()
    # Resolve raft jsonl from /kaggle/input/<slug>/ when mounted
    assert "/kaggle/input" in src
    assert "_resolve_kaggle_input" in src


def test_zero_hardcoded_secrets():
    src = _source()
    import re
    # no literal HF token (hf_ + 20+ alphanumerics) anywhere
    assert not re.search(r'hf_[A-Za-z0-9]{20,}', src)
    # no inline HF_TOKEN= assignment with a value
    assert not re.search(r'HF_TOKEN\s*=\s*["\'][A-Za-z0-9_.-]{20,}', src)
    # defaults are empty/placeholders, not secrets
    assert 'HF_REPO_ID = ""' in src

