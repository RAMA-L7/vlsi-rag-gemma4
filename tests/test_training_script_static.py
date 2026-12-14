"""Static (AST) tests for the Kaggle training script — no torch/unsloth needed."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCRIPT = Path(__file__).resolve().parents[1] / "training" / "train_gemma4_e4b_kaggle.py"


def _source() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def test_valid_syntax():
    tree = ast.parse(_source())
    assert isinstance(tree, ast.Module)


def test_fastmodel_get_peft_model():
    src = _source()
    assert "FastModel.get_peft_model" in src


def test_no_finetune_vision_layers_in_from_pretrained():
    src = _source()
    # finetune_vision_layers must NOT appear inside FastModel.from_pretrained call
    m = re.search(r"FastModel\.from_pretrained\(.*?\)", src, re.DOTALL)
    assert m is not None
    assert "finetune_vision_layers" not in m.group(0)


def test_peft_get_peft_model_removed():
    src = _source()
    assert "from peft import get_peft_model" not in src


def test_gemma4_turn_markers():
    src = _source()
    # Literal backslash-n in source (Gemma 4 turn markers)
    assert "<|turn>user\\n" in src
    assert "<|turn>model\\n" in src


def test_no_start_header_id():
    src = _source()
    assert "<|start_header_id|>" not in src


def test_no_eot_id():
    src = _source()
    assert "<|eot_id|>" not in src


def test_save_strategy_no():
    src = _source()
    assert 'save_strategy="no"' in src


def test_max_length_2048():
    src = _source()
    assert "max_length=2048" in src


def test_fp16_false_bf16_false():
    src = _source()
    assert "fp16=False" in src
    assert "bf16=False" in src


def test_no_manual_chat_template_overwrite():
    src = _source()
    # No broken manual <|eot_id|> chat_template string assignment
    assert "tokenizer.chat_template =" not in src or "<|eot_id|>" not in src


def test_train_on_responses_only_gemma_markers():
    src = _source()
    assert 'instruction_part="<|turn>user\\n"' in src or "instruction_part='<|turn>user\\n'" in src
    assert 'response_part="<|turn>model\\n"' in src or "response_part='<|turn>model\\n'" in src


def test_nonzero_label_assertion_before_train():
    src = _source()
    # The assertion must come before trainer.train()
    train_idx = src.find("trainer.train()")
    assert_idx = src.find("nonzero_labels > 0")
    assert train_idx != -1
    assert assert_idx != -1
    assert assert_idx < train_idx, "label assertion must precede trainer.train()"


def test_save_pretrained_gguf_passes_tokenizer():
    src = _source()
    assert 'model.save_pretrained_gguf(output_dir, tokenizer' in src


def test_export_lora_gguf_flag():
    src = _source()
    assert "--export-lora-gguf" in src


def test_export_lora_gguf_locates_convert_script():
    src = _source()
    # Must locate convert_lora_to_gguf.py via unsloth path or /tmp clone
    assert "/root/.unsloth/llama.cpp/convert_lora_to_gguf.py" in src
    assert "/tmp/llama_cpp_lora" in src
    assert "convert_lora_to_gguf.py" in src


def test_export_lora_gguf_cli_args():
    src = _source()
    # Must invoke with --base-model-id, --outfile lora-f16.gguf, --outtype f16
    assert "--base-model-id" in src
    assert "unsloth/gemma-4-E4B-it" in src
    assert "--outfile" in src
    assert "lora-f16.gguf" in src
    assert "--outtype" in src
    assert "f16" in src


def test_cli_flags():
    src = _source()
    for flag in ("--smoke-test", "--full-run", "--export-gguf", "--export-lora-gguf",
                 "--train-file", "--val-file"):
        assert flag in src, f"missing flag {flag}"


def test_no_llama3():
    src = _source()
    assert "llama-3" not in src


def test_load_in_4bit_true():
    src = _source()
    assert 'load_in_4bit=True' in src


def test_r_16_alpha_16():
    src = _source()
    assert "lora_alpha=16" in src
    assert "r=16" in src
