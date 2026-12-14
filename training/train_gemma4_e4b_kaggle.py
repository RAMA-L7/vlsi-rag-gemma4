"""Kaggle T4 QLoRA fine-tuning script for gemma-4-E4B-it (RAFT).

Runs on Kaggle T4 GPU only. Local import is syntax-only (no torch/unsloth at
module import time) so the CPU-only .venv stays clean.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Top-of-file default constants (overridden by CLI flags).
# `kaggle kernels push` runs with no CLI args -> smoke test, no GGUF, no HF push.
# ---------------------------------------------------------------------------
RUN_MODE = "smoke"            # "smoke" | "full"
EXPORT_GGUF = False           # export Q4_K_M GGUF after training
EXPORT_LORA_GGUF = False      # convert LoRA adapter to GGUF via convert_lora_to_gguf.py
HF_REPO_ID = ""               # HF repo id for adapter push; empty = skip push


def _bootstrap_kaggle_runtime() -> None:
    """Install GPU deps only on Kaggle when unsloth is missing.

    Guarded so local CPU .venv is never touched.
    """
    if not os.path.exists("/kaggle/working"):
        return
    try:
        import unsloth  # noqa: F401
        return
    except ImportError:
        pass
    pkgs = [
        "unsloth",
        "transformers>=5.10.1",
        "trl>=0.16.0",
        "peft>=0.19.0",
        "datasets",
        "accelerate",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)


_bootstrap_kaggle_runtime()


def _import_unsloth():
    from unsloth import FastModel, get_chat_template, train_on_responses_only
    return FastModel, get_chat_template, train_on_responses_only


def _import_trainer():
    from trl import SFTTrainer, SFTConfig
    return SFTTrainer, SFTConfig


def _resolve_kaggle_input(path: str) -> str:
    """If running on Kaggle and a same-named file exists under /kaggle/input/<slug>/,
    return that path; otherwise return the original path unchanged."""
    if not os.path.exists("/kaggle/input"):
        return path
    name = os.path.basename(path)
    for root, _dirs, files in os.walk("/kaggle/input"):
        if name in files:
            return os.path.join(root, name)
    return path


def _get_hf_token() -> str | None:
    """Read HF_TOKEN from Kaggle User Secrets, falling back to env."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass
    return os.environ.get("HF_TOKEN")


def load_dataset(train_path: str, val_path: str):
    from datasets import load_dataset
    data = load_dataset("json", data_files={"train": train_path, "val": val_path})
    return data["train"], data["val"]


def train(
    train_path: str = "training/raft_train.jsonl",
    val_path: str = "training/raft_val.jsonl",
    output_dir: str = "outputs/adapter",
    max_steps: int = 15,
    num_train_epochs: int | None = None,
    export_gguf: bool = False,
    export_lora_gguf: bool = False,
    hf_token: str | None = None,
    hf_repo_id: str | None = None,
) -> dict:
    # Resolve dataset paths for Kaggle input mount.
    train_path = _resolve_kaggle_input(train_path)
    val_path = _resolve_kaggle_input(val_path)

    # On Kaggle without explicit output dir, write to /kaggle/working/outputs/.
    if os.path.exists("/kaggle/working") and output_dir == "outputs/adapter":
        output_dir = "/kaggle/working/outputs/adapter"

    FastModel, get_chat_template, train_on_responses_only = _import_unsloth()
    SFTTrainer, SFTConfig = _import_trainer()

    model, tokenizer = FastModel.from_pretrained(
        model_name="unsloth/gemma-4-E4B-it",
        max_seq_length=2048,
        load_in_4bit=True,
    )

    # LoRA via FastModel.get_peft_model (unsloth-native, not vanilla peft).
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )

    # Unwrap Gemma4Processor for the single-BOS assertion.
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)

    # Pre-train assertions: single BOS token.
    bos = text_tok.bos_token
    assert bos is not None, "BOS token missing"
    ids = text_tok(bos, add_special_tokens=False)["input_ids"]
    assert len(ids) == 1, f"Expected single BOS token, got {ids}"

    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")

    train_ds, val_ds = load_dataset(train_path, val_path)

    def apply_chat_template(example):
        texts = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": texts}

    train_ds = train_ds.map(apply_chat_template)
    val_ds = val_ds.map(apply_chat_template)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_length=2048,
        args=SFTConfig(
            max_steps=max_steps,
            num_train_epochs=num_train_epochs if num_train_epochs else 1,
            learning_rate=1e-4,
            fp16=False,
            bf16=False,
            save_strategy="no",
            optim="adamw_8bit",
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            warmup_steps=5,
            logging_steps=5,
            output_dir=output_dir,
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )

    # Non-zero label assertion before training starts.
    labels = trainer.train_dataset[0]["labels"]
    nonzero_labels = sum(1 for x in labels if x != -100)
    assert nonzero_labels > 0, "Zero non -100 labels detected"

    # Gemma 4 turn markers (uses <|turn> markers only).
    tokenizer.chat_template = (
        "{{ bos_token }}{% for message in messages %}"
        "{% if message['role'] == 'user' %}<|turn>user\n{{ message['content'] }}"
        "{% elif message['role'] == 'assistant' %}<|turn>model\n{{ message['content'] }}"
        "{% endif %}{% endfor %}"
    )

    trainer.train()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    result = {"adapter_dir": output_dir, "max_steps": max_steps}

    if export_gguf:
        model.save_pretrained_gguf(output_dir, tokenizer, quantization_method="q4_k_m")
        result["gguf"] = os.path.join(output_dir, "model.q4_k_m.gguf")

    if export_lora_gguf:
        # Locate convert_lora_to_gguf.py: prefer unsloth's bundled copy, else
        # shallow-clone llama.cpp into /tmp/llama_cpp_lora.
        convert_script = "/root/.unsloth/llama.cpp/convert_lora_to_gguf.py"
        if not os.path.exists(convert_script):
            clone_dir = "/tmp/llama_cpp_lora"
            if not os.path.exists(os.path.join(clone_dir, "convert_lora_to_gguf.py")):
                subprocess.check_call(
                    [
                        "git", "clone", "--depth", "1",
                        "https://github.com/ggml-org/llama.cpp", clone_dir,
                    ]
                )
            convert_script = os.path.join(clone_dir, "convert_lora_to_gguf.py")
        subprocess.check_call(
            [
                sys.executable,
                convert_script,
                output_dir,
                "--base-model-id",
                "unsloth/gemma-4-E4B-it",
                "--outfile",
                os.path.join(output_dir, "lora-f16.gguf"),
                "--outtype",
                "f16",
            ]
        )
        result["lora_gguf"] = os.path.join(output_dir, "lora-f16.gguf")

    # HF push only when repo id + token are present; otherwise skip cleanly.
    if hf_repo_id and hf_token:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hf_repo_id, private=True, exist_ok=True)
        api.upload_folder(folder_path=output_dir, repo_id=hf_repo_id, repo_type="model")
        result["hf_repo_id"] = hf_repo_id
    else:
        result["hf_push_skipped"] = True

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle T4 gemma-4-E4B RAFT fine-tune")
    parser.add_argument("--train", default="training/raft_train.jsonl")
    parser.add_argument("--val", default="training/raft_val.jsonl")
    parser.add_argument("--train-file", default=None,
                        help="Override train dataset path (Colab portability)")
    parser.add_argument("--val-file", default=None,
                        help="Override validation dataset path (Colab portability)")
    parser.add_argument("--output-dir", default="outputs/adapter")
    parser.add_argument("--smoke-test", action="store_true", default=RUN_MODE == "smoke",
                        help="Run 15-step smoke test")
    parser.add_argument("--full-run", action="store_true", default=RUN_MODE == "full",
                        help="Run 2-3 epochs instead of smoke test")
    parser.add_argument("--export-gguf", action="store_true", default=EXPORT_GGUF,
                        help="Export Q4_K_M GGUF")
    parser.add_argument("--export-lora-gguf", action="store_true", default=EXPORT_LORA_GGUF,
                        help="Convert LoRA adapter to GGUF via convert_lora_to_gguf.py")
    parser.add_argument("--hf-repo-id", default=HF_REPO_ID or None)
    args = parser.parse_args()

    if args.full_run:
        max_steps = -1
        num_train_epochs = 2
    else:
        max_steps = 15
        num_train_epochs = None

    hf_token = _get_hf_token()
    hf_repo_id = args.hf_repo_id or None

    train_path = args.train_file or args.train
    val_path = args.val_file or args.val

    result = train(
        train_path=train_path,
        val_path=val_path,
        output_dir=args.output_dir,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        export_gguf=args.export_gguf,
        export_lora_gguf=args.export_lora_gguf,
        hf_token=hf_token,
        hf_repo_id=hf_repo_id,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
