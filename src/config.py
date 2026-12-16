"""Fixed configuration schemas and shared interfaces for the VLSI RAG app.

Runtime settings: .env  (via pydantic-settings)
Prompts / contracts: configs/prompt_contract.yaml  (single source of truth for src/ and training/)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class Chunk:
    """Retrieved document chunk carried between ingest, retriever, and pipeline."""
    chunk_id: str
    text: str
    source: str
    page: int


@dataclass(frozen=True)
class ChunkWithScore:
    chunk: Chunk
    score: float


class PromptContract(BaseModel):
    system_prompt: str
    chunk_wrapper: str = "[C{i} | source: {doc_name}, p.{page}] {chunk_text}"
    abstention_string: str = (
        "Insufficient context in the retrieved VLSI documents to answer this reliably."
    )
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    enable_thinking: bool = False
    top_k: int = Field(4, ge=1)
    hybrid_limit: int = Field(15, ge=1)
    memory_window: int = Field(6, ge=1, description="Number of previous turns kept in the chat memory context window.")

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/prompt_contract.yaml") -> "PromptContract":
        with open(path, "r", encoding="utf-8") as f:
            data: dict[str, Any] = yaml.safe_load(f)
        return cls(**data)


class AppSettings(BaseSettings):
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: str = "not-needed"
    llm_model: str = "unsloth/gemma-4-E4B-it-Q4_K_M"
    enable_thinking: bool = False

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


def load_settings() -> AppSettings:
    return AppSettings()


def load_contract(path: str | Path = "configs/prompt_contract.yaml") -> PromptContract:
    return PromptContract.from_yaml(path)
