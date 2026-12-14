"""LLM client for the VLSI RAG application.

Wraps an OpenAI-compatible chat completions endpoint (llama-server).
Never imports PyTorch, transformers, or Unsloth.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
from openai import OpenAI
from openai import APIConnectionError, APITimeoutError

from src.config import AppSettings, PromptContract


class LLMClient:
    def __init__(
        self,
        settings: AppSettings,
        contract: PromptContract,
        timeout_s: float = 120.0,
    ) -> None:
        self._settings = settings
        self._contract = contract
        self._timeout_s = timeout_s
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=timeout_s,
            max_retries=0,
        )
        self.last_latency_s: float | None = None
        self.last_error: str | None = None

    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> str:
        """Send a chat completion request and return the model output string.

        On connection failure or timeout, records the error and returns the
        contract abstention string so the caller can treat it as a refusal.
        """
        self.last_error = None
        start = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._settings.llm_model,
                messages=messages,
                temperature=(
                    self._contract.temperature if temperature is None else temperature
                ),
                top_p=self._contract.top_p,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": bool(
                            self._contract.enable_thinking
                            if enable_thinking is None
                            else enable_thinking
                        )
                    }
                },
            )
            content = response.choices[0].message.content or ""
            self.last_latency_s = time.perf_counter() - start
            return content
        except (APIConnectionError, APITimeoutError, httpx.ConnectError,
                httpx.ReadTimeout, httpx.ConnectTimeout, OSError) as exc:
            self.last_latency_s = time.perf_counter() - start
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self._contract.abstention_string
        except Exception as exc:  # pragma: no cover - unexpected upstream errors
            self.last_latency_s = time.perf_counter() - start
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self._contract.abstention_string

    def chat_with_metadata(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Return model output plus latency and error metadata."""
        content = self.chat(
            messages,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )
        return {
            "content": content,
            "latency_s": self.last_latency_s,
            "error": self.last_error,
            "model": self._settings.llm_model,
            "base_url": self._settings.llm_base_url,
        }
