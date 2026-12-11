"""LLM client for the VLSI RAG application.

Wraps an OpenAI-compatible chat completions endpoint. Never imports PyTorch,
transformers, or Unsloth.
"""

from openai import OpenAI

from src.config import AppSettings, PromptContract


class LLMClient:
    def __init__(self, settings: AppSettings, contract: PromptContract) -> None:
        self._settings = settings
        self._contract = contract
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
        )

    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> str:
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
        return response.choices[0].message.content
