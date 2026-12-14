"""RAG pipeline for the VLSI RAG application.

Retrieves chunks, renders them into the prompt contract context, obtains an
answer from the LLM, and extracts sorted unique citation tokens with latency.
"""

from __future__ import annotations

import re
from typing import Callable

from src.config import ChunkWithScore, PromptContract
from src.llm_client import LLMClient

RetrieveFn = Callable[[str, int], list[ChunkWithScore]]

_CITATION_RE = re.compile(r"\[C(\d+)\]")


class RAGPipeline:
    def __init__(
        self,
        retrieve_fn: RetrieveFn,
        llm: LLMClient,
        contract: PromptContract,
    ) -> None:
        self._retrieve_fn = retrieve_fn
        self._llm = llm
        self._contract = contract
        self.last_chunks: list = []
        self.last_latency_s: float | None = None

    def query(self, question: str) -> dict:
        retrieved = self._retrieve_fn(question, self._contract.top_k)
        self.last_chunks = [item.chunk for item in retrieved]
        formatted = []
        for index, chunk in enumerate(self.last_chunks, start=1):
            formatted.append(
                self._contract.chunk_wrapper.format(
                    i=index,
                    doc_name=chunk.source,
                    page=chunk.page,
                    chunk_text=chunk.text,
                )
            )
        context = "\n".join(formatted)
        user_message = context + "\n\nQuestion: " + question
        messages = [
            {"role": "system", "content": self._contract.system_prompt},
            {"role": "user", "content": user_message},
        ]
        answer = self._llm.chat(messages)
        self.last_latency_s = self._llm.last_latency_s
        refused = answer.strip() == self._contract.abstention_string
        cited = {
            int(match.group(1)) for match in _CITATION_RE.finditer(answer)
        }
        citations = sorted(
            (f"[C{k}]" for k in cited if 1 <= k <= len(self.last_chunks)),
            key=lambda token: int(token[2:-1]),
        )
        return {
            "answer": answer,
            "citations": citations,
            "refused": refused,
            "latency_s": self.last_latency_s,
        }
