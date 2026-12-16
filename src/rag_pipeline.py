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

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|greetings|good morning|good afternoon|good evening|"
    r"howdy|yo|hiya|sup|what'?s up|good day)\s*[.!]?\s*$",
    re.IGNORECASE,
)

_HELP_RE = re.compile(
    r"^\s*(who (are you|is this)|what (can you|do you) (do|help with)|"
    r"what is this|about this (app|bot)|help)\s*[.?]?\s*$",
    re.IGNORECASE,
)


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
        self.last_greeting: bool = False

    def _is_greeting(self, question: str) -> bool:
        return bool(_GREETING_RE.match(question)) or bool(_HELP_RE.match(question))

    def query(self, question: str) -> dict:
        # Short-circuit simple greetings / help questions without retrieval.
        if self._is_greeting(question):
            self.last_chunks = []
            self.last_greeting = True
            self.last_latency_s = 0.0
            return {
                "answer": (
                    "Hello! I'm the VLSI RAG assistant. Ask me about setup/hold "
                    "timing, SDC constraints, DRC rules, clock domain crossing, "
                    "floorplanning, or any other VLSI/EDA topic covered in the "
                    "ingested documents."
                ),
                "citations": [],
                "refused": False,
                "latency_s": 0.0,
            }
        self.last_greeting = False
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
        # Extract all [Ck] tags in order of first appearance, deduplicating
        # and filtering out out-of-range indices (e.g., [C9] with only 2 chunks).
        cited_ordered: list[int] = []
        seen: set[int] = set()
        for match in _CITATION_RE.finditer(answer):
            k = int(match.group(1))
            if k not in seen and 1 <= k <= len(self.last_chunks):
                seen.add(k)
                cited_ordered.append(k)
        citations = [f"C{k}" for k in cited_ordered]
        return {
            "answer": answer,
            "citations": citations,
            "refused": refused,
            "latency_s": self.last_latency_s,
        }
