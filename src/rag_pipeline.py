"""RAG pipeline for the VLSI RAG application.

Retrieves chunks, renders them into the prompt contract context, obtains an
answer from the LLM, extracts sorted unique citation tokens with latency,
and supports chat history for multi-turn memory.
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
        memory_window: int = 6,
    ) -> None:
        self._retrieve_fn = retrieve_fn
        self._llm = llm
        self._contract = contract
        # Number of previous turns to include in the context window (configurable).
        self._memory_window = max(1, int(memory_window))
        self.last_chunks: list = []
        self.last_latency_s: float | None = None
        self.last_greeting: bool = False
        self.last_refused: bool = False
        # Chat history: list of {"role": "user"|"assistant", "content": str}
        self.chat_history: list[dict] = []

    def _is_greeting(self, question: str) -> bool:
        return bool(_GREETING_RE.match(question)) or bool(_HELP_RE.match(question))

    def _highlight_citations(self, answer: str) -> str:
        """Wrap [Ck] tokens in a highlight span for UI rendering."""
        return _CITATION_RE.sub(r"<span class='cite'>[C\1]</span>", answer)

    def query(self, question: str) -> dict:
        # Short-circuit simple greetings / help questions without retrieval.
        if self._is_greeting(question):
            self.last_chunks = []
            self.last_greeting = True
            self.last_latency_s = 0.0
            self.last_refused = False
            return {
                "answer": (
                    "Hello! I'm the VLSI RAG assistant. Ask me about setup/hold "
                    "timing, SDC constraints, DRC rules, clock domain crossing, "
                    "floorplanning, physical design, or any other VLSI/EDA topic "
                    "covered in the ingested documents."
                ),
                "citations": [],
                "refused": False,
                "latency_s": 0.0,
                "highlighted_answer": None,
            }
        self.last_greeting = False

        # Retrieve with wider top_k from contract
        retrieved = self._retrieve_fn(question, self._contract.top_k)
        self.last_chunks = [item.chunk for item in retrieved]

        # Format context with chunk tags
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

        # Build conversation history for memory
        history_text = ""
        if self.chat_history:
            history_text = "\n\nPrevious conversation:\n"
            for turn in self.chat_history[-self._memory_window :]:  # last N turns for context window
                role = turn["role"]
                content = turn["content"]
                history_text += f"{role.capitalize()}: {content}\n"

        user_message = (
            context
            + history_text
            + f"\n\nCurrent question: {question}\n\n"
            "Think step by step and provide a detailed answer with citations."
        )
        messages = [
            {"role": "system", "content": self._contract.system_prompt},
            {"role": "user", "content": user_message},
        ]
        answer = self._llm.chat(messages)
        self.last_latency_s = self._llm.last_latency_s
        refused = answer.strip() == self._contract.abstention_string
        self.last_refused = refused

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

        highlighted_answer = self._highlight_citations(answer) if not refused else None

        return {
            "answer": answer,
            "citations": citations,
            "refused": refused,
            "latency_s": self.last_latency_s,
            "highlighted_answer": highlighted_answer,
        }

    def add_turn(self, role: str, content: str) -> None:
        """Append a turn to chat history for memory."""
        self.chat_history.append({"role": role, "content": content})
        # Keep history bounded to avoid context overflow
        if len(self.chat_history) > 20:
            self.chat_history = self.chat_history[-20:]

    def clear_history(self) -> None:
        self.chat_history = []