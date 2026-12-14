"""Offline-safe unit tests for src.llm_client.LLMClient.

Mocks httpx/OpenAI transport so no network or running server is required.
Includes an optional live-server smoke test that is skipped when port 8080
is not reachable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from src.config import AppSettings, PromptContract  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402

ABSTENTION = "Insufficient context in the retrieved VLSI documents to answer this reliably."


def _make_client():
    settings = AppSettings(
        llm_base_url="http://127.0.0.1:8080/v1",
        llm_api_key="not-needed",
        llm_model="gemma-4-E4B-it-Q4_K_M",
        enable_thinking=False,
    )
    contract = PromptContract(
        system_prompt="Answer from context.",
        chunk_wrapper="[C{i} | source: {doc_name}, p.{page}] {chunk_text}",
        abstention_string=ABSTENTION,
        temperature=0.2,
        top_p=0.9,
        enable_thinking=False,
        top_k=4,
        hybrid_limit=15,
    )
    return LLMClient(settings, contract, timeout_s=10.0)


def test_client_tracks_latency_and_content():
    client = _make_client()
    fake_response = MagicMock()
    fake_response.choices = [MagicMock()]
    fake_response.choices[0].message.content = "The answer is [C1]."

    with patch.object(client._client.chat.completions, "create",
                      return_value=fake_response):
        result = client.chat([{"role": "user", "content": "What is X?"}])

    assert result == "The answer is [C1]."
    assert client.last_latency_s is not None
    assert client.last_latency_s >= 0.0
    assert client.last_error is None


def test_client_chat_with_metadata():
    client = _make_client()
    fake_response = MagicMock()
    fake_response.choices = [MagicMock()]
    fake_response.choices[0].message.content = "The answer is [C1]."

    with patch.object(client._client.chat.completions, "create",
                      return_value=fake_response):
        meta = client.chat_with_metadata(
            [{"role": "user", "content": "What is X?"}]
        )

    assert meta["content"] == "The answer is [C1]."
    assert meta["latency_s"] is not None
    assert meta["error"] is None
    assert meta["model"] == "gemma-4-E4B-it-Q4_K_M"
    assert meta["base_url"] == "http://127.0.0.1:8080/v1"


def test_client_connection_error_returns_abstention():
    client = _make_client()

    with patch.object(client._client.chat.completions, "create",
                      side_effect=ConnectionError("connection refused")):
        result = client.chat([{"role": "user", "content": "What is X?"}])

    assert result == ABSTENTION
    assert client.last_error is not None
    assert "ConnectionError" in client.last_error or "connection refused" in client.last_error


def test_client_timeout_returns_abstention():
    client = _make_client()

    with patch.object(client._client.chat.completions, "create",
                      side_effect=TimeoutError("read timed out")):
        result = client.chat([{"role": "user", "content": "What is X?"}])

    assert result == ABSTENTION
    assert client.last_error is not None


def test_client_empty_content_returns_empty_string():
    client = _make_client()
    fake_response = MagicMock()
    fake_response.choices = [MagicMock()]
    fake_response.choices[0].message.content = None

    with patch.object(client._client.chat.completions, "create",
                      return_value=fake_response):
        result = client.chat([{"role": "user", "content": "What is X?"}])

    assert result == ""


@pytest.mark.live_server
def test_live_server_smoke():
    """Optional live-server smoke test. Skipped when port 8080 is down."""
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect(("127.0.0.1", 8080))
    except OSError:
        pytest.skip("llama-server not reachable on 127.0.0.1:8080")
    finally:
        sock.close()

    client = _make_client()
    result = client.chat(
        [{"role": "user", "content": "Say hello [C1]."}],
        temperature=0.1,
    )
    assert isinstance(result, str)
    assert len(result) > 0
