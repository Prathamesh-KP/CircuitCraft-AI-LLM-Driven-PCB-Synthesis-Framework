"""Tests for response token-budget tracking."""

from src.ai.client import AIClient


def test_groq_token_limit_is_exposed_in_usage_metadata():
    client = AIClient.__new__(AIClient)
    client._provider = "Groq"
    client._max_tokens = 8192
    assert client._completion_token_limit() == 4096
