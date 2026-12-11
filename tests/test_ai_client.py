"""Tests for OpenAI-compatible provider selection in the AI client."""

from src.ai.client import AIClient


def test_recognizes_groq_endpoint():
    assert AIClient._provider_name("https://api.groq.com/openai/v1") == "Groq"


def test_recognizes_known_compatible_endpoints():
    assert AIClient._provider_name("http://localhost:11434/v1") == "Ollama"
    assert AIClient._provider_name("https://openrouter.ai/api/v1") == "OpenRouter"


def test_defaults_to_openai_for_no_base_url():
    assert AIClient._provider_name("") == "OpenAI"


def test_groq_json_requests_hide_reasoning_content():
    client = AIClient.__new__(AIClient)
    client._provider = "Groq"
    client._model = "openai/gpt-oss-20b"
    assert client._completion_options() == {"extra_body": {"include_reasoning": False}}


def test_other_provider_json_requests_have_no_extra_options():
    client = AIClient.__new__(AIClient)
    client._provider = "OpenAI"
    assert client._completion_options() == {}


def test_groq_qwen_json_requests_hide_reasoning_with_groq_format():
    client = AIClient.__new__(AIClient)
    client._provider = "Groq"
    client._model = "openai/gpt-oss-20b"
    assert client._completion_options("qwen/qwen3.8-27b") == {
        "extra_body": {"reasoning_format": "hidden"}
    }


def test_groq_completion_tokens_are_capped_for_free_tier():
    client = AIClient.__new__(AIClient)
    client._provider = "Groq"
    client._max_tokens = 8192
    assert client._completion_token_limit() == 4096


class _GroqJsonModeError(Exception):
    status_code = 400

    def __str__(self):
        return "failed to validate JSON; see failed_generation for more details"


def test_recognizes_groq_json_mode_failure():
    client = AIClient.__new__(AIClient)
    client._provider = "Groq"
    assert client._is_groq_json_mode_failure(_GroqJsonModeError())


def test_does_not_apply_groq_fallback_to_other_errors():
    client = AIClient.__new__(AIClient)
    client._provider = "OpenAI"
    assert not client._is_groq_json_mode_failure(_GroqJsonModeError())
