"""OpenAI API client wrapper for circuit generation."""

from __future__ import annotations

import json

from openai import OpenAI
from pydantic import ValidationError

from src.ai.prompts import build_messages
from src.ai.schemas import CircuitSpec
from src.config import get_settings
from src.utils.logger import get_logger

log = get_logger("ai.client")


class AIClientError(Exception):
    """Raised when the AI client encounters an unrecoverable error."""


class AIClient:
    """Synchronous OpenAI wrapper that returns validated CircuitSpec objects."""

    _GROQ_JSON_FALLBACK_MODEL = "qwen/qwen3.8-27b"
    _GROQ_MAX_COMPLETION_TOKENS = 4096

    def __init__(self, api_key: str | None = None, model: str | None = None):
        settings = get_settings()
        self._api_key = api_key or settings.openai_api_key
        self._model = model or settings.openai_model
        self._max_tokens = settings.openai_max_tokens
        self._temperature = settings.openai_temperature
        self.last_usage: dict[str, int | str] = {}

        base_url = settings.openai_base_url.strip()
        self._provider = self._provider_name(base_url)

        if not self._api_key:
            raise AIClientError(
                f"{self._provider} API key is not configured. "
                "Set OPENAI_API_KEY in your .env file or application settings."
            )

        self._client = OpenAI(
            api_key=self._api_key,
            base_url=base_url or None,
            timeout=60.0,
            max_retries=2,
        )

    @staticmethod
    def _provider_name(base_url: str) -> str:
        """Return a friendly provider name for known OpenAI-compatible URLs."""
        url = base_url.lower()
        if "api.groq.com" in url:
            return "Groq"
        if "openrouter.ai" in url:
            return "OpenRouter"
        if "localhost:11434" in url:
            return "Ollama"
        if "api.deepseek.com" in url:
            return "DeepSeek"
        return "OpenAI" if not url else "Configured provider"

    def _completion_options(self, model: str | None = None) -> dict[str, object]:
        """Return provider-specific options for a JSON circuit request.

        Groq GPT-OSS models emit reasoning separately. Excluding it keeps the
        message content limited to the JSON object this application parses.
        """
        if self._provider == "Groq":
            selected_model = model or self._model
            if selected_model.startswith("qwen/"):
                return {"extra_body": {"reasoning_format": "hidden"}}
            return {"extra_body": {"include_reasoning": False}}
        return {}

    def _completion_token_limit(self) -> int:
        """Keep Groq free-tier requests below its small TPM limit."""
        if self._provider == "Groq":
            return min(self._max_tokens, self._GROQ_MAX_COMPLETION_TOKENS)
        return self._max_tokens

    def _create_completion(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
        model: str | None = None,
    ):
        """Create a chat completion, optionally asking the provider to enforce JSON."""
        selected_model = model or self._model
        options: dict[str, object] = {
            "model": selected_model,
            "messages": messages,
            "max_tokens": self._completion_token_limit(),
            "temperature": self._temperature,
            **self._completion_options(selected_model),
        }
        if json_mode:
            options["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(**options)
        usage = getattr(response, "usage", None)
        self.last_usage = {
            "model": selected_model,
            "completion_limit": self._completion_token_limit(),
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }
        return response

    def _is_groq_json_mode_failure(self, exc: Exception) -> bool:
        """Whether Groq rejected its own server-side JSON generation attempt."""
        return (
            self._provider == "Groq"
            and getattr(exc, "status_code", None) == 400
            and ("failed_generation" in str(exc) or "failed to validate JSON" in str(exc))
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_circuit(self, description: str) -> CircuitSpec:
        """Send a natural-language description and return a validated CircuitSpec.

        Raises AIClientError on API or validation failures.
        """
        if not description or not description.strip():
            raise AIClientError("Circuit description cannot be empty.")

        # Groq's free tier has an 8k TPM limit. Its optional few-shot examples
        # push even simple requests over that limit, so use the strict system
        # prompt alone and retain local schema validation.
        messages = build_messages(
            description.strip(),
            include_examples=self._provider != "Groq",
            compact_contract=self._provider == "Groq",
        )
        log.info("Generating circuit for: %s", description[:120])

        try:
            response = self._create_completion(messages, json_mode=True)
        except Exception as exc:
            if self._is_groq_json_mode_failure(exc):
                log.warning(
                    "Groq rejected JSON mode for %s; retrying with %s.",
                    self._model,
                    self._GROQ_JSON_FALLBACK_MODEL,
                )
                try:
                    response = self._create_completion(
                        messages,
                        json_mode=True,
                        model=self._GROQ_JSON_FALLBACK_MODEL,
                    )
                except Exception as retry_exc:
                    log.error("Groq API retry failed: %s", retry_exc)
                    raise AIClientError(f"Groq API request failed: {retry_exc}") from retry_exc
            else:
                log.error("%s API error: %s", self._provider, exc)
                status_code = getattr(exc, "status_code", None)
                if status_code == 429:
                    raise AIClientError(
                        f"{self._provider} rejected the request because its usage limit or "
                        "credit balance was reached. Check that provider's account limits, "
                        "then retry."
                    ) from exc
                raise AIClientError(f"{self._provider} API request failed: {exc}") from exc

        raw = response.choices[0].message.content
        if not raw:
            raise AIClientError("AI returned an empty response.")

        log.debug("Raw AI response length: %d chars", len(raw))
        return self._parse_response(raw)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _parse_response(self, raw: str) -> CircuitSpec:
        """Parse raw JSON string into a validated CircuitSpec."""
        # Strip potential markdown fences
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            # Remove first and last ``` lines
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            log.error("Failed to parse AI JSON: %s", exc)
            raise AIClientError(f"AI response is not valid JSON: {exc}") from exc

        try:
            spec = CircuitSpec.model_validate(data)
        except ValidationError as exc:
            log.error("Circuit spec validation failed: %s", exc)
            raise AIClientError(
                f"AI response does not match expected schema:\n{exc}"
            ) from exc

        log.info(
            "Circuit parsed: %s — %d components, %d nets",
            spec.name,
            spec.component_count,
            spec.net_count,
        )
        return spec
