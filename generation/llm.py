"""Local LLM interface using Ollama (Qwen3 1.7B)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import ollama

from backend.config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when Ollama LLM connection or generation fails."""


@dataclass(frozen=True)
class LLMResponse:
    """Container for LLM generation output and timing."""

    content: str
    model: str
    elapsed_seconds: float
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class OllamaLLM:
    """Wrapper around Ollama's chat API with hardware-safe defaults."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model = self.settings.ollama_llm_model
        self._client = ollama.Client(
            host=self.settings.ollama_base_url,
            timeout=self.settings.llm_request_timeout,
        )

    def list_available_models(self) -> list[str]:
        """Return the names of models currently available in local Ollama."""
        try:
            response = self._client.list()
            models = response.get("models", [])
            names: list[str] = []
            for item in models:
                name = getattr(item, "model", None) or (
                    item.get("model") if isinstance(item, dict) else None
                )
                if name:
                    names.append(str(name))
            return names
        except Exception as exc:
            raise LLMError(f"Failed to connect to Ollama: {exc}") from exc

    def verify_model(self, model_name: str | None = None) -> bool:
        """Check whether the target model is installed in Ollama."""
        target = model_name or self.model
        available = self.list_available_models()
        return any(
            m == target or m.startswith(f"{target}:") for m in available
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
    ) -> LLMResponse:
        """Generate a response from the local LLM."""
        if not prompt.strip():
            raise LLMError("Prompt must not be empty.")

        messages: list[dict[str, str]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        options = {
            "temperature": (
                self.settings.llm_temperature if temperature is None else temperature
            ),
            "num_ctx": (
                self.settings.llm_context_window if num_ctx is None else num_ctx
            ),
        }

        start = time.perf_counter()
        try:
            response = self._client.chat(
                model=self.model,
                messages=messages,
                options=options,
                think=False,
            )
        except Exception as exc:
            raise LLMError(f"Generation failed for '{self.model}': {exc}") from exc

        elapsed = time.perf_counter() - start
        message = response.get("message", {})
        content = (
            getattr(message, "content", None)
            or (message.get("content") if isinstance(message, dict) else "")
            or ""
        )

        return LLMResponse(
            content=content.strip(),
            model=self.model,
            elapsed_seconds=elapsed,
            prompt_eval_count=response.get("prompt_eval_count"),
            eval_count=response.get("eval_count"),
        )
