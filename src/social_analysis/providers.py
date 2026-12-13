"""Explicit provider adapters for Gemini and Groq's OpenAI-compatible API."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod


class ProviderError(RuntimeError):
    """A provider call failed or exhausted its bounded retry attempts."""


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def _request(self, prompt: str) -> str:
        """Return the raw text response from the configured model."""

    def generate(self, prompt: str, retries: int = 3) -> str:
        """Retry transient quota/server failures, then surface the error."""
        for attempt in range(retries):
            try:
                return self._request(prompt)
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                status_code = status_code or getattr(exc, "code", None)
                response = getattr(exc, "response", None)
                status_code = status_code or getattr(response, "status_code", None)
                retryable = status_code in {429, 500, 502, 503, 504}
                if not retryable or attempt == retries - 1:
                    if retryable:
                        raise ProviderError(
                            f"{self.name} returned HTTP {status_code} after {retries} attempts. "
                            "Wait for quota to reset, reduce --batch-size, or explicitly select "
                            "another configured provider."
                        ) from exc
                    raise ProviderError(
                        f"{self.name} request failed for model {self.model}: {exc}"
                    ) from exc
                time.sleep(2**attempt)
        raise AssertionError("unreachable")


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY in the environment or .env file.")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "Gemini SDK is missing. Install project dependencies with `pip install -e .`."
            ) from exc
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self._client = genai.Client(api_key=api_key)
        self._types = types

    def _request(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self._types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0,
            ),
        )
        if not response.text:
            raise ProviderError("Gemini returned an empty response.")
        return response.text


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self) -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Set GROQ_API_KEY in the environment or .env file.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI-compatible SDK is missing. Install project dependencies with "
                "`pip install -e .`."
            ) from exc
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self._client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

    def _request(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if not content:
            raise ProviderError("Groq returned an empty response.")
        return content


def create_provider(name: str) -> LLMProvider:
    """Create exactly the requested provider; never switch providers implicitly."""
    providers: dict[str, type[LLMProvider]] = {
        "gemini": GeminiProvider,
        "groq": GroqProvider,
    }
    try:
        provider_class = providers[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported provider {name!r}; choose gemini or groq.") from exc
    return provider_class()
