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
    # Minimum seconds between the START of consecutive API requests (client-side RPM
    # limiter). Set from --min-interval / LLM_MIN_INTERVAL; 6s is about 10 requests/minute.
    min_interval: float = 6.0
    # Base wait after an HTTP 429/5xx; doubles each attempt (15s, 30s, 60s, ...).
    backoff_base: float = 15.0
    _last_request: float | None = None

    @abstractmethod
    def _request(self, prompt: str) -> str:
        """Return the raw text response from the configured model."""

    def _throttle(self) -> None:
        if self._last_request is not None and self.min_interval > 0:
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                print(f"Waiting {wait:.1f}s to respect the request-rate limit...", flush=True)
                time.sleep(wait)
        self._last_request = time.monotonic()

    def generate(self, prompt: str, retries: int = 5) -> str:
        """Throttle every request; retry quota/server failures with exponential backoff."""
        for attempt in range(retries):
            self._throttle()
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
                            "Wait for quota to reset, increase --min-interval, reduce "
                            "--batch-size, or explicitly select another configured provider; "
                            "then rerun with --resume."
                        ) from exc
                    raise ProviderError(
                        f"{self.name} request failed for model {self.model}: {exc}"
                    ) from exc
                delay = self.backoff_base * 2**attempt
                print(f"{self.name} HTTP {status_code}; retrying in {delay:.0f}s "
                      f"(attempt {attempt + 2}/{retries})...", flush=True)
                time.sleep(delay)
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
