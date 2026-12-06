#!/usr/bin/env python3
"""Real Gemini backend for the P-007 leak-free backtest harness (P5).

Calls the Gemini REST API (``gemini-3.5-flash-lite``) with stdlib urllib
only -- no LiteLLM, no extra dependency. Implements the same
``LlmBackend.invoke(prompt, attempt=0, raw=False)`` interface as
``backtest.MockLlm`` so ``run_question`` can use it unchanged.

Cost / safety rules (GM decision 2026-12-07 04:51):
  * Free tier only (gemini-3.5-flash-lite: 15 RPM / 500 RPD). The backend
    enforces a minimum 5 s interval between requests (<= 12 RPM) and
    counts calls; it never pays, never asks for billing, never uses
    another model.
  * The API key comes ONLY from the ``GEMINI_API_KEY`` environment
    variable. It is sent as an ``x-goog-api-key`` header (never in a URL,
    never logged, never written to any file). If the variable is absent
    the backend raises immediately -- it never prompts for a key.
  * 429 / 5xx responses are retried at most 3 times with exponential
    backoff (2 s, 4 s, 8 s). A final failure raises ``ValueError``,
    which ``run_question`` turns into a per-question fallback (the
    question is marked, not guessed).
  * No Metaculus contact at all: this module only talks to Google.

Testing: ``tests/test_gemini_backend.py`` runs the backend against a
local stub HTTP server (no real key, no network to Google).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from backtest import LlmBackend

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# Free tier: 15 RPM. 5 s between calls caps us at 12 RPM with margin.
DEFAULT_MIN_INTERVAL_S = 5.0
DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.3
DEFAULT_TOP_P = 0.9
MAX_RETRIES = 3
RETRY_BASE_DELAY_S = 2.0


class GeminiApiError(ValueError):
    """A Gemini call failed after retries (run_question -> fallback)."""


class GeminiBackend(LlmBackend):
    """Gemini REST backend (free tier, rate-limited, key from env only)."""

    def __init__(self, api_key: str | None = None,
                 model: str = DEFAULT_MODEL,
                 min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
                 base_url: str = DEFAULT_BASE_URL,
                 timeout: float = 120.0):
        key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError(
                "GEMINI_API_KEY is not set (read from the environment only; "
                "the backend never prompts for a key and never reads files)")
        self._api_key = key
        self.model = model
        self.min_interval_s = min_interval_s
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.calls_made = 0
        self._last_call_at: float | None = None

    # -- rate limiting -------------------------------------------------
    def _wait_for_slot(self):
        if self._last_call_at is None:
            return
        wait = self.min_interval_s - (time.monotonic() - self._last_call_at)
        if wait > 0:
            time.sleep(wait)

    # -- one HTTP call -------------------------------------------------
    def _generate(self, prompt: str) -> str:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": DEFAULT_TEMPERATURE,
                "topP": DEFAULT_TOP_P,
                "maxOutputTokens": DEFAULT_MAX_OUTPUT_TOKENS,
            },
        }).encode()
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "x-goog-api-key": self._api_key})
        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            self._wait_for_slot()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    self._last_call_at = time.monotonic()
                    self.calls_made += 1
                    payload = json.loads(resp.read().decode())
                return _extract_text(payload)
            except urllib.error.HTTPError as exc:
                self._last_call_at = time.monotonic()
                self.calls_made += 1
                detail = exc.read().decode(errors="replace")[:500]
                last_error = GeminiApiError(
                    f"Gemini HTTP {exc.code}: {detail}")
                if exc.code not in (429, 500, 502, 503, 504) or \
                        attempt == MAX_RETRIES:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._last_call_at = time.monotonic()
                last_error = GeminiApiError(f"Gemini request failed: {exc}")
                if attempt == MAX_RETRIES:
                    raise last_error from exc
            time.sleep(RETRY_BASE_DELAY_S * (2 ** attempt))
        raise last_error  # pragma: no cover - loop always raises first

    def invoke(self, prompt: str, attempt: int = 0, raw: bool = False) -> str:
        # attempt/raw select the prompt upstream (run_question builds it);
        # the backend only generates text. They are accepted for interface
        # compatibility with MockLlm.
        return self._generate(prompt)


def _extract_text(payload: dict) -> str:
    """Pull the model text out of a generateContent response."""
    try:
        candidates = payload["candidates"]
        parts = candidates[0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise GeminiApiError(
            f"unexpected generateContent response shape: {str(payload)[:300]}"
        ) from exc
    if not text:
        raise GeminiApiError("generateContent returned empty text")
    return text
