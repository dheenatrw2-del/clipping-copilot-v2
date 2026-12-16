"""Strict free-only OpenRouter client with zero-paid-fallback enforcement."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from core.config import (
    ConfigError,
    Settings,
    get_openrouter_api_key,
    load_free_model_allowlist,
)


class OpenRouterUnavailable(RuntimeError):
    """Raised when OpenRouter is disabled, rate-limited, or unreachable."""


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw LLM response text."""
    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence_match:
        stripped = fence_match.group(1)
    else:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end != -1 and end > start:
            stripped = stripped[start : end + 1]
    return json.loads(stripped)


class FreeOpenRouterClient:
    """Calls OpenRouter chat completions strictly restricted to approved ':free' models."""

    API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def validate_eligibility(self) -> str:
        """Verify explicit user approval, free-model allowlist, and API key presence."""
        cfg = self.settings.openrouter
        if not cfg.explicitly_approved:
            raise OpenRouterUnavailable("OpenRouter usage is not explicitly approved.")
        if cfg.allow_fallbacks:
            raise ConfigError("allow_fallbacks must be false.")
        if not cfg.selected_free_model.endswith(":free"):
            raise ConfigError("Selected OpenRouter model must end with ':free'.")

        allowlist = load_free_model_allowlist()
        if allowlist and cfg.selected_free_model not in allowlist:
            raise ConfigError(
                f"Model '{cfg.selected_free_model}' is not in openrouter_free_models.json."
            )

        api_key = get_openrouter_api_key(self.settings)
        if not api_key:
            raise OpenRouterUnavailable(
                f"Missing API key in environment variable {cfg.api_key_env}."
            )
        return api_key

    def chat_json(self, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], str]:
        """Send a single JSON-formatted completion request with zero paid fallback."""
        api_key = self.validate_eligibility()
        model = self.settings.openrouter.selected_free_model

        payload = {
            "model": model,
            "temperature": 0.4,
            "provider": {
                "allow_fallbacks": False,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://127.0.0.1",
            "X-Title": "Clipping Copilot V2",
        }

        try:
            with httpx.Client(timeout=self.settings.openrouter.timeout_seconds) as client:
                resp = client.post(self.API_URL, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise OpenRouterUnavailable(f"Network error calling OpenRouter: {exc}") from exc

        if resp.status_code == 429:
            raise OpenRouterUnavailable("OpenRouter free model rate limit (429) hit.")
        if resp.status_code >= 400:
            raise OpenRouterUnavailable(
                f"OpenRouter returned HTTP {resp.status_code}: {resp.text[:300]}"
            )

        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
            parsed = _extract_json_block(content)
        except Exception as exc:
            raise OpenRouterUnavailable(f"Invalid JSON payload from OpenRouter: {exc}") from exc

        return parsed, model
