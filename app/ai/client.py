"""Bring-your-own-key AI client. Speaks the OpenAI chat-completions format (used by OpenAI, OpenRouter,
Groq, Together, DeepSeek, Mistral, Gemini's compatibility endpoint, Ollama, LM Studio, vLLM, ...)
and the Anthropic Messages format."""
from __future__ import annotations

import time

import requests

PROVIDERS = {
    # name: (wire, base_url, needs_key)
    "OpenAI-compatible (custom URL)": ("openai", "", True),
    "OpenAI": ("openai", "https://api.openai.com/v1", True),
    "Anthropic": ("anthropic", "https://api.anthropic.com", True),
    "Google Gemini (OpenAI-compatible)": ("openai", "https://generativelanguage.googleapis.com/v1beta/openai", True),
    "OpenRouter": ("openai", "https://openrouter.ai/api/v1", True),
    "Groq": ("openai", "https://api.groq.com/openai/v1", True),
    "DeepSeek": ("openai", "https://api.deepseek.com/v1", True),
    "Mistral": ("openai", "https://api.mistral.ai/v1", True),
    "Together AI": ("openai", "https://api.together.xyz/v1", True),
    "Ollama (local)": ("openai", "http://localhost:11434/v1", False),
    "LM Studio (local)": ("openai", "http://localhost:1234/v1", False),
}


class AIError(Exception):
    pass


class AIClient:
    def __init__(self, base_url: str, api_key: str, model: str, wire: str = "openai", timeout: int = 120):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key, self.model, self.wire, self.timeout = api_key or "", model.strip(), wire, timeout
        if not self.base_url:
            raise AIError("Enter the API base URL.")
        if not self.model:
            raise AIError("Enter a model name.")

    # ------------------------------------------------------------------ http
    def _post(self, url: str, headers: dict, payload: dict) -> dict:
        last = None
        for attempt in range(3):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            except requests.exceptions.RequestException as e:
                last = AIError(f"Could not reach {self.base_url}: {e.__class__.__name__}")
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code in (429, 500, 502, 503, 529):
                last = AIError(f"The service is busy or rate limited (HTTP {r.status_code}).")
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code in (401, 403):
                raise AIError("The API key was rejected (HTTP %d). Check the key and the provider." % r.status_code)
            if r.status_code == 404:
                raise AIError("Not found (HTTP 404). Check the base URL and model name.")
            if r.status_code >= 400:
                raise AIError(f"HTTP {r.status_code}: {r.text[:300]}")
            try:
                return r.json()
            except ValueError:
                raise AIError("The server did not return JSON. Check the base URL.")
        raise last or AIError("Request failed.")

    # ------------------------------------------------------------------ chat
    def chat(self, system: str, user: str, json_mode: bool = True, max_tokens: int = 4096) -> str:
        if self.wire == "anthropic":
            headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
            payload = {"model": self.model, "max_tokens": max_tokens, "temperature": 0, "system": system,
                       "messages": [{"role": "user", "content": user}]}
            data = self._post(self.base_url + "/v1/messages", headers, payload)
            parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
            if not parts:
                raise AIError("Empty reply from the model.")
            return "".join(parts)

        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "temperature": 0, "max_tokens": max_tokens,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        url = self.base_url + "/chat/completions"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            data = self._post(url, headers, payload)
        except AIError as e:
            # some compatible servers reject response_format or max_tokens: retry plainly once
            if json_mode and "HTTP 400" in str(e):
                payload.pop("response_format", None)
                data = self._post(url, headers, payload)
            else:
                raise
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise AIError("Unexpected reply format from the server.")

    def test(self) -> str:
        out = self.chat("Reply with the single word: ok", "ping", json_mode=False, max_tokens=16)
        return out.strip()[:40]
