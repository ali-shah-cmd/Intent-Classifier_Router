# ================================================================================================
# WHAT THIS FILE DOES
#   Talks to other language models (the teacher in Ollama now; a cloud model or judge later).
#   - ChatClient: works with any OpenAI-style server (Ollama at http://localhost:11434/v1, LM Studio,
#     OpenAI, OpenRouter, ...). chat() sends the conversation and returns the reply text; if the
#     server is busy or briefly fails it waits and retries with growing waits.
#   - extract_json_object(): finds the {...} answer inside a chatty reply or ```json block.
#   - coerce_probability(): turns 1, true, "yes", 0.7, "70%" or 85 into a probability; nonsense
#     becomes "unknown" (ignored) instead of a guess.
# USED FOR: scripts/teacher_label.py, teacher_label_v2.py (labels) and outcome_label.py (local_ok).
# NEEDS: standard library only.
# ================================================================================================
"""Minimal OpenAI-compatible chat client (standard library only).

Works with any server that implements POST {base_url}/chat/completions:
LM Studio (http://localhost:1234/v1), Ollama (http://localhost:11434/v1),
vLLM, llama.cpp server, OpenAI, OpenRouter, etc.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


# ---- class ChatClient ----------------------------------------------------------------------------
# What it does: A small client for any OpenAI-style chat server (Ollama, LM Studio, OpenAI): sends
#               messages and returns the reply text.
# Used by: outcome_label.py, teacher_label.py, teacher_label_v2.py; tests: test_llm_and_labeling.py
class ChatClient:
    # Stores the server address, model name, API key and settings (temperature, max tokens, timeout,
    # retries).
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 temperature: float | None = 0.0, max_tokens: int | None = 512,
                 timeout: float = 120.0, max_retries: int = 4):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    # Builds the request body (model, messages, temperature, max tokens).
    def _payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        return payload

    # Sends one HTTP request to /chat/completions and returns the JSON answer.
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # Sends the messages, retries with growing waits on network errors or busy servers, and returns
    # the reply text.
    def chat(self, messages: list[dict[str, str]]) -> str:
        payload = self._payload(messages)
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                body = self._post(payload)
                content = body["choices"][0]["message"].get("content")
                return content or ""
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_STATUS or attempt == self.max_retries:
                    detail = e.read().decode("utf-8", "replace")[:500]
                    raise RuntimeError(f"HTTP {e.code} from {self.url}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.max_retries:
                    raise RuntimeError(f"cannot reach {self.url}: {e}") from e
            time.sleep(delay + random.uniform(0, delay / 2))
            delay = min(delay * 2, 60.0)
        raise AssertionError("unreachable")


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


# ---- extract_json_object() -----------------------------------------------------------------------
# What it does: Finds the first {...} JSON object in a model's reply, even inside ```json fences or
#               extra chatter.
# Used by: outcome_label.py, teacher_label.py; tests: test_llm_and_labeling.py
def extract_json_object(text: str) -> dict[str, Any] | None:
    """Find the first JSON object in a model reply (handles ```json fences and chatter)."""
    if not text:
        return None
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for cand in candidates:
        for start in [i for i, ch in enumerate(cand) if ch == "{"]:
            try:
                obj, _ = decoder.raw_decode(cand[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


# ---- coerce_probability() ------------------------------------------------------------------------
# What it does: Turns answers like 1, 'true', '0.7' or '70%' into a probability between 0 and 1.
# Used by: outcome_label.py, teacher_label.py; tests: test_llm_and_labeling.py
def coerce_probability(value: Any) -> float | None:
    """Accept 0/1, true/false, 0.0-1.0, "0.7", or percentages like 70 / "70%"."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"yes", "true"}:
            return 1.0
        if v in {"no", "false"}:
            return 0.0
        v = v.rstrip("%")
        try:
            value = float(v)
        except ValueError:
            return None
    if isinstance(value, (int, float)):
        x = float(value)
        if x != x:
            return None
        if 1.0 < x <= 100.0:
            x /= 100.0
        if 0.0 <= x <= 1.0:
            return x
    return None
