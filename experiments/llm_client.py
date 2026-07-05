from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import requests


def _is_local_ollama_url(url: str) -> bool:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return host in {"localhost", "127.0.0.1", "::1"}


@dataclass(slots=True)
class LLMResponse:
    text: str
    elapsed_sec: float
    model: str


class LLMClient:
    """Defensive local-only Ollama client.

    The suite must be able to finish even when a local model is slow or returns
    non-JSON text. Therefore JSON calls return caller-supplied fallbacks on
    timeout/parse failure instead of crashing the full run.
    """

    def __init__(self, model: Optional[str] = None, url: Optional[str] = None, timeout: Optional[int] = None):
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen25-coder-14b-local:latest")
        self.url = (url or os.environ.get("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = int(timeout if timeout is not None else os.environ.get("ECP_OLLAMA_TIMEOUT", "75"))
        self.num_predict = int(os.environ.get("ECP_NUM_PREDICT", "96"))
        self.num_ctx = int(os.environ.get("ECP_NUM_CTX", "2048"))
        if not _is_local_ollama_url(self.url) and os.environ.get("ALLOW_REMOTE_OLLAMA", "0") != "1":
            raise ValueError(
                f"Refusing non-local Ollama URL: {self.url}. "
                "Set ALLOW_REMOTE_OLLAMA=1 only if this is intentional."
            )

    def generate_response(
        self,
        prompt: str,
        temperature: float = 0.3,
        max_retries: int = 1,
        json_mode: bool = False,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"

        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            started = time.perf_counter()
            try:
                resp = requests.post(f"{self.url}/api/generate", json=payload, timeout=self.timeout)
                resp.raise_for_status()
                elapsed = time.perf_counter() - started
                text = resp.json().get("response", "")
                return LLMResponse(text=str(text).strip(), elapsed_sec=elapsed, model=self.model)
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(0.75 * (attempt + 1))
        raise RuntimeError(
            f"Ollama generate failed after {max_retries + 1} attempts "
            f"(model={self.model}, url={self.url}, timeout={self.timeout}, num_predict={self.num_predict}): {last_err}"
        )

    def generate(self, prompt: str, temperature: float = 0.3, max_retries: int = 1, fallback: str = "") -> str:
        try:
            return self.generate_response(prompt, temperature=temperature, max_retries=max_retries).text
        except Exception as e:  # noqa: BLE001
            print(f"[llm_client] generation fallback used: {type(e).__name__}: {e}")
            return fallback

    @staticmethod
    def _extract_json_object(raw: str) -> dict[str, Any] | None:
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        if not cleaned:
            return None
        try:
            data = json.loads(cleaned)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            pass
        start = cleaned.find("{")
        if start < 0:
            return None
        depth = 0
        in_str = False
        escape = False
        for i, ch in enumerate(cleaned[start:], start=start):
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : i + 1]
                    try:
                        data = json.loads(candidate)
                        return data if isinstance(data, dict) else None
                    except json.JSONDecodeError:
                        return None
        return None

    def generate_json(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_retries: int = 1,
        fallback: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        strict_prompt = (
            prompt
            + "\nReturn exactly one valid JSON object only. No markdown. No explanation."
        )
        fallback = {} if fallback is None else fallback
        for _ in range(max_retries + 1):
            try:
                raw = self.generate_response(strict_prompt, temperature=temperature, max_retries=0, json_mode=True).text
                parsed = self._extract_json_object(raw)
                if parsed is not None:
                    return parsed
            except Exception as e:  # noqa: BLE001
                print(f"[llm_client] JSON-mode fallback used: {type(e).__name__}: {e}")
                break
        try:
            raw = self.generate(strict_prompt, temperature=temperature, max_retries=0, fallback="")
            parsed = self._extract_json_object(raw)
            if parsed is not None:
                return parsed
        except Exception:
            pass
        return dict(fallback)


def check_connection(client: Optional[LLMClient] = None) -> bool:
    client = client or LLMClient()
    try:
        r = requests.get(f"{client.url}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]
        print(f"[llm_client] Ollama OK. models={models}")
        if client.model not in models:
            print(f"[llm_client] WARNING: OLLAMA_MODEL='{client.model}' not found in ollama list.")
        print(f"[llm_client] timeout={client.timeout}s num_predict={client.num_predict} num_ctx={client.num_ctx}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[llm_client] Ollama connection failed: {e}")
        return False


if __name__ == "__main__":
    check_connection()
