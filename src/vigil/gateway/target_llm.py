"""Target LLM adapters for the protected gateway (VIGIL).

The gateway forwards *approved* requests to a configurable target model.
Currently implemented: a local **Ollama** server (``provider: ollama``).
With ``provider: none`` (the default) nothing is ever forwarded and the gateway
reports ``no_target_configured`` - it never pretends that a model answered.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from vigil.logging_config import get_logger

logger = get_logger("gateway.target_llm")


class TargetLLMError(Exception):
    """Target model unreachable / returned an error."""


class NoTargetConfigured(TargetLLMError):
    """No target LLM is configured."""


@dataclass
class LLMReply:
    text: str
    model: str
    provider: str
    latency_ms: float
    generated_tokens: int | None = None
    prompt_tokens: int | None = None
    tokens_per_second: float | None = None


class TargetLLM(Protocol):
    provider: str
    model: str

    def available(self) -> bool: ...
    def generate(self, system: str, user: str, max_tokens: int | None = None) -> LLMReply: ...


class NullTarget:
    provider = "none"
    model = ""

    def available(self) -> bool:
        return False

    def generate(self, system: str, user: str, max_tokens: int | None = None) -> LLMReply:
        raise NoTargetConfigured("no target LLM configured (vigil.target_llm.provider = none)")


class OllamaTarget:
    """Minimal client for Ollama's ``/api/chat`` endpoint (non-streaming)."""

    provider = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2",
                 timeout_s: float = 60.0, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self._transport = transport

    def _client(self, timeout: float) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, timeout=timeout, transport=self._transport)

    def available(self) -> bool:
        """True iff the Ollama server answers and the configured model exists."""
        try:
            with self._client(min(self.timeout_s, 3.0)) as c:
                r = c.get("/api/tags")
                r.raise_for_status()
                names = {m.get("name", "") for m in r.json().get("models", [])}
        except Exception:  # noqa: BLE001 - any failure means "not available"
            return False
        base = self.model.split(":")[0]
        return any(n == self.model or n.split(":")[0] == base for n in names)

    def generate(self, system: str, user: str, max_tokens: int | None = None) -> LLMReply:
        payload: dict = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if max_tokens is not None and max_tokens > 0:
            payload["options"] = {"num_predict": int(max_tokens)}
        t0 = time.monotonic()
        try:
            with self._client(self.timeout_s) as c:
                r = c.post("/api/chat", json=payload)
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as exc:
            raise TargetLLMError(f"Ollama request failed: {exc}") from exc
        except ValueError as exc:
            raise TargetLLMError(f"Ollama returned invalid JSON: {exc}") from exc
        text = (data.get("message") or {}).get("content")
        if not isinstance(text, str):
            raise TargetLLMError("Ollama response missing message.content")
        eval_count = data.get("eval_count")
        prompt_eval_count = data.get("prompt_eval_count")
        eval_duration_ns = data.get("eval_duration")
        gen_tokens = int(eval_count) if isinstance(eval_count, (int, float)) else None
        prm_tokens = int(prompt_eval_count) if isinstance(prompt_eval_count, (int, float)) else None
        tps = (
            round(float(gen_tokens) / (float(eval_duration_ns) / 1e9), 2)
            if gen_tokens is not None and isinstance(eval_duration_ns, (int, float)) and eval_duration_ns > 0
            else None
        )
        return LLMReply(
            text=text,
            model=self.model,
            provider=self.provider,
            latency_ms=(time.monotonic() - t0) * 1000.0,
            generated_tokens=gen_tokens,
            prompt_tokens=prm_tokens,
            tokens_per_second=tps,
        )


def build_target(cfg=None) -> TargetLLM:
    """Create the configured target (``vigil.target_llm`` in config.yaml)."""
    if cfg is None:
        return NullTarget()
    provider = str(cfg.get("vigil", "target_llm", "provider", default="none")).lower()
    if provider == "ollama":
        return OllamaTarget(
            base_url=str(cfg.get("vigil", "target_llm", "base_url", default="http://localhost:11434")),
            model=str(cfg.get("vigil", "target_llm", "model", default="llama3.2")),
            timeout_s=float(cfg.get("vigil", "target_llm", "timeout_s", default=60)),
        )
    if provider not in ("none", ""):
        logger.warning("Unknown target_llm provider '%s'; no target configured", provider)
    return NullTarget()
