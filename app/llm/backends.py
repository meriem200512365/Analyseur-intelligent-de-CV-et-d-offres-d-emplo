"""Backends LLM interchangeables par configuration (BNF7).

  template           : pas de LLM, recommandations déterministes (repli et mode hors ligne) ;
  anthropic          : API Messages d'Anthropic (clé dans la variable d'environnement indiquée par `api_key_env`) ;
  openai_compatible  : toute API compatible OpenAI /chat/completions : OpenAI, Mistral, Ollama (modèle local),
                       vLLM, LM Studio... (`base_url` + `model`).

La clé d'API n'est jamais écrite dans la configuration ni dans les journaux.
"""
from __future__ import annotations

import os
from typing import Protocol

import httpx


class LLMError(RuntimeError):
    """Modèle indisponible (réseau, clé absente, erreur de l'API, délai dépassé)."""


class LLMBackend(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicBackend:
    def __init__(self, cfg: dict, transport: httpx.BaseTransport | None = None):
        self.model = cfg.get("model") or "claude-haiku-5-5"
        self.base = (cfg.get("base_url") or "https://api.anthropic.com").rstrip("/")
        self.key = os.environ.get(cfg.get("api_key_env") or "LLM_API_KEY", "")
        self.temperature = float(cfg.get("temperature", 0.2))
        self.timeout = float(cfg.get("timeout_s", 20))
        self.transport = transport
        self.name = f"anthropic:{self.model}"

    def complete(self, system: str, user: str) -> str:
        if not self.key:
            raise LLMError("Clé d'API absente (variable d'environnement non définie).")
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                r = client.post(
                    f"{self.base}/v1/messages",
                    headers={"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                    json={
                        "model": self.model,
                        "max_tokens": 1500,
                        "temperature": self.temperature,
                        "system": system,
                        "messages": [{"role": "user", "content": user}],
                    },
                )
            r.raise_for_status()
            blocks = r.json().get("content", [])
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        except httpx.HTTPError as exc:
            raise LLMError(f"Appel au modèle impossible : {type(exc).__name__}") from exc
        except (ValueError, KeyError) as exc:
            raise LLMError("Réponse du modèle illisible.") from exc


class OpenAICompatibleBackend:
    def __init__(self, cfg: dict, transport: httpx.BaseTransport | None = None):
        self.model = cfg.get("model") or ""
        self.base = (cfg.get("base_url") or "http://localhost:11434/v1").rstrip("/")  # Ollama par défaut
        self.key = os.environ.get(cfg.get("api_key_env") or "LLM_API_KEY", "")
        self.temperature = float(cfg.get("temperature", 0.2))
        self.timeout = float(cfg.get("timeout_s", 20))
        self.transport = transport
        self.name = f"openai_compatible:{self.model}"

    def complete(self, system: str, user: str) -> str:
        if not self.model:
            raise LLMError("Aucun modèle configuré (champ « model »).")
        headers = {"content-type": "application/json"}
        if self.key:
            headers["authorization"] = f"Bearer {self.key}"
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                r = client.post(
                    f"{self.base}/chat/completions",
                    headers=headers,
                    json={
                        "model": self.model,
                        "temperature": self.temperature,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    },
                )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except httpx.HTTPError as exc:
            raise LLMError(f"Appel au modèle impossible : {type(exc).__name__}") from exc
        except (ValueError, KeyError, IndexError) as exc:
            raise LLMError("Réponse du modèle illisible.") from exc


def get_backend(cfg: dict, transport: httpx.BaseTransport | None = None) -> LLMBackend | None:
    """None = mode « template » (aucun appel externe)."""
    kind = (cfg.get("backend") or "template").lower()
    if kind == "template":
        return None
    if kind == "anthropic":
        return AnthropicBackend(cfg, transport)
    if kind in ("openai_compatible", "openai", "ollama", "mistral"):
        return OpenAICompatibleBackend(cfg, transport)
    raise LLMError(f"Backend LLM inconnu : {kind}")
