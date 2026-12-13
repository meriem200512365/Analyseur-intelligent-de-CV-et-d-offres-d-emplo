"""Configuration de l'application (BNF7 : modèles interchangeables par configuration).

Ordre de priorité : valeurs par défaut < data/runtime/config.json (modifiable depuis
la page d'administration) < variables d'environnement.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = Path(os.environ.get("CVA_RUNTIME_DIR", ROOT / "data" / "runtime"))
CONFIG_FILE = RUNTIME_DIR / "config.json"

DEFAULTS: dict = {
    "embeddings": {
        # "auto" : Sentence-Transformers si disponible (et modèle téléchargeable), sinon repli hors ligne.
        # Valeurs possibles : auto | sentence-transformers | hashing
        "backend": "auto",
        # paraphrase-multilingual-MiniLM-L12-v2 | intfloat/multilingual-e5-base | BAAI/bge-m3
        "model": "paraphrase-multilingual-MiniLM-L12-v2",
    },
    "llm": {
        # template : génération déterministe hors ligne (aucune donnée ne sort de la machine)
        # anthropic | openai_compatible (OpenAI, Mistral, Ollama, vLLM...)
        "backend": "template",
        "model": "",
        "base_url": "",
        "api_key_env": "LLM_API_KEY",
        "temperature": 0.2,
        "timeout_s": 20,
        "max_attempts": 2,
    },
    # Section 7.4 du cahier : valeurs de départ, à calibrer sur le corpus annoté.
    "thresholds": {"tau_h": 0.80, "tau_b": 0.55},
    "weights": {
        "required": 0.45,
        "preferred": 0.15,
        "experience": 0.15,
        "education": 0.10,
        "semantic": 0.15,
    },
    "limits": {
        "max_file_mb": 5,
        "min_offer_chars": 120,
        "min_cv_chars": 150,
        "max_text_chars": 60000,
    },
    "privacy": {"purge_after_hours": 24, "anonymize_before_llm": True},
}

_lock = threading.Lock()


def _merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load() -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    try:
        if CONFIG_FILE.exists():
            _merge(cfg, json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass  # fichier illisible : on garde les valeurs par défaut
    env = os.environ
    if env.get("CVA_LLM_BACKEND"):
        cfg["llm"]["backend"] = env["CVA_LLM_BACKEND"]
    if env.get("CVA_LLM_MODEL"):
        cfg["llm"]["model"] = env["CVA_LLM_MODEL"]
    if env.get("CVA_LLM_BASE_URL"):
        cfg["llm"]["base_url"] = env["CVA_LLM_BASE_URL"]
    if env.get("CVA_EMBEDDINGS_BACKEND"):
        cfg["embeddings"]["backend"] = env["CVA_EMBEDDINGS_BACKEND"]
    if env.get("CVA_EMBEDDINGS_MODEL"):
        cfg["embeddings"]["model"] = env["CVA_EMBEDDINGS_MODEL"]
    return cfg


def save_overrides(patch: dict) -> dict:
    """Enregistre une modification venant de l'administration (jamais la clé d'API elle-même)."""
    allowed = {
        "embeddings": {"backend", "model"},
        "llm": {"backend", "model", "base_url", "api_key_env", "temperature", "timeout_s", "max_attempts"},
        "thresholds": {"tau_h", "tau_b"},
        "weights": {"required", "preferred", "experience", "education", "semantic"},
    }
    clean: dict = {}
    for section, keys in allowed.items():
        if isinstance(patch.get(section), dict):
            clean[section] = {k: v for k, v in patch[section].items() if k in keys}
    with _lock:
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        current: dict = {}
        if CONFIG_FILE.exists():
            try:
                current = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            except ValueError:
                current = {}
        _merge(current, clean)
        CONFIG_FILE.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
    return load()
