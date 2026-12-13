"""T7 — Similarité sémantique.

Deux backends interchangeables par configuration (BNF7) :
  * SentenceTransformerEmbedder : paraphrase-multilingual-MiniLM-L12-v2, multilingual-e5-base, BGE-M3 ;
  * HashingEmbedder : repli hors ligne, sans téléchargement. Il combine des n-grammes de caractères et les
    « familles » de la taxonomie (PostgreSQL ~ MySQL). Il est moins bon qu'un vrai modèle multilingue :
    il ne rapproche pas « apprentissage automatique » de « machine learning » (c'est le rôle de T6, la
    normalisation par alias, qui s'exécute avant) et il ne comprend pas le sens d'une phrase.
"""
from __future__ import annotations

import logging
import math
import re
import zlib
from typing import Protocol

import numpy as np

from .taxonomy import fold, get_taxonomy

log = logging.getLogger("cva.embeddings")

_STOP = {
    "le", "la", "les", "des", "du", "de", "un", "une", "et", "en", "pour", "avec", "dans", "sur", "par", "au", "aux",
    "the", "and", "of", "to", "in", "for", "with", "on", "at", "by", "is", "are", "you", "we", "our", "your", "a", "an",
    "que", "qui", "est", "sont", "vous", "nous", "ou", "or", "as", "be", "will", "have", "has", "this", "that",
}


class Embedder(Protocol):
    name: str
    sem_lo: float
    sem_hi: float

    def skill_similarity(self, cv_skills: list[str], offer_skills: list[str]) -> np.ndarray: ...
    def doc_similarity(self, cv_text: str, offer_text: str) -> float: ...


def _hash(s: str, mod: int) -> int:
    return zlib.crc32(s.encode("utf-8")) % mod


# --------------------------------------------------------------------------- repli hors ligne
class HashingEmbedder:
    name = "hashing (repli hors ligne)"
    # étalonnage du facteur « sémantique global » : cosinus lexical typique d'un CV proche / éloigné de l'offre
    sem_lo, sem_hi = 0.05, 0.40
    LEXICAL_CAP = 0.75          # une ressemblance purement lexicale ne suffit jamais à dire « acquise »
    FAMILY_SIM = 0.65           # même famille de la taxonomie : « proche »
    DIM = 1024

    def _ngrams(self, text: str) -> np.ndarray:
        v = np.zeros(self.DIM, dtype=np.float32)
        f = " " + fold(text).strip() + " "
        for n in (3, 4, 5):
            for i in range(len(f) - n + 1):
                v[_hash(f[i : i + n], self.DIM)] += 1.0
        v = np.sqrt(v)
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def skill_similarity(self, cv_skills: list[str], offer_skills: list[str]) -> np.ndarray:
        """Matrice (len(offer_skills), len(cv_skills)) de similarités."""
        tax = get_taxonomy()
        A = np.array([self._ngrams(s) for s in offer_skills]) if offer_skills else np.zeros((0, self.DIM))
        B = np.array([self._ngrams(s) for s in cv_skills]) if cv_skills else np.zeros((0, self.DIM))
        sim = np.minimum(A @ B.T, self.LEXICAL_CAP) if len(A) and len(B) else np.zeros((len(A), len(B)))
        for i, o in enumerate(offer_skills):
            fo = set(tax.families_of(o))
            for j, c in enumerate(cv_skills):
                if o == c:
                    sim[i, j] = 1.0
                elif fo & set(tax.families_of(c)):
                    sim[i, j] = max(sim[i, j], self.FAMILY_SIM)
        return sim

    @staticmethod
    def _bow(text: str) -> dict[str, float]:
        toks = [t for t in re.findall(r"[a-z0-9+#.]{3,}", fold(text)) if t not in _STOP]
        out: dict[str, float] = {}
        for t in toks:
            out[t] = out.get(t, 0.0) + 1.0
        return {t: 1.0 + math.log(c) for t, c in out.items()}

    def doc_similarity(self, cv_text: str, offer_text: str) -> float:
        a, b = self._bow(cv_text), self._bow(offer_text)
        if not a or not b:
            return 0.0
        dot = sum(w * b.get(t, 0.0) for t, w in a.items())
        na = math.sqrt(sum(w * w for w in a.values()))
        nb = math.sqrt(sum(w * w for w in b.values()))
        return dot / (na * nb) if na and nb else 0.0


# ------------------------------------------------------------------ Sentence-Transformers
class SentenceTransformerEmbedder:
    sem_lo, sem_hi = 0.25, 0.75

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # import tardif : dépendance facultative

        self.model_name = model_name
        self.name = f"sentence-transformers : {model_name}"
        self.model = SentenceTransformer(model_name)
        self._e5 = "e5" in model_name.lower()
        self._cache: dict[tuple[str, str], np.ndarray] = {}   # les embeddings de la taxonomie sont calculés une fois

    def _encode(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = ("query: " if kind == "query" else "passage: ") if self._e5 else ""
        missing = [t for t in dict.fromkeys(texts) if (kind, t) not in self._cache]
        if missing:
            vecs = self.model.encode([prefix + t for t in missing], normalize_embeddings=True, show_progress_bar=False)
            for t, v in zip(missing, vecs):
                self._cache[(kind, t)] = np.asarray(v, dtype=np.float32)
        return np.array([self._cache[(kind, t)] for t in texts])

    def skill_similarity(self, cv_skills: list[str], offer_skills: list[str]) -> np.ndarray:
        if not cv_skills or not offer_skills:
            return np.zeros((len(offer_skills), len(cv_skills)))
        sim = self._encode(offer_skills, "query") @ self._encode(cv_skills, "passage").T
        for i, o in enumerate(offer_skills):
            for j, c in enumerate(cv_skills):
                if o == c:
                    sim[i, j] = 1.0
        return np.clip(sim, 0.0, 1.0)

    def nearest(self, raw: str, names: list[str], threshold: float = 0.85) -> tuple[str, float] | None:
        """T6 : plus proche voisin d'une compétence brute parmi les compétences canoniques (embeddings en cache)."""
        sims = (self._encode([raw], "query") @ self._encode(names, "passage").T)[0]
        j = int(sims.argmax())
        return (names[j], float(sims[j])) if sims[j] >= threshold else None

    def doc_similarity(self, cv_text: str, offer_text: str) -> float:
        a = self._encode([cv_text[:2000]], "passage")[0]
        b = self._encode([offer_text[:2000]], "query")[0]
        return float(a @ b)


# ------------------------------------------------------------------------------ fabrique
_cache: dict[tuple[str, str], Embedder] = {}
LAST_FALLBACK_REASON: str | None = None


def get_embedder(cfg: dict) -> Embedder:
    """Choisit le backend selon la configuration ; en mode « auto », se replie hors ligne en cas d'échec."""
    global LAST_FALLBACK_REASON
    backend = cfg.get("backend", "auto")
    model = cfg.get("model", "paraphrase-multilingual-MiniLM-L12-v2")
    key = (backend, model)
    if key in _cache:
        return _cache[key]
    emb: Embedder
    if backend == "hashing":
        emb = HashingEmbedder()
    else:
        try:
            emb = SentenceTransformerEmbedder(model)
            LAST_FALLBACK_REASON = None
        except Exception as exc:  # paquet absent, modèle non téléchargeable, mémoire insuffisante...
            if backend == "sentence-transformers":
                raise RuntimeError(f"Modèle d'embeddings indisponible : {exc}") from exc
            LAST_FALLBACK_REASON = f"{type(exc).__name__}: {exc}"[:200]
            log.warning("Sentence-Transformers indisponible (%s) : repli sur le backend hors ligne.", LAST_FALLBACK_REASON)
            emb = HashingEmbedder()
    _cache[key] = emb
    return emb
