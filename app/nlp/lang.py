"""T1 — Détection de la langue (français / anglais).

Méthode : lingua-py ou fastText (lid.176) s'ils sont installés, sinon repli par comptage de mots vides.
Le repli est suffisant pour distinguer le français de l'anglais sur un CV ou une offre.
"""
from __future__ import annotations

import re

_FR = {
    "le", "la", "les", "des", "du", "de", "et", "en", "un", "une", "pour", "avec", "dans", "sur", "par",
    "au", "aux", "est", "sont", "vous", "nous", "notre", "votre", "ans", "entreprise", "poste", "expérience",
    "compétences", "formation", "à", "que", "qui", "ce", "cette", "ses", "son", "sa", "ou", "où", "être",
    "ainsi", "plus", "chez", "profil", "recherché", "recherchons", "maîtrise", "développement", "stage",
}
_EN = {
    "the", "and", "of", "to", "in", "for", "with", "on", "at", "by", "is", "are", "you", "we", "our", "your",
    "years", "company", "job", "experience", "skills", "education", "a", "an", "that", "who", "this", "their",
    "or", "as", "be", "will", "have", "has", "work", "working", "team", "required", "preferred", "knowledge",
    "responsibilities", "requirements", "about", "from", "strong", "ability", "must", "internship", "developed",
}


def detect_language(text: str) -> str:
    """Retourne « fr » ou « en » (« fr » par défaut en cas d'égalité)."""
    sample = text[:6000]
    try:  # lingua-py, si présent
        from lingua import Language, LanguageDetectorBuilder  # type: ignore

        det = LanguageDetectorBuilder.from_languages(Language.FRENCH, Language.ENGLISH).build()
        lang = det.detect_language_of(sample)
        if lang is not None:
            return "fr" if lang == Language.FRENCH else "en"
    except Exception:
        pass
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", sample.lower())
    fr = sum(1 for w in words if w in _FR)
    en = sum(1 for w in words if w in _EN)
    accents = len(re.findall(r"[àâçéèêëîïôûùüÿœ]", sample.lower()))
    fr += accents * 0.15
    return "en" if en > fr * 1.05 else "fr"
