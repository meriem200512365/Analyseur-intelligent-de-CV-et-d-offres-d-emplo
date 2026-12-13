"""T3 — Anonymisation : retire nom, coordonnées et données sensibles (âge, genre, nationalité, photo).

Deux usages :
  * avant tout envoi à un LLM distant (protection des données, BNF3 / B6) ;
  * pour limiter les biais : l'âge, le genre et la nationalité ne doivent pas influencer l'analyse.

Méthode : expressions régulières + heuristiques sur l'en-tête du CV ; spaCy (NER personnes / lieux)
est utilisé en plus s'il est installé.
"""
from __future__ import annotations

import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<!\d)(?:\+|00)?\d[\d\s().-]{7,}\d(?!\d)")
URL = re.compile(r"(?:https?://|www\.)\S+|(?:linkedin|github|gitlab)\.com/\S+", re.I)

SENSITIVE_LINE = re.compile(
    r"^\s*(?:"
    r"(?:date\s+de\s+naissance|n[ée]e?\s+le|born(?:\s+on)?|date\s+of\s+birth|dob|[âa]ge|age)\b.*"
    r"|(?:nationalit[ée]|nationality|citizenship)\b.*"
    r"|(?:sexe|genre|gender|sex)\s*:.*"
    r"|(?:situation\s+familiale|situation\s+de\s+famille|marital\s+status|married|mari[ée]e?|c[ée]libataire|single)\b.*"
    r"|(?:permis\s+[a-z]\b.*)"
    r"|(?:adresse|address|domicile)\s*:.*"
    r")$",
    re.I,
)
AGE_INLINE = re.compile(r"\b\d{2}\s*(?:ans|years?\s+old|yo)\b(?!\s+d[’']exp[ée]rience)", re.I)
_JOB_WORDS = re.compile(
    r"(ing[ée]nieur|engineer|d[ée]veloppeu|developer|scientist|analyst|analyste|manager|stagiaire|intern|[ée]tudiant|"
    r"student|consultant|chef de projet|data|technicien|designer|architect|junior|senior|stage|alternan)",
    re.I,
)
HEADER_TITLES = {
    "curriculum vitae", "cv", "resume", "résumé", "profil", "profile", "contact", "informations personnelles",
}


def _looks_like_name(line: str) -> bool:
    words = line.strip().split()
    if not 2 <= len(words) <= 4 or len(line) > 45 or _JOB_WORDS.search(line):
        return False
    if any(ch.isdigit() or ch in "@:/|,;()" for ch in line):
        return False
    return all(w[0].isupper() or w.upper() == w for w in words if w[0].isalpha())


def anonymize(text: str, use_spacy: bool = True) -> tuple[str, list[str]]:
    """Retourne (texte anonymisé, liste des types d'éléments retirés)."""
    removed: set[str] = set()
    out = text

    def sub(pattern: re.Pattern, repl: str, label: str, s: str) -> str:
        new, n = pattern.subn(repl, s)
        if n:
            removed.add(label)
        return new

    out = sub(EMAIL, "[email]", "email", out)
    out = sub(URL, "[lien]", "lien", out)
    def _phone(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if not 9 <= len(digits) <= 15:   # écarte les plages de dates (« 2022 - 2027 »)
            return m.group(0)
        removed.add("téléphone")
        return "[téléphone]"

    out = PHONE.sub(_phone, out)

    lines = out.splitlines()
    kept: list[str] = []
    non_empty_seen = 0
    for line in lines:
        if line.strip():
            non_empty_seen += 1
        if SENSITIVE_LINE.match(line):
            removed.add("données sensibles")
            continue
        # nom du candidat : première ligne non vide qui ressemble à un nom propre
        if non_empty_seen <= 3 and _looks_like_name(line) and line.strip().lower() not in HEADER_TITLES and "nom" not in removed:
            removed.add("nom")
            kept.append("[nom]")
            continue
        kept.append(line)
    out = "\n".join(kept)
    out = sub(AGE_INLINE, "[âge]", "âge", out)

    if use_spacy:
        try:  # NER spaCy facultatif : personnes
            import spacy  # type: ignore

            nlp = spacy.load("fr_core_news_sm")
            doc = nlp(out[:20000])
            for ent in sorted(doc.ents, key=lambda e: -e.start_char):
                if ent.label_ == "PER":
                    out = out[: ent.start_char] + "[nom]" + out[ent.end_char :]
                    removed.add("nom")
        except Exception:
            pass
    return out, sorted(removed)
