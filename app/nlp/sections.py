"""T2 — Segmentation du CV en sections (profil, expériences, formation, compétences, projets, certifications, langues).

Règles sur les titres de sections (français et anglais). Si aucun titre fiable n'est trouvé
(mise en page complexe), repli : classification de chaque ligne par indices (dates, diplômes, listes).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .taxonomy import fold, is_listy

HEADERS: dict[str, list[str]] = {
    "experiences": [
        "experience", "experiences", "experience professionnelle", "experiences professionnelles",
        "parcours professionnel", "work experience", "professional experience", "employment history",
        "career history", "stages et emplois", "stages", "internships", "work history", "experience de travail",
        "expérience", "stage", "experiences et stages",
    ],
    "formation": [
        "formation", "formations", "education", "parcours academique", "etudes", "diplomes", "academic background",
        "academic qualifications", "formation et diplomes", "cursus", "parcours scolaire", "scolarite",
        "formation academique", "education and training",
    ],
    "competences": [
        "competences", "competences techniques", "skills", "technical skills", "competences cles", "key skills",
        "core competencies", "technologies", "outils", "tools", "hard skills", "soft skills",
        "competences comportementales", "qualites", "savoir-etre", "stack technique", "tech stack",
        "competences informatiques", "langages et outils", "competences et outils", "technical competencies",
        "competences professionnelles", "skills and tools", "competences transversales",
    ],
    "projets": [
        "projets", "projets academiques", "projets personnels", "projects", "personal projects", "academic projects",
        "realisations", "side projects", "projets universitaires", "projets et realisations", "selected projects",
    ],
    "certifications": [
        "certifications", "certificats", "certificates", "licenses", "licences et certifications",
        "formations complementaires", "courses", "training", "formations continues", "certifications et formations",
        "certifications and courses",
    ],
    "langues": ["langues", "languages", "competences linguistiques", "language skills"],
    "profil": [
        "profil", "profile", "resume", "summary", "a propos", "about me", "objectif", "objective",
        "professional summary", "presentation", "profil professionnel", "career objective", "resume professionnel",
    ],
    "autres": [
        "centres d'interet", "loisirs", "interests", "hobbies", "activites extra-professionnelles",
        "vie associative", "volunteering", "benevolat", "references", "publications", "interets",
        "activites associatives", "informations complementaires", "divers",
    ],
}
_HEADER_LOOKUP = {a: k for k, v in HEADERS.items() for a in v}
_DATE_RANGE = re.compile(
    r"((?:0?[1-9]|1[0-2])[/.-])?(?:19|20)\d{2}\s*(?:-|–|—|to|à|au|jusqu'à)\s*"
    r"(?:(?:(?:0?[1-9]|1[0-2])[/.-])?(?:19|20)\d{2}|pr[ée]sent|present|aujourd'hui|now|actuel|current|en cours)",
    re.I,
)
_DEGREE = re.compile(
    r"\b(licence|master|mast[eè]re|bachelor|bac\s*\+?\s*\d|dipl[oô]me|ing[ée]nieur|doctorat|phd|dut|bts|deug|mba|cycle)\b",
    re.I,
)


@dataclass
class SectionResult:
    sections: dict[str, str] = field(default_factory=dict)
    headers_found: list[str] = field(default_factory=list)
    used_fallback: bool = False


def header_key(line: str) -> str | None:
    raw = line.strip()
    if not raw or len(raw) > 45 or raw.endswith((".", "!", "?")):
        return None
    f = fold(raw)
    f = re.sub(r"^[\s#*_=\-–•▪●◦>\d.)]+", "", f)           # puces, numérotation, markdown
    f = re.sub(r"[\s:*_=#\-–]+$", "", f).strip()
    if not f or len(f.split()) > 5:
        return None
    if f in _HEADER_LOOKUP:
        return _HEADER_LOOKUP[f]
    return None


def segment(text: str) -> SectionResult:
    lines = text.splitlines()
    idx = [(i, header_key(ln)) for i, ln in enumerate(lines)]
    idx = [(i, k) for i, k in idx if k]
    res = SectionResult()
    if len({k for _, k in idx}) >= 2:
        pre = "\n".join(lines[: idx[0][0]]).strip()
        if pre:
            res.sections["profil"] = pre
        for n, (i, k) in enumerate(idx):
            end = idx[n + 1][0] if n + 1 < len(idx) else len(lines)
            body = "\n".join(lines[i + 1 : end]).strip()
            if body:
                res.sections[k] = (res.sections[k] + "\n" + body).strip() if k in res.sections else body
            res.headers_found.append(k)
        return res
    return _fallback(lines)


def _fallback(lines: list[str]) -> SectionResult:
    """Pas de titres exploitables : classification ligne par ligne (T2, repli)."""
    res = SectionResult(used_fallback=True)
    buckets: dict[str, list[str]] = {}
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if _DATE_RANGE.search(s) and not _DEGREE.search(s):
            key = "experiences"
        elif _DEGREE.search(s):
            key = "formation"
        elif re.search(r"\b(certifi|certificate)", s, re.I):
            key = "certifications"
        elif is_listy(s):
            key = "competences"
        else:
            key = "profil"
        buckets.setdefault(key, []).append(s)
    res.sections = {k: "\n".join(v) for k, v in buckets.items()}
    return res
