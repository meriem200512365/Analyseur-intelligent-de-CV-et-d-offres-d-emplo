"""T4 — Extraction des compétences et entités d'un CV (compétences, expériences, formations, certifications, projets).

Compétences : taxonomie (PhraseMatcher maison) + éléments de liste hors taxonomie normalisés par T6.
Les points d'extension GLiNER (zero-shot) et LLM-JSON du cahier des charges se branchent sur
`_free_skills` ; ils ne sont pas requis pour faire tourner l'application.
"""
from __future__ import annotations

import re

from ..schemas import CVProfile, Experience, Skill
from .common import DATE_RANGE, education_level, parse_range, union_months
from .lang import detect_language
from .sections import _DEGREE, segment
from .taxonomy import fold, get_taxonomy, is_listy

_BULLET = re.compile(r"^\s*[-•*▪●◦>·]+\s*")
_STOP_ITEMS = {
    "et", "ou", "and", "or", "etc", "divers", "autres", "autre", "other", "others", "notions", "bases", "niveau",
    "avance", "intermediaire", "debutant", "courant", "bilingue", "natif", "native", "fluent", "advanced",
    "beginner", "basic", "maitrise", "langues", "competences", "outils", "tools", "skills", "ecrit", "lu", "oral",
    "written", "spoken", "reporting", "junior", "senior", "stage", "cdi", "cdd", "h/f", "f/h",
}
_LEVEL_WORDS = re.compile(
    r"\b(courant|bilingue|natif|native|fluent|avanc[ée]|interm[ée]diaire|d[ée]butant|notions|scolaire|"
    r"professionnel|professional|[abc][12]|toeic\s*\d*|ielts\s*[\d.]*)\b",
    re.I,
)


def _clean_item(item: str) -> str:
    item = _BULLET.sub("", item).strip()
    item = re.sub(r"\([^)]*\)", "", item)            # « Python (avancé) » -> « Python »
    item = re.sub(r"[:\-–]\s*(?:avanc[ée]|interm[ée]diaire|d[ée]butant|expert|confirm[ée]|notions).*$", "", item, flags=re.I)
    return item.strip(" .;:-–•*()\t")


def _free_skills(section_text: str, known: set[str]) -> list[str]:
    """Éléments de liste de la section compétences que la taxonomie n'a pas reconnus (compétences hors taxonomie)."""
    out: list[str] = []
    for line in section_text.splitlines():
        body = line.split(":", 1)[1] if ":" in line and len(line.split(":", 1)[0]) < 32 else line
        for item in re.split(r"[,;|•·]|(?<=\w{5})/(?=\w{5})|\s{2,}|\s+(?:et|and|ou|or|&)\s+", body):
            item = _clean_item(item)
            words = item.split()
            if not (2 <= len(item) <= 28 and 1 <= len(words) <= 3):
                continue
            if fold(item) in _STOP_ITEMS or not item[0].isalpha() or re.search(r"\d{4}", item):
                continue
            if len(words) == 3 and not any(w[0].isupper() for w in words):
                continue  # une phrase, pas une compétence
            if fold(item) in known or get_taxonomy().find(item, listy=True):
                continue  # déjà reconnue par la taxonomie
            out.append(item)
    return out


def extract_cv(text: str, language: str | None = None, semantic_fn=None) -> CVProfile:
    tax = get_taxonomy()
    seg = segment(text)
    profile = CVProfile(language=language or detect_language(text), sections_found=list(seg.sections))
    if seg.used_fallback:
        profile.warnings.append(
            "Mise en page complexe : aucun titre de section fiable n'a été trouvé, l'extraction peut être incomplète. "
            "Vérifiez le texte extrait et corrigez-le si besoin (saisie manuelle de secours)."
        )

    # ------------------------------------------------------------ compétences
    by_name: dict[str, Skill] = {}
    evidence: dict[str, str] = {}
    for sec, body in seg.sections.items():
        if sec == "autres":
            continue
        for line in body.splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            for mt in tax.find(line_s, listy=is_listy(line_s) or sec in ("competences", "langues")):
                name = mt.canonical
                typ = tax.type_of(name)
                if typ == "lang" and sec not in ("langues", "competences", "profil"):
                    continue  # « rapport en anglais » ne prouve pas la maîtrise de la langue
                if name not in by_name:
                    by_name[name] = Skill(name=name, raw=mt.raw, type=typ, section=sec)
                elif sec == "competences" and by_name[name].section != "competences":
                    by_name[name].section = "competences"   # listée explicitement : visible sur le CV
                if sec not in ("competences", "langues") and name not in evidence:
                    evidence[name] = _BULLET.sub("", line_s)[:240]
    known_names = {fold(n) for n in tax.alias_index} | {fold(n) for n in by_name}
    for item in _free_skills(seg.sections.get("competences", ""), known_names):
        canon, _, _ = tax.normalize(item, semantic_fn)
        if canon:
            by_name.setdefault(canon, Skill(name=canon, raw=item, type=tax.type_of(canon), section="competences"))
        elif item not in by_name:
            by_name[item] = Skill(name=item, raw=item, type="tech", in_taxonomy=False, section="competences")
    profile.skills = list(by_name.values())
    profile.evidence = evidence

    # ----------------------------------------------------------- expériences
    profile.experiences, months = _experiences(seg.sections.get("experiences", ""))
    profile.total_experience_years = round(months / 12, 1)

    # ------------------------------------------------------------- formation
    edu_lines = [ln.strip() for ln in seg.sections.get("formation", "").splitlines() if ln.strip()]
    if not edu_lines:
        edu_lines = [ln.strip() for ln in text.splitlines() if _DEGREE.search(ln)]
    profile.education = [_BULLET.sub("", ln) for ln in edu_lines if education_level(ln) is not None or DATE_RANGE.search(fold(ln))][:8]

    # ------------------------------------------------ certifications, projets
    cert = [ln.strip() for ln in seg.sections.get("certifications", "").splitlines() if len(ln.strip()) > 5]
    cert += [ln.strip() for ln in text.splitlines() if re.search(r"\bcertifi", ln, re.I) and ln.strip() not in cert and len(ln) < 120 and header_free(ln)]
    profile.certifications = [_BULLET.sub("", c) for c in cert][:10]
    profile.projects = [_BULLET.sub("", ln.strip()) for ln in seg.sections.get("projets", "").splitlines() if len(ln.strip()) >= 8][:10]

    # ----------------------------------------------------------------- langues
    langs = []
    for ln in seg.sections.get("langues", "").splitlines():
        ln = _BULLET.sub("", ln.strip())
        if ln:
            langs.append(ln)
    profile.languages_spoken = langs[:6]

    if len(profile.skills) < 3:
        profile.warnings.append("Très peu de compétences détectées : le CV est peut-être incomplet ou sa mise en page non standard.")
    return profile


def header_free(line: str) -> bool:
    from .sections import header_key

    return header_key(line) is None


def _experiences(body: str) -> tuple[list[Experience], int]:
    lines = [ln.rstrip() for ln in body.splitlines()]
    entries: list[dict] = []
    intervals: list[tuple[int, int]] = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        m = DATE_RANGE.search(fold(s))
        if m and not _BULLET.match(s):
            start, end, months = parse_range(m)
            intervals.append((start, end))
            title = (s[: m.start()] + " " + s[m.end():]).strip(" -–|,:()")
            if len(title) < 4 and i > 0 and lines[i - 1].strip() and not _BULLET.match(lines[i - 1]):
                title = lines[i - 1].strip()
            entries.append({"title": title, "period": s[m.start():m.end()], "months": months, "text": []})
        elif entries and s:
            entries[-1]["text"].append(_BULLET.sub("", s))
    exps = [Experience(title=e["title"], period=e["period"], months=e["months"], text=" ".join(e["text"])[:600]) for e in entries]
    return exps, union_months(intervals)
