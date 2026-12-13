"""T5 — Analyse de l'offre : poste, compétences requises / souhaitées, expérience, qualifications, missions.

S'appuie sur les extracteurs de T4 (taxonomie) et sur des règles basées sur les marqueurs linguistiques
(« requis », « obligatoire », « apprécié », « un plus », « nice to have »...).
"""
from __future__ import annotations

import re

from ..schemas import OfferProfile, Skill
from .common import education_level, required_education_level, required_years
from .extract_cv import _BULLET, _free_skills
from .lang import detect_language
from .taxonomy import fold, get_taxonomy, is_listy

_PREFERRED_MARK = re.compile(
    r"\b(apprecie\w*|est un plus|serait un plus|un plus|atouts?|nice to have|bonus|souhait\w*|ideal(?:ement)?|"
    r"preferred|desirable|is a plus|would be a plus|a plus|optionnel\w*|appreciated|pourrait etre un plus)\b"
)
_REQUIRED_MARK = re.compile(
    r"\b(requis\w*|obligatoire\w*|indispensable\w*|imperati\w*|exige\w*|necessaire\w*|must|must-have|required|mandatory|"
    r"essential|prerequis|pre-requis|minimum)\b"
)
_MARKER_WORDS = re.compile(
    r"\b(appr[ée]ci[ée]\w*|requis\w*|souhait[ée]\w*|obligatoires?|indispensables?|(?:est |serait )?un plus|nice to have|"
    r"required|preferred|mandatory|a plus)\b", re.I)
_BLOCKS: dict[str, list[str]] = {
    "preferred": [
        "souhaite", "souhaitee", "souhaitees", "souhaites", "apprecie", "apprecies", "atouts", "atout", "un plus",
        "nice to have", "preferred", "bonus", "optionnel", "plus", "preferred qualifications", "appreciated",
        "competences souhaitees", "desirable", "ideally", "idealement",
    ],
    "required": [
        "profil recherche", "competences requises", "requis", "requirements", "required", "qualifications", "must have",
        "ce que nous recherchons", "what you bring", "what we are looking for", "what we're looking for", "prerequis",
        "pre-requis", "indispensable", "obligatoire", "minimum qualifications", "profil", "your profile", "vous avez",
        "vous etes", "competences", "skills", "required skills", "competences techniques", "vous maitrisez",
        "who you are", "votre profil", "le profil", "profil du candidat", "candidate profile", "basic qualifications",
        "exigences", "experience requise", "formation", "formation et experience", "connaissances",
    ],
    "missions": [
        "missions", "vos missions", "mission", "responsabilites", "responsibilities", "your role", "le poste",
        "what you will do", "what you'll do", "taches", "role", "description du poste", "job description", "duties",
        "activites", "vos responsabilites", "key responsibilities", "au quotidien", "vous serez charge",
    ],
    "other": [
        "entreprise", "about us", "nous offrons", "we offer", "avantages", "benefits", "a propos", "who we are",
        "contact", "how to apply", "postuler", "notre entreprise", "pourquoi nous rejoindre", "why join us",
        "processus de recrutement", "conditions", "remuneration", "salaire", "salary", "lieu", "location",
        "a propos de nous", "notre offre", "ce que nous offrons", "company", "presentation de l'entreprise",
        "qui sommes-nous", "culture", "nos valeurs",
    ],
}
_BLOCK_LOOKUP = {a: k for k, v in _BLOCKS.items() for a in v}
_TITLE_LABEL = re.compile(r"^\s*(?:poste|intitul[ée](?: du poste)?|titre(?: du poste)?|job title|position|role|offre)\s*[:\-–]\s*(.+)$", re.I)
_LANG_CTX = re.compile(r"(courant|fluent|ma[iî]trise|bilingue|niveau|proficien|written|spoken|oral|[ée]crit|requis|avanc|b2|c1|c2|native)", re.I)
_PREFIX = re.compile(
    r"^(?:(?:bonne|solide|tr[èe]s bonne|excellente?|good|strong|solid|excellent|basic|in-depth|approfondie)\s+)*"
    r"(?:ma[iî]trise|connaissances?|exp[ée]rience|pratique|notions?|knowledge|experience|proficiency|familiarity|"
    r"expertise|comp[ée]tences?)\s*(?:approfondie\s*)?(?:de\s+la|de\s+l['’]|des|du|de|d['’]|en|avec|sur|dans|au|aux|of|with|in|on|using)?\s*",
    re.I,
)


def _block_key(line: str) -> str | None:
    raw = line.strip()
    if not raw or len(raw) > 60 or raw.endswith((".", "!", "?")):
        return None
    f = fold(raw)
    f = re.sub(r"^[\s#*_=\-–•▪●◦>\d.)]+", "", f)
    f = re.sub(r"[\s:*_=#\-–]+$", "", f).strip()
    if not f or len(f.split()) > 6:
        return None
    if f in _BLOCK_LOOKUP:
        return _BLOCK_LOOKUP[f]
    # intitulés composés (« Compétences appréciées », « Plus apprécié », « Votre mission ») : on classe par mot-clé
    is_bullet = bool(re.match(r"^\s*[-•*▪●◦>]", raw))
    if len(f.split()) <= 4 and not is_bullet and not get_taxonomy().find(raw, listy=False):
        if re.search(r"\b(apprecie\w*|souhait\w*|atouts?|nice to have|bonus|preferred|desirable|plus)\b", f):
            return "preferred"
        if re.search(r"\b(missions?|responsabilit\w*|responsibilit\w*|you.ll do|vous ferez)\b", f):
            return "missions"
        if re.search(r"\b(requis\w*|required|requirements?|indispensables?|profil|qualifications?|exigences?)\b", f):
            return "required"
        if re.search(r"\b(a propos|about us|notre entreprise|our company|avantages|benefits|we offer|nous offrons)\b", f):
            return "other"
    return None


def _item_context(line: str, start: int, end: int) -> str:
    """Segment de la ligne (entre deux séparateurs) qui entoure la mention : permet « Python (requis), Docker (apprécié) »."""
    left = max(line.rfind(sep, 0, start) for sep in (",", ";", "|", "•"))
    right_candidates = [p for p in (line.find(sep, end) for sep in (",", ";", "|", "•")) if p != -1]
    right = min(right_candidates) if right_candidates else len(line)
    return line[left + 1 : right]


def _importance(segment: str, block: str) -> str | None:
    f = fold(segment)
    if _PREFERRED_MARK.search(f):
        return "preferred"
    if _REQUIRED_MARK.search(f):
        return "required"
    if block == "preferred":
        return "preferred"
    return "required"


def extract_offer(text: str, language: str | None = None, semantic_fn=None) -> OfferProfile:
    tax = get_taxonomy()
    lines = [ln for ln in text.splitlines()]
    offer = OfferProfile(language=language or detect_language(text))

    # --------------------------------------------------------------- intitulé
    for ln in lines[:12]:
        m = _TITLE_LABEL.match(ln)
        if m:
            offer.title = m.group(1).strip()[:120]
            break
    if not offer.title:
        first = next((ln.strip() for ln in lines if ln.strip()), "")
        offer.title = first[:120] if len(first) <= 120 else ""

    # ------------------------------------------------- compétences par bloc
    block = "required"
    first_line = next((ln.strip() for ln in lines if ln.strip()), "")
    found: dict[str, Skill] = {}
    free_lines: list[tuple[str, str]] = []   # (texte, importance) des lignes pouvant contenir des compétences hors taxonomie
    missions: list[str] = []
    quals: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        key = _block_key(s)
        if key:
            block = key
            continue
        # une ligne « Profil recherché : Python, SQL » peut porter son titre
        if ":" in s and len(s.split(":", 1)[0]) < 32:
            head = _block_key(s.split(":", 1)[0])
            if head:
                block = head
        if block == "other":
            continue
        body = _BULLET.sub("", s)
        if block == "missions" and (_BULLET.match(s) or len(missions) < 8) and len(body) > 15:
            missions.append(body[:220])
        if education_level(body) is not None and len(body) < 200:
            quals.append(body)
        listy = is_listy(s)
        for mt in tax.find(body, listy=listy or block in ("required", "preferred")):
            name = mt.canonical
            typ = tax.type_of(name)
            if typ == "lang" and not _LANG_CTX.search(body):
                continue
            seg = _item_context(body, mt.start, mt.end) if listy else body
            imp = _importance(seg, block)
            prev = found.get(name)
            if prev is None:
                found[name] = Skill(name=name, raw=mt.raw, type=typ, importance=imp, section=block)
            elif prev.importance == "preferred" and imp == "required":
                prev.importance = "required"
        if (block in ("required", "preferred") and len(body) < 160 and education_level(body) is None
                and s != first_line and (_PREFIX.match(body) or re.search(r"[,;|•·]", body))):
            cleaned = _MARKER_WORDS.sub("", _PREFIX.sub("", body))     # « Streamlit appréciées » -> « Streamlit »
            free_lines.append((cleaned, _importance(body, block) or "required"))
    # compétences hors taxonomie
    known = {fold(n) for n in tax.alias_index} | {fold(n) for n in found}
    for text_line, imp in free_lines:
        for item in _free_skills(text_line, known):
            canon, _, _ = tax.normalize(item, semantic_fn)
            name = canon or item
            if canon is None and len(item.split()) > 2:
                continue
            if name in found:
                if imp == "required":
                    found[name].importance = "required"
            else:
                found[name] = Skill(name=name, raw=item, type=tax.type_of(canon) if canon else "tech",
                                    in_taxonomy=canon is not None, importance=imp)
    offer.required = [s for s in found.values() if s.importance == "required"]
    offer.preferred = [s for s in found.values() if s.importance == "preferred"]
    offer.min_years = required_years(text)
    qual_text = "\n".join(quals)
    offer.qualifications = list(dict.fromkeys(quals))[:4]
    offer.missions = missions[:8]
    # niveau minimal exigé conservé dans les qualifications pour le calcul du score
    if required_education_level(qual_text) is None and quals:
        offer.warnings.append("Qualification citée mais niveau de diplôme non reconnu.")
    if not offer.required and not offer.preferred:
        offer.warnings.append("Aucune compétence reconnue dans l'offre : vérifiez le texte saisi.")
    return offer
