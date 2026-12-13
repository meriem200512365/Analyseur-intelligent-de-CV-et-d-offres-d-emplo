"""T7/T8 — Rapprochement CV / offre et classification des écarts.

Pour chaque compétence de l'offre :
  * acquise     : le CV la contient (similarité >= τ_h) ET elle est listée dans la section compétences / profil / langues ;
  * à valoriser : le CV la contient (similarité >= τ_h) mais seulement dans le corps du texte (expériences, projets...),
                  donc peu visible : règle de visibilité de la section 7.4 du cahier des charges ;
  * proche      : similarité entre τ_b et τ_h avec une compétence du CV (« PostgreSQL » face à « MySQL ») ;
  * manquante   : similarité < τ_b.
"""
from __future__ import annotations

import re

from ..schemas import CVProfile, OfferProfile, Skill, SkillMatch
from .taxonomy import fold

VISIBLE_SECTIONS = {"competences", "langues", "profil"}


def _line_with(term: str, text: str) -> tuple[str | None, bool]:
    """Cherche un terme (hors taxonomie) dans le texte du CV -> (ligne, dans_section_compétences?)."""
    pat = re.compile(rf"(?<![a-z0-9+#]){re.escape(fold(term))}(?![a-z0-9+#])")
    for line in text.splitlines():
        if pat.search(fold(line)):
            return line.strip().lstrip("-•*▪● ")[:240], is_skill_line(line)
    return None, False


def is_skill_line(line: str) -> bool:
    from .taxonomy import is_listy

    return is_listy(line)


def compare(
    cv: CVProfile,
    offer: OfferProfile,
    cv_text: str,
    embedder,
    tau_h: float,
    tau_b: float,
) -> list[SkillMatch]:
    offer_skills: list[tuple[Skill, str]] = [(s, "required") for s in offer.required] + [
        (s, "preferred") for s in offer.preferred
    ]
    cv_names = [s.name for s in cv.skills]
    cv_by_fold = {fold(s.name): s for s in cv.skills}
    sim = embedder.skill_similarity(cv_names, [s.name for s, _ in offer_skills]) if offer_skills else None

    matches: list[SkillMatch] = []
    for i, (osk, req) in enumerate(offer_skills):
        exact = cv_by_fold.get(fold(osk.name))
        best_j, best = -1, 0.0
        if exact is not None:
            best_j, best = cv_names.index(exact.name), 1.0
        elif sim is not None and len(cv_names):
            best_j = int(sim[i].argmax())
            best = float(sim[i, best_j])
        matched = cv.skills[best_j] if best_j >= 0 else None

        if best >= tau_h and matched is not None:
            visible = matched.section in VISIBLE_SECTIONS
            status = "acquise" if visible else "a_valoriser"
            matches.append(SkillMatch(
                skill=osk.name, requirement=req, status=status, similarity=round(best, 2),
                matched_with=matched.name if matched.name != osk.name else None,
                evidence=cv.evidence.get(matched.name),
            ))
            continue
        if not osk.in_taxonomy:  # compétence hors taxonomie : recherche directe du terme dans le texte du CV
            line, in_skills = _line_with(osk.name, cv_text)
            if line:
                matches.append(SkillMatch(
                    skill=osk.name, requirement=req, status="acquise" if in_skills else "a_valoriser",
                    similarity=1.0, evidence=None if in_skills else line,
                ))
                continue
        if best >= tau_b and matched is not None:
            matches.append(SkillMatch(skill=osk.name, requirement=req, status="proche", similarity=round(best, 2),
                                      matched_with=matched.name, evidence=cv.evidence.get(matched.name)))
        else:
            matches.append(SkillMatch(skill=osk.name, requirement=req, status="manquante", similarity=round(best, 2)))
    return matches
