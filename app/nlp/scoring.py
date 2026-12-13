"""T9 — Score de compatibilité (0 à 100) : formule pondérée, sans modèle appris, entièrement décomposable.

    score = 100 × Σ(poids_i × valeur_i) / Σ(poids_i)        (sur les facteurs applicables à cette offre)

Facteurs et valeurs (toutes entre 0 et 1) :
  required   : moyenne des crédits des compétences requises
               crédit : acquise = 1 ; à valoriser = 0,85 (présente mais peu visible) ; proche = 0,5 ; manquante = 0
  preferred  : même calcul sur les compétences souhaitées
  experience : min(1, années d'expérience du CV / années exigées)
  education  : 1 si le niveau du CV atteint le niveau exigé, sinon niveau CV / niveau exigé
  semantic   : similarité sémantique globale CV / offre, ramenée sur [0, 1] (étalonnage propre au backend)

Un facteur sans objet (offre sans compétence souhaitée, sans exigence d'expérience...) est retiré et les poids
sont renormalisés : on ne pénalise pas un candidat pour une exigence qui n'existe pas.
Les poids et seuils sont des valeurs de départ (section 7.4), à calibrer sur le corpus annoté.
"""
from __future__ import annotations

from ..schemas import CVProfile, OfferProfile, Score, ScoreFactor, SkillMatch
from .common import education_level, required_education_level

CREDIT = {"acquise": 1.0, "a_valoriser": 0.85, "proche": 0.5, "manquante": 0.0}
DISCLAIMER = (
    "Ce score est une estimation indicative fondée sur le contenu du CV et de l'offre. Ce n'est pas une décision "
    "de recrutement et il ne doit jamais servir de critère unique d'évaluation d'un candidat."
)


def _coverage(matches: list[SkillMatch], req: str) -> tuple[float | None, str]:
    ms = [m for m in matches if m.requirement == req]
    if not ms:
        return None, ""
    value = sum(CREDIT[m.status] for m in ms) / len(ms)
    counts = {s: sum(1 for m in ms if m.status == s) for s in CREDIT}
    detail = ", ".join(f"{n} {label}" for s, label in
                       (("acquise", "acquise(s)"), ("a_valoriser", "à valoriser"), ("proche", "proche(s)"), ("manquante", "manquante(s)"))
                       if (n := counts[s]))
    return value, f"{len(ms)} compétence(s) : {detail}."


def compute_score(
    cv: CVProfile,
    offer: OfferProfile,
    matches: list[SkillMatch],
    doc_similarity: float,
    sem_range: tuple[float, float],
    weights: dict[str, float],
) -> Score:
    factors: list[tuple[str, str, float | None, str]] = []

    v, d = _coverage(matches, "required")
    factors.append(("required", "Compétences requises", v, d or "Aucune compétence requise détectée dans l'offre."))
    v, d = _coverage(matches, "preferred")
    factors.append(("preferred", "Compétences souhaitées", v, d or "L'offre ne mentionne pas de compétence souhaitée."))

    if offer.min_years:
        v = min(1.0, cv.total_experience_years / offer.min_years)
        factors.append(("experience", "Expérience", v,
                        f"{cv.total_experience_years:g} an(s) d'expérience dans le CV pour {offer.min_years:g} an(s) demandés."))
    else:
        factors.append(("experience", "Expérience", None, "L'offre n'exige pas d'expérience chiffrée."))

    req_level = required_education_level("\n".join(offer.qualifications)) if offer.qualifications else None
    if req_level:
        cv_level = max((lv for lv in (education_level(e) for e in cv.education) if lv is not None), default=None)
        if cv_level is None:
            v, d = 0.0, f"Niveau Bac+{req_level} demandé ; aucun diplôme reconnu dans le CV."
        else:
            v = min(1.0, cv_level / req_level)
            d = f"Niveau Bac+{req_level} demandé ; niveau Bac+{cv_level} relevé dans le CV (cycle en cours inclus)."
        factors.append(("education", "Formation", v, d))
    else:
        factors.append(("education", "Formation", None, "L'offre n'exige pas de niveau de diplôme précis."))

    lo, hi = sem_range
    sem = max(0.0, min(1.0, (doc_similarity - lo) / (hi - lo))) if hi > lo else 0.0
    factors.append(("semantic", "Proximité sémantique globale", sem,
                    f"Similarité CV / offre : {doc_similarity:.2f} (ramenée sur 0-1 : {sem:.2f})."))

    active = [(k, lbl, val, expl) for k, lbl, val, expl in factors if val is not None]
    total_w = sum(weights.get(k, 0.0) for k, _, _, _ in active) or 1.0
    out: list[ScoreFactor] = []
    for k, lbl, val, expl in factors:
        if val is None:
            out.append(ScoreFactor(key=k, label=lbl, value=0.0, weight=0.0, points=0.0, explanation=expl + " (facteur ignoré)"))
            continue
        w = weights.get(k, 0.0) / total_w
        out.append(ScoreFactor(key=k, label=lbl, value=round(val, 3), weight=round(w, 3), points=round(100 * w * val, 1), explanation=expl))
    total = round(sum(f.points for f in out), 1)
    return Score(total=total, factors=out, disclaimer=DISCLAIMER)
