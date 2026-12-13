"""Orchestration du pipeline complet : T1 → T11. Chaque étape vit dans son propre module (BNF5)."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from . import config as config_mod
from .llm.generate import generate_recommendations
from .llm.verify import Context
from .nlp.anonymize import anonymize
from .nlp.common import education_level, required_education_level
from .nlp.compare import compare
from .nlp.embeddings import HashingEmbedder, get_embedder
from .nlp.extract_cv import extract_cv
from .nlp.extract_offer import extract_offer
from .nlp.lang import detect_language
from .nlp.scoring import compute_score
from .nlp.taxonomy import get_taxonomy
from .parsing import UserError
from .schemas import Report, SkillMatch

TIME_BUDGET_S = 25.0   # BNF1 : rapport complet en moins de 30 s


def _strengths(matches: list[SkillMatch], cv, offer, lang: str) -> list[str]:
    fr = lang != "en"
    out: list[str] = []
    ok = [m.skill for m in matches if m.status == "acquise" and m.requirement == "required"]
    hidden = [m.skill for m in matches if m.status == "a_valoriser"]
    pref = [m.skill for m in matches if m.status in ("acquise", "a_valoriser") and m.requirement == "preferred"]
    if ok:
        out.append(("Compétences requises déjà visibles sur votre CV : " if fr else "Required skills already visible on your CV: ") + ", ".join(ok))
    if hidden:
        out.append(("Compétences présentes mais à rendre plus visibles : " if fr else "Skills present but worth making more visible: ") + ", ".join(hidden))
    if pref:
        out.append(("Atouts supplémentaires par rapport à l'offre : " if fr else "Extra assets relative to the job: ") + ", ".join(pref))
    if offer.min_years and cv.total_experience_years >= offer.min_years:
        out.append((f"Expérience suffisante : {cv.total_experience_years:g} an(s) pour {offer.min_years:g} demandé(s)."
                    if fr else f"Enough experience: {cv.total_experience_years:g} year(s) for {offer.min_years:g} requested."))
    req_level = required_education_level("\n".join(offer.qualifications)) if offer.qualifications else None
    cv_level = max((lv for lv in (education_level(e) for e in cv.education) if lv is not None), default=None)
    if req_level and cv_level and cv_level >= req_level:
        out.append("Niveau de formation conforme à l'offre." if fr else "Education level matches the job.")
    return out


def analyze(
    cv_text: str,
    offer_text: str,
    *,
    cfg: dict | None = None,
    llm_backend=None,
    llm_transport=None,
    cv_warnings: list[str] | None = None,
) -> Report:
    t0 = time.monotonic()
    cfg = cfg or config_mod.load()
    lim = cfg["limits"]
    cv_text, offer_text = (cv_text or "").strip(), (offer_text or "").strip()
    if len(cv_text) < lim["min_cv_chars"]:
        raise UserError("cv_too_short", "Le CV est trop court pour être analysé. Collez le texte complet de votre CV.", 422)
    if len(offer_text) < lim["min_offer_chars"]:
        raise UserError("offer_too_short", "L'offre est trop courte pour être analysée. Collez le texte complet de l'offre.", 422)
    cv_text, offer_text = cv_text[: lim["max_text_chars"]], offer_text[: lim["max_text_chars"]]
    timings: dict[str, float] = {}

    def lap(name: str, start: float) -> None:
        timings[name] = round(time.monotonic() - start, 3)

    # T1 langue, T3 anonymisation (avant toute extraction : rien de personnel ne circule ensuite)
    s = time.monotonic()
    cv_lang, offer_lang = detect_language(cv_text), detect_language(offer_text)
    anon_cv, removed = anonymize(cv_text)
    lap("t1_t3_pretraitement", s)

    embedder = get_embedder(cfg["embeddings"])
    tax = get_taxonomy()
    semantic_fn = (lambda raw: embedder.nearest(raw, tax.names())) if hasattr(embedder, "nearest") else None

    # T2/T4/T6 extraction CV ; T5/T6 extraction offre
    s = time.monotonic()
    cv = extract_cv(anon_cv, cv_lang, semantic_fn)
    lap("t2_t4_t6_cv", s)
    s = time.monotonic()
    offer = extract_offer(offer_text, offer_lang, semantic_fn)
    lap("t5_t6_offre", s)
    if not offer.required and not offer.preferred:
        raise UserError(
            "offer_unreadable",
            "Aucune compétence n'a pu être identifiée dans l'offre. Vérifiez que vous avez collé le texte complet de l'offre.",
            422,
        )

    # T7/T8 comparaison et classification des écarts ; T9 score
    s = time.monotonic()
    th = cfg["thresholds"]
    matches = compare(cv, offer, anon_cv, embedder, float(th["tau_h"]), float(th["tau_b"]))
    doc_sim = embedder.doc_similarity(anon_cv, offer_text)
    score = compute_score(cv, offer, matches, doc_sim, (embedder.sem_lo, embedder.sem_hi), cfg["weights"])
    lap("t7_t9_comparaison_score", s)

    # T10/T11 génération contrôlée et vérification
    s = time.monotonic()
    out_lang = cv_lang if cv_lang in ("fr", "en") else "fr"
    ctx = Context(cv=cv, offer=offer, matches=matches, cv_text=anon_cv)
    recs, verification = generate_recommendations(
        ctx, score.total, out_lang, cfg["llm"], backend=llm_backend, transport=llm_transport,
        deadline=t0 + TIME_BUDGET_S,
    )
    lap("t10_t11_recommandations", s)

    warnings = [*(cv_warnings or []), *cv.warnings, *offer.warnings]
    if isinstance(embedder, HashingEmbedder):
        warnings.append(
            "Mode hors ligne : la similarité sémantique est simplifiée (aucun modèle d'embeddings multilingue chargé). "
            "Les compétences très différemment formulées peuvent être moins bien rapprochées."
        )
    if verification.fallback_used:
        warnings.append("Le modèle de langage n'a pas fourni de recommandations valides : recommandations générées par gabarit vérifié.")
    if removed:
        warnings.append("Données personnelles retirées avant analyse : " + ", ".join(removed) + ".")
    timings["total"] = round(time.monotonic() - t0, 3)

    return Report(
        id=uuid.uuid4().hex[:12],
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cv_language=cv_lang,
        offer_language=offer_lang,
        cv=cv,
        offer=offer,
        matches=matches,
        score=score,
        strengths=_strengths(matches, cv, offer, out_lang),
        recommendations=recs,
        verification=verification,
        warnings=warnings,
        timings_s=timings,
    )
