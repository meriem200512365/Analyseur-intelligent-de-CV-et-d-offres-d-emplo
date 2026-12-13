"""T10 — Génération des recommandations, avec les six garde-fous du cahier des charges (section 7.3).

  1. Entrée restreinte   : le LLM ne reçoit que les données extraites (jamais le texte brut du CV, ni nom ni coordonnées).
  2. Prompt contraint    : interdiction d'ajouter compétence, expérience ou diplôme ; température basse.
  3. Sortie structurée   : JSON conforme au schéma Pydantic `RecommendationSet`, validé avant tout affichage.
  4. Vérification auto   : `verify.py` (T11) ; recommandation rejetée, puis régénération, puis repli déterministe.
  5. Séparation statuts  : `basis` = cv (possédé) ou suggestion (à acquérir) ; l'interface les affiche séparément.
  6. Mention d'estimation : portée par le score (`Score.disclaimer`) et affichée sur chaque rapport.
"""
from __future__ import annotations

import json
import logging
import re
import time

from pydantic import ValidationError

from ..schemas import Recommendation, RecommendationSet, Verification
from .backends import LLMError, get_backend
from .verify import Context, verify_set

log = logging.getLogger("cva.generate")

SYSTEM_PROMPT = """Tu es un assistant de conseil en candidature. Tu mets en forme des recommandations à partir de \
résultats DÉJÀ CALCULÉS (extraction, comparaison, score). Tu ne notes pas, tu ne décides pas.

RÈGLES ABSOLUES :
1. N'utilise que les informations du bloc DONNEES. N'ajoute JAMAIS une compétence, une expérience, un diplôme, une \
durée, un employeur ou un outil qui n'y figure pas. Écris les noms de compétences exactement comme dans « noms_autorises ».
2. Ne présente JAMAIS comme acquise une compétence dont le statut est « manquante » ou « proche ». Pour celles-ci, \
écris une suggestion de développement (« piste pour progresser », « à acquérir ») avec "basis": "suggestion".
3. Pour une compétence « a_valoriser » (présente dans le CV mais peu visible), conseille de la rendre visible, \
avec "basis": "cv". Pour une compétence « acquise », conseille de la mettre en avant, avec "basis": "cv".
4. N'évoque jamais l'âge, le genre, la nationalité, la situation familiale ou une photo.
5. Ne cite que des durées et des niveaux de diplôme présents dans DONNEES.
6. Réponds dans la langue indiquée par "langue_de_sortie".
7. Réponds UNIQUEMENT par un objet JSON valide, sans texte autour, de la forme :
{"summary": "<2 à 3 phrases>", "recommendations": [
  {"kind": "valoriser|adapter|combler|preparer", "text": "<1 à 3 phrases>",
   "cited_skills": ["<noms_autorises>"], "basis": "cv|suggestion"}]}
Donne 4 à 8 recommandations concrètes. kind "combler" => basis "suggestion" ; kind "valoriser" => basis "cv"."""


# ---------------------------------------------------------------------------- entrée du LLM
def build_payload(ctx: Context, score_total: float, lang: str) -> dict:
    cv, offer = ctx.cv, ctx.offer
    names = sorted({s.name for s in cv.skills} | {m.skill for m in ctx.matches})
    return {
        "langue_de_sortie": "français" if lang == "fr" else "English",
        "poste_vise": offer.title,
        "score_indicatif_sur_100": score_total,
        "competences_du_candidat": [s.name for s in cv.skills],
        "competences_de_l_offre": [
            {
                "nom": m.skill, "exigence": m.requirement, "statut": m.status,
                "proche_de": m.matched_with if m.status == "proche" else None,
                "extrait_du_cv": (m.evidence or "")[:160] if m.status == "a_valoriser" else None,
            }
            for m in ctx.matches
        ],
        "annees_experience_cv": cv.total_experience_years,
        "annees_experience_exigees": offer.min_years,
        "formations_du_cv": cv.education[:4],
        "qualifications_exigees": offer.qualifications,
        "noms_autorises": names,
    }


def parse_llm_json(raw: str) -> RecommendationSet:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("aucun objet JSON dans la réponse")
    return RecommendationSet.model_validate(json.loads(match.group(0)))


# ------------------------------------------------------------------ repli déterministe (T10)
_TXT = {
    "fr": {
        "summary": "Votre CV couvre {ok} compétence(s) sur {n} demandées pour ce poste (acquises ou à valoriser) ; "
                   "{near} sont proches et {miss} manquent. Score indicatif : {score:g}/100 (estimation, pas une décision).",
        "valoriser": "Ajoutez « {s} » à votre section Compétences : elle n'apparaît aujourd'hui que dans vos expériences "
                     "ou vos projets, donc un recruteur pressé peut ne pas la voir.",
        "adapter": "Placez en tête de votre CV les compétences que l'offre demande et que vous avez déjà : {skills}.",
        "exp": "L'offre demande {need:g} an(s) d'expérience ; votre CV en totalise {have:g} an(s). Mettez en avant vos "
               "stages, projets et réalisations les plus proches des missions du poste.",
        "combler_miss": "« {s} » est demandé par l'offre mais n'apparaît pas dans votre CV. Piste pour progresser (non "
                        "acquise) : vous former ou réaliser un petit projet sur {s}, et ne l'ajouter à votre CV qu'une fois pratiqué.",
        "combler_near": "« {s} » est demandé par l'offre ; votre CV mentionne « {c} », une compétence proche. Si {s} fait "
                        "déjà partie de votre parcours, ajoutez-le ; sinon c'est une piste pour progresser, pas une compétence acquise.",
        "preparer": "Préparez pour l'entretien un exemple concret (contexte, action, résultat) pour chacune de vos "
                    "compétences clés : {skills}.",
        "minimal": "Relisez l'offre et vérifiez que les compétences demandées apparaissent clairement dans votre CV.",
    },
    "en": {
        "summary": "Your CV covers {ok} of the {n} skills requested for this role (listed or to be highlighted); "
                   "{near} are close and {miss} are missing. Indicative score: {score:g}/100 (an estimate, not a decision).",
        "valoriser": "Add \"{s}\" to your Skills section: it currently appears only in your experience or projects, so a "
                     "recruiter skimming the CV may miss it.",
        "adapter": "Put the skills the job asks for and that your CV already shows at the top: {skills}.",
        "exp": "The job asks for {need:g} year(s) of experience; your CV adds up to {have:g} year(s). Highlight the "
               "internships, projects and achievements closest to the role's missions.",
        "combler_miss": "\"{s}\" is requested by the job but does not appear in your CV. Growth idea (not an acquired "
                        "skill): train or build a small project on {s}, and add it to your CV only once practised.",
        "combler_near": "\"{s}\" is requested by the job; your CV lists \"{c}\", a related skill. If {s} is already part "
                        "of your background, add it; otherwise treat it as a growth idea, not an acquired skill.",
        "preparer": "Prepare one concrete example (context, action, result) for each of your key skills: {skills}.",
        "minimal": "Re-read the job posting and check that the requested skills appear clearly in your CV.",
    },
}


def template_recommendations(ctx: Context, score_total: float, lang: str) -> RecommendationSet:
    t = _TXT["en" if lang == "en" else "fr"]
    ms = ctx.matches
    ok = [m for m in ms if m.status in ("acquise", "a_valoriser")]
    near = [m for m in ms if m.status == "proche"]
    miss = [m for m in ms if m.status == "manquante"]
    recs: list[Recommendation] = []
    for m in [m for m in ms if m.status == "a_valoriser"][:3]:
        recs.append(Recommendation(kind="valoriser", text=t["valoriser"].format(s=m.skill), cited_skills=[m.skill], basis="cv"))
    acquired = [m.skill for m in ms if m.status == "acquise" and m.requirement == "required"][:4]
    if acquired:
        recs.append(Recommendation(kind="adapter", text=t["adapter"].format(skills=", ".join(acquired)), cited_skills=acquired, basis="cv"))
    if ctx.offer.min_years and ctx.cv.total_experience_years < ctx.offer.min_years:
        recs.append(Recommendation(kind="adapter", text=t["exp"].format(need=ctx.offer.min_years, have=ctx.cv.total_experience_years), basis="cv"))
    for m in [m for m in miss if m.requirement == "required"][:3] + near[:2]:
        if m.status == "proche" and m.matched_with:
            text = t["combler_near"].format(s=m.skill, c=m.matched_with)
        else:
            text = t["combler_miss"].format(s=m.skill)
        recs.append(Recommendation(kind="combler", text=text, cited_skills=[m.skill], basis="suggestion"))
    key = [m.skill for m in ms if m.status in ("acquise", "a_valoriser")][:4]
    if key:
        recs.append(Recommendation(kind="preparer", text=t["preparer"].format(skills=", ".join(key)), cited_skills=key, basis="cv"))
    if not recs:
        recs.append(Recommendation(kind="adapter", text=t["minimal"], basis="cv"))
    summary = t["summary"].format(ok=len(ok), n=len(ms), near=len(near), miss=len(miss), score=score_total)
    return RecommendationSet(summary=summary, recommendations=recs[:10])


# --------------------------------------------------------------------- boucle de génération
def generate_recommendations(
    ctx: Context, score_total: float, lang: str, llm_cfg: dict, *, backend=None, transport=None,
    deadline: float | None = None,
) -> tuple[RecommendationSet, Verification]:
    if backend is None:
        try:
            backend = get_backend(llm_cfg, transport)
        except LLMError as exc:
            log.warning("Backend LLM invalide : %s", exc)
            backend = None
    rejected: list[str] = []
    attempts = 0
    if backend is not None:
        max_attempts = max(1, int(llm_cfg.get("max_attempts", 2)))
        payload = build_payload(ctx, score_total, lang)
        feedback = ""
        for attempt in range(1, max_attempts + 1):
            if deadline is not None and time.monotonic() > deadline:   # délai global (BNF1) : on passe au repli
                rejected.append("délai de génération dépassé : repli sur les recommandations déterministes")
                break
            attempts = attempt
            user = "DONNEES:\n" + json.dumps(payload, ensure_ascii=False, indent=1) + feedback
            try:
                raw = backend.complete(SYSTEM_PROMPT, user)
            except LLMError as exc:
                rejected.append(f"modèle indisponible : {exc}")
                break
            try:
                rs = parse_llm_json(raw)
            except (ValueError, ValidationError):
                rejected.append("sortie du modèle non conforme au schéma JSON")
                feedback = "\n\nTa réponse précédente n'était pas un JSON valide conforme au schéma. Réponds uniquement par le JSON."
                continue
            filtered, rej = verify_set(rs, ctx)
            rejected += rej
            if filtered is not None and len(filtered.recommendations) >= min(3, len(rs.recommendations)):
                return filtered, Verification(passed=True, attempts=attempt, rejected=rejected, fallback_used=False, generator=backend.name)
            feedback = "\n\nTa réponse précédente a été rejetée par le contrôle de fidélité : " + " | ".join(rej[:5]) + \
                       "\nCorrige en respectant strictement les règles."
    rs = template_recommendations(ctx, score_total, lang)
    filtered, rej = verify_set(rs, ctx)
    if filtered is None:  # ne devrait pas arriver : le gabarit est construit à partir des données vérifiées
        log.error("Le gabarit déterministe a été rejeté : %s", rej)
        t = _TXT["en" if lang == "en" else "fr"]
        filtered = RecommendationSet(
            summary=t["minimal"], recommendations=[Recommendation(kind="adapter", text=t["minimal"], basis="cv")]
        )
    rejected += [f"(gabarit) {r}" for r in rej]
    return filtered, Verification(
        passed=True, attempts=max(attempts, 1), rejected=rejected,
        fallback_used=backend is not None, generator="template",
    )
