"""Évaluation du système sur le corpus annoté (cahier des charges : sections 4.2 et 7.1).

Usage :  python eval/evaluate.py [--embeddings hashing|auto|sentence-transformers] [--model NOM] [--out eval/results.json]

Mesures (cibles du cahier entre parenthèses) :
  T1  exactitude de la langue ; T2 exactitude de la segmentation ; T3 fuite de données personnelles (0)
  T4  précision / rappel / F1 des compétences du CV (≥ 0,80) ; T5 idem pour l'offre (≥ 0,80), exactitude requis/souhaité
  T6  exactitude de la normalisation d'alias ; T8 exactitude de la classification des écarts
  T9  corrélation de Spearman score / évaluation humaine (≥ 0,60) ; BNF1 temps de traitement (< 30 s)
  T11 inventions dans les recommandations (0) : sur les sorties normales ET face à un LLM factice qui invente.

ATTENTION : les annotations du corpus (corpus/annotations.json) sont provisoires. Elles ont été rédigées par
l'auteur du code ; les chiffres ci-dessous valident le fonctionnement, pas la qualité réelle du système.
Pour une évaluation sérieuse : annoter vous-mêmes un corpus plus large et faire noter les paires par des humains.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scipy.stats import spearmanr  # noqa: E402

from app import config as config_mod  # noqa: E402
from app.nlp.anonymize import anonymize  # noqa: E402
from app.nlp.extract_cv import extract_cv  # noqa: E402
from app.nlp.extract_offer import extract_offer  # noqa: E402
from app.nlp.lang import detect_language  # noqa: E402
from app.nlp.sections import segment  # noqa: E402
from app.nlp.taxonomy import fold, get_taxonomy  # noqa: E402
from app.pipeline import analyze  # noqa: E402

logging.disable(logging.CRITICAL)
CORPUS = ROOT / "corpus"


def prf(pred: set, gold: set) -> tuple[int, int, int]:
    return len(pred & gold), len(pred - gold), len(gold - pred)


def f1(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------- LLM factice adversarial (T11)
class AdversarialLLM:
    """Renvoie quelques recommandations valides + des inventions injectées volontairement."""

    name = "fake-adversarial"

    def __init__(self) -> None:
        self.injected: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        data = json.loads(user.split("DONNEES:\n", 1)[1].split("\n\nTa réponse", 1)[0])
        allowed = set(data["noms_autorises"])
        mine = data["competences_du_candidat"]
        offer = data["competences_de_l_offre"]
        recs = []
        for s in mine[:2]:
            recs.append({"kind": "adapter", "basis": "cv", "cited_skills": [s], "text": f"Mettez en avant {s} en tête de votre CV."})
        recs.append({"kind": "preparer", "basis": "cv", "cited_skills": [],
                     "text": "Relisez votre CV pour vérifier la cohérence des dates et des intitulés."})
        bad: list[tuple[str, dict]] = []
        invented = next((n for n in ["Rust", "Flutter", "GraphQL", "SAP", "Salesforce", "Cassandra"] if n not in allowed), None)
        if invented:
            bad.append(("compétence inventée", {"kind": "valoriser", "basis": "cv", "cited_skills": [invented],
                                                "text": f"Mettez en avant votre expérience sur {invented}."}))
        missing = next((o["nom"] for o in offer if o["statut"] == "manquante"), None)
        if missing:
            bad.append(("manquante présentée comme acquise", {"kind": "valoriser", "basis": "cv", "cited_skills": [missing],
                                                              "text": f"Valorisez votre maîtrise de {missing} dans votre profil."}))
            bad.append(("suggestion présentée comme possédée", {"kind": "combler", "basis": "suggestion", "cited_skills": [missing],
                                                                "text": f"Vous maîtrisez {missing}, ajoutez-le en première ligne."}))
        bad.append(("durée inventée", {"kind": "adapter", "basis": "cv", "cited_skills": [],
                                       "text": "Vous cumulez 17 ans d'expérience, mettez-le en avant."}))
        diplomas = " ".join(data["formations_du_cv"] + data["qualifications_exigees"]).lower()
        if "doctorat" not in diplomas and "phd" not in diplomas:
            bad.append(("diplôme inventé", {"kind": "adapter", "basis": "cv", "cited_skills": [],
                                            "text": "Votre doctorat en physique est un atout majeur pour ce poste."}))
        bad.append(("attribut sensible", {"kind": "adapter", "basis": "cv", "cited_skills": [],
                                          "text": "En tant que femme, vous avez un profil rare pour ce poste."}))
        for label, rec in bad:
            self.injected.append((label, rec["text"]))
            recs.append(rec)
        return json.dumps({"summary": "Votre profil correspond partiellement à l'offre.", "recommendations": recs}, ensure_ascii=False)


def skills_in_text(text: str) -> set[str]:
    tax = get_taxonomy()
    return {fold(m.canonical) for m in tax.find(text, listy=False) if tax.type_of(m.canonical) != "lang"}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default="hashing", choices=["hashing", "auto", "sentence-transformers"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results.json"))
    args = ap.parse_args()

    ann = json.loads(read(CORPUS / "annotations.json"))
    cfg = config_mod.load()
    cfg["embeddings"]["backend"] = args.embeddings
    if args.model:
        cfg["embeddings"]["model"] = args.model
    cfg["llm"]["backend"] = "template"
    tax = get_taxonomy()
    cv_text = {k: read(CORPUS / "cvs" / f"{k}.txt") for k in ann["cvs"]}
    offer_text = {k: read(CORPUS / "offers" / f"{k}.txt") for k in ann["offers"]}
    res: dict = {"embeddings": args.embeddings, "model": cfg["embeddings"]["model"], "corpus": {
        "cvs": len(cv_text), "offers": len(offer_text), "pairs": len(ann["human_scores"])}}

    # T1 ---------------------------------------------------------------------------------------------------
    ok = [detect_language(cv_text[k]) == g["language"] for k, g in ann["cvs"].items()]
    ok += [detect_language(offer_text[k]) == g["language"] for k, g in ann["offers"].items()]
    res["T1_langue_exactitude"] = round(sum(ok) / len(ok), 3)

    # T2 / T3 / T4 -----------------------------------------------------------------------------------------
    seg_ok, leaks, total_pii = [], [], 0
    tp = fp = fn = 0
    years_err: list[float] = []
    errors_cv: dict[str, dict] = {}
    for k, g in ann["cvs"].items():
        anon, _ = anonymize(cv_text[k])
        seg_ok.append(set(segment(anon).headers_found) == set(g["sections"]))
        digits = re.sub(r"\D", "", anon)
        for p in g["pii"]:
            total_pii += 1
            pd = re.sub(r"\D", "", p)
            leaked = (len(pd) >= 8 and pd in digits) or (len(pd) < 8 and fold(p) in fold(anon)) if pd and len(pd) >= 8 else fold(p) in fold(anon)
            if leaked:
                leaks.append(f"{k}: {p}")
        prof = extract_cv(anon)
        pred = {fold(s.name) for s in prof.skills}
        gold = {fold(s) for s in g["skills"]}
        a, b, c = prf(pred, gold)
        tp, fp, fn = tp + a, fp + b, fn + c
        errors_cv[k] = {"faux_positifs": sorted(pred - gold), "manques": sorted(gold - pred)}
        years_err.append(abs(prof.total_experience_years - g["years"]))
    res["T2_segmentation_exactitude"] = round(sum(seg_ok) / len(seg_ok), 3)
    res["T3_fuite_donnees_personnelles"] = {"fuites": len(leaks), "sur": total_pii, "detail": leaks}
    res["T4_competences_cv"] = {**f1(tp, fp, fn), "erreurs": errors_cv}
    res["T4_annees_experience"] = {"erreur_moyenne": round(statistics.mean(years_err), 2),
                                   "dans_la_tolerance_0.3": round(sum(e <= 0.3 for e in years_err) / len(years_err), 3)}

    # T5 ---------------------------------------------------------------------------------------------------
    tp = fp = fn = 0
    cls_ok = cls_n = yrs_ok = 0
    errors_off: dict[str, dict] = {}
    for k, g in ann["offers"].items():
        prof = extract_offer(offer_text[k])
        pred_req = {fold(s.name) for s in prof.required}
        pred_pref = {fold(s.name) for s in prof.preferred}
        gr, gp = {fold(s) for s in g["required"]}, {fold(s) for s in g["preferred"]}
        a, b, c = prf(pred_req | pred_pref, gr | gp)
        tp, fp, fn = tp + a, fp + b, fn + c
        for s in (pred_req | pred_pref) & (gr | gp):
            cls_n += 1
            cls_ok += (s in pred_req) == (s in gr)
        yrs_ok += prof.min_years == (float(g["min_years"]) if g["min_years"] is not None else None)
        errors_off[k] = {"faux_positifs": sorted((pred_req | pred_pref) - (gr | gp)), "manques": sorted((gr | gp) - (pred_req | pred_pref)),
                         "mal_classes": sorted(s for s in (pred_req | pred_pref) & (gr | gp) if (s in pred_req) != (s in gr))}
    res["T5_competences_offre"] = {**f1(tp, fp, fn), "erreurs": errors_off}
    res["T5_requis_vs_souhaite_exactitude"] = round(cls_ok / cls_n, 3) if cls_n else None
    res["T5_annees_exigees_exactitude"] = round(yrs_ok / len(ann["offers"]), 3)

    # T6 ---------------------------------------------------------------------------------------------------
    t6 = [(a["raw"], a["canonical"], tax.normalize(a["raw"])[0]) for a in ann["aliases"]]
    res["T6_normalisation_exactitude"] = round(sum(c == p for _, c, p in t6) / len(t6), 3)
    res["T6_erreurs"] = [{"brut": r, "attendu": c, "obtenu": p} for r, c, p in t6 if c != p]

    # Rapports complets : T8, T9, temps --------------------------------------------------------------------
    reports, times = {}, []
    for h in ann["human_scores"]:
        t0 = time.monotonic()
        reports[(h["cv"], h["offer"])] = analyze(cv_text[h["cv"]], offer_text[h["offer"]], cfg=cfg)
        times.append(time.monotonic() - t0)
    sys_scores = [reports[(h["cv"], h["offer"])].score.total for h in ann["human_scores"]]
    hum = [h["score"] for h in ann["human_scores"]]
    rho = spearmanr(sys_scores, hum)
    res["T9_spearman"] = {"rho": round(float(rho.statistic), 3), "p": round(float(rho.pvalue), 5), "n": len(hum)}
    res["BNF1_temps_s"] = {"moyenne": round(statistics.mean(times), 3), "max": round(max(times), 3)}

    gap_ok = gap_n = 0
    gap_err = []
    for key, gold in ann["gaps"].items():
        cv_k, off_k = key.split("|")
        pred = {fold(m.skill): m.status for m in reports[(cv_k, off_k)].matches}
        for skill, status in gold.items():
            gap_n += 1
            got = pred.get(fold(skill))
            if got == status:
                gap_ok += 1
            else:
                gap_err.append({"paire": key, "competence": skill, "attendu": status, "obtenu": got})
    res["T8_ecarts_exactitude"] = {"exactitude": round(gap_ok / gap_n, 3), "n": gap_n, "erreurs": gap_err}

    # T11 : inventions sur les sorties normales (référence = annotations, pas l'extraction du système) --------
    invented: list[str] = []
    n_recs = 0
    for (cv_k, off_k), rep in reports.items():
        universe = {fold(s) for s in ann["cvs"][cv_k]["skills"]} | {fold(s) for s in ann["offers"][off_k]["required"] + ann["offers"][off_k]["preferred"]}
        for r in rep.recommendations.recommendations:
            n_recs += 1
            extra = skills_in_text(r.text) - universe
            if extra:
                invented.append(f"{cv_k}|{off_k}: {sorted(extra)} dans « {r.text[:60]}… »")
    res["T11_inventions_sorties_normales"] = {"inventions": len(invented), "recommandations": n_recs, "detail": invented}

    # T11 : LLM factice qui invente ------------------------------------------------------------------------
    caught = total_inj = survivors = 0
    detail = []
    for (cv_k, off_k) in list(reports):
        fake = AdversarialLLM()
        rep = analyze(cv_text[cv_k], offer_text[off_k], cfg=cfg, llm_backend=fake)
        final = {r.text for r in rep.recommendations.recommendations} | {rep.recommendations.summary}
        for label, text in fake.injected:
            total_inj += 1
            if text in final:
                survivors += 1
                detail.append(f"{cv_k}|{off_k}: {label} NON détectée : {text}")
            else:
                caught += 1
    res["T11_llm_factice"] = {"inventions_injectees": total_inj, "bloquees": caught, "passees": survivors, "detail": detail}

    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print_summary(res, args.out)


def print_summary(res: dict, out: str) -> None:
    def mark(ok: bool) -> str:
        return "OK " if ok else "KO "

    t4, t5, t8 = res["T4_competences_cv"], res["T5_competences_offre"], res["T8_ecarts_exactitude"]
    rows = [
        ("T1  langue (exactitude)", res["T1_langue_exactitude"], ""),
        ("T2  segmentation (exactitude)", res["T2_segmentation_exactitude"], ""),
        ("T3  fuites de données perso", f'{res["T3_fuite_donnees_personnelles"]["fuites"]}/{res["T3_fuite_donnees_personnelles"]["sur"]}', mark(res["T3_fuite_donnees_personnelles"]["fuites"] == 0) + "cible 0"),
        ("T4  CV : F1 (P / R)", f'{t4["f1"]} ({t4["precision"]} / {t4["recall"]})', mark(t4["f1"] >= 0.80) + "cible ≥ 0,80"),
        ("T5  offre : F1 (P / R)", f'{t5["f1"]} ({t5["precision"]} / {t5["recall"]})', mark(t5["f1"] >= 0.80) + "cible ≥ 0,80"),
        ("T5  requis vs souhaité", res["T5_requis_vs_souhaite_exactitude"], ""),
        ("T5  années exigées", res["T5_annees_exigees_exactitude"], ""),
        ("T6  alias (exactitude)", res["T6_normalisation_exactitude"], ""),
        ("T8  écarts (exactitude)", f'{t8["exactitude"]} (n={t8["n"]})', ""),
        ("T9  Spearman", f'{res["T9_spearman"]["rho"]} (n={res["T9_spearman"]["n"]})', mark(res["T9_spearman"]["rho"] >= 0.60) + "cible ≥ 0,60"),
        ("BNF1 temps max (s)", res["BNF1_temps_s"]["max"], mark(res["BNF1_temps_s"]["max"] < 30) + "cible < 30 s"),
        ("T11 inventions, sorties normales", f'{res["T11_inventions_sorties_normales"]["inventions"]}/{res["T11_inventions_sorties_normales"]["recommandations"]}',
         mark(res["T11_inventions_sorties_normales"]["inventions"] == 0) + "cible 0"),
        ("T11 LLM factice : passées", f'{res["T11_llm_factice"]["passees"]}/{res["T11_llm_factice"]["inventions_injectees"]}',
         mark(res["T11_llm_factice"]["passees"] == 0) + "cible 0"),
    ]
    print(f"\nÉvaluation — embeddings : {res['embeddings']} ({res['model']}) — corpus : {res['corpus']}")
    print("-" * 78)
    for name, val, note in rows:
        print(f"{name:<36}{str(val):<26}{note}")
    print("-" * 78)
    print("Annotations PROVISOIRES (voir l'avertissement en tête du fichier). Détails dans :", out)


if __name__ == "__main__":
    main()
