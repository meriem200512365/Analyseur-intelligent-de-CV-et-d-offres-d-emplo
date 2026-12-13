"""BF10 — Export du rapport d'analyse au format PDF (reportlab)."""
from __future__ import annotations

import io
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .schemas import Report

STATUS_LABEL = {
    "fr": {"acquise": "Acquise", "a_valoriser": "À valoriser", "proche": "Proche", "manquante": "Manquante"},
    "en": {"acquise": "Acquired", "a_valoriser": "To highlight", "proche": "Close", "manquante": "Missing"},
}
STATUS_COLOR = {"acquise": "#1f7a4d", "a_valoriser": "#8a6100", "proche": "#2a5db0", "manquante": "#b3261e"}
T = {
    "fr": {
        "title": "Rapport d'analyse CV / offre", "score": "Score indicatif de compatibilité", "factors": "Décomposition du score",
        "factor": "Facteur", "weight": "Poids", "points": "Points", "detail": "Détail", "skills": "Compétences de l'offre",
        "skill": "Compétence", "req": "Exigence", "status": "Statut", "required": "requise", "preferred": "souhaitée",
        "strengths": "Points forts", "own": "À mettre en avant (fondé sur votre CV)",
        "grow": "Pistes de développement (suggestions — NON acquises)", "verif": "Vérification de fidélité",
        "verif_txt": "Chaque recommandation a été comparée au contenu du CV et de l'offre. Générateur : {gen}. Tentatives : {n}.",
        "job": "Poste visé", "date": "Date", "warn": "Avertissements", "none": "Aucune.",
        "footer": "Estimation indicative — ne constitue pas une décision de recrutement.",
    },
    "en": {
        "title": "CV / job posting analysis report", "score": "Indicative compatibility score", "factors": "Score breakdown",
        "factor": "Factor", "weight": "Weight", "points": "Points", "detail": "Detail", "skills": "Job skills",
        "skill": "Skill", "req": "Requirement", "status": "Status", "required": "required", "preferred": "preferred",
        "strengths": "Strengths", "own": "To highlight (based on your CV)",
        "grow": "Growth ideas (suggestions — NOT acquired)", "verif": "Faithfulness check",
        "verif_txt": "Every recommendation was checked against the CV and the job posting. Generator: {gen}. Attempts: {n}.",
        "job": "Target role", "date": "Date", "warn": "Warnings", "none": "None.",
        "footer": "Indicative estimate — not a hiring decision.",
    },
}


def build_pdf(report: Report) -> bytes:
    lang = "en" if report.cv_language == "en" else "fr"
    t = T[lang]
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=19, leading=23, alignment=0, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=12, spaceAfter=5, textColor=colors.HexColor("#1b3a57"))
    big = ParagraphStyle("big", parent=ss["Title"], fontSize=34, leading=38, alignment=0, textColor=colors.HexColor("#1b3a57"))
    P = lambda txt, st=body: Paragraph(escape(str(txt)), st)  # noqa: E731

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title=t["title"], author="Analyseur de CV")
    story = [P(t["title"], h1), P(f"{t['job']} : {report.offer.title or '—'}  ·  {t['date']} : {report.created_at[:10]}", small),
             Spacer(1, 8), P(t["score"], h2), Paragraph(f"{report.score.total:g}<font size=14> / 100</font>", big),
             Spacer(1, 3), P(report.score.disclaimer, small)]

    story.append(P(t["factors"], h2))
    rows = [[t["factor"], t["weight"], t["points"], t["detail"]]]
    for f in report.score.factors:
        rows.append([P(f.label), f"{f.weight * 100:.0f} %", f"{f.points:g}", P(f.explanation, small)])
    tb = Table(rows, colWidths=[3.6 * cm, 1.6 * cm, 1.6 * cm, 10.2 * cm], repeatRows=1)
    tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef4")), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c9d3dc")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(tb)

    story.append(P(t["skills"], h2))
    rows = [[t["skill"], t["req"], t["status"]]]
    for m in report.matches:
        label = STATUS_LABEL[lang][m.status]
        extra = f" ({m.matched_with})" if m.matched_with and m.status == "proche" else ""
        rows.append([P(m.skill), t["required"] if m.requirement == "required" else t["preferred"],
                     Paragraph(f'<font color="{STATUS_COLOR[m.status]}"><b>{escape(label + extra)}</b></font>', body)])
    tb = Table(rows, colWidths=[7 * cm, 3.5 * cm, 6.5 * cm], repeatRows=1)
    tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef4")), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c9d3dc")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(tb)

    if report.strengths:
        story.append(P(t["strengths"], h2))
        story += [P("• " + s) for s in report.strengths]

    story.append(P(report.recommendations.summary, body))
    own = [r for r in report.recommendations.recommendations if r.basis == "cv"]
    grow = [r for r in report.recommendations.recommendations if r.basis == "suggestion"]
    if own:
        story.append(P(t["own"], h2))
        story += [P("• " + r.text) for r in own]
    if grow:
        story.append(P(t["grow"], h2))
        story += [P("• " + r.text) for r in grow]

    story.append(P(t["verif"], h2))
    story.append(P(t["verif_txt"].format(gen=report.verification.generator, n=report.verification.attempts), small))
    story.append(P(t["warn"], h2))
    story += [P("• " + w, small) for w in report.warnings] or [P(t["none"], small)]

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(2 * cm, 1.1 * cm, t["footer"])
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"{doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
