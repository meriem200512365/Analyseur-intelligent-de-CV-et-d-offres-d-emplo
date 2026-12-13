"""T11 — Vérification automatique de fidélité des recommandations.

Chaque recommandation (et le résumé) est contrôlée contre le CV et l'offre, sans faire confiance au LLM :
  1. toute compétence CITÉE ou MENTIONNÉE dans le texte (détectée par T4 + T6) doit exister dans le CV ou l'offre ;
  2. une recommandation fondée sur le CV (basis = cv) ne peut parler que de compétences réellement présentes dans le CV ;
  3. une suggestion (basis = suggestion) ne peut citer que des compétences que le candidat n'a pas (manquantes / proches) :
     un conseil de développement n'est donc jamais présenté comme une compétence acquise ;
  4. les durées (« 5 ans ») doivent venir du CV ou de l'offre ;
  5. les niveaux de diplôme (« Master », « Bac+5 ») doivent venir du CV ou de l'offre ;
  6. aucune mention d'âge, de genre, de nationalité ou de situation familiale.

Limite connue : le contrôle est lexical et numérique. Il ne comprend pas une négation (« vous n'avez pas de Master ») et
ne détecte pas un nom d'employeur inventé. Un modèle NLI multilingue peut s'ajouter en option (section 7.1, T11).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..nlp.common import _levels
from ..nlp.taxonomy import fold, get_taxonomy
from ..schemas import CVProfile, OfferProfile, Recommendation, RecommendationSet, SkillMatch

_DURATION = re.compile(r"(\d+(?:[.,]\d+)?)\s*(ans?|years?|yrs?|mois|months?)\b", re.I)
_POSSESSION = re.compile(
    r"\b(vous\s+(?:ma[iî]trisez|avez|poss[ée]dez|connaissez|pratiquez)|votre\s+(?:exp[ée]rience|ma[iî]trise|expertise)|"
    r"you\s+(?:have|master|know|already|are\s+proficient)|your\s+(?:experience|expertise|mastery))\b",
    re.I,
)
_DEGREE_TERM = re.compile(
    r"\b(licence\w*|master\w*|mast[eè]re\w*|doctorat\w*|phd|bachelor\w*|mba|ing[ée]nieur\w*|engineer\w*|dut|bts)\b", re.I
)
_SENSITIVE = re.compile(
    r"\b(age|ages|âge|nationalit[ée]|nationality|genre|gender|sexe|homme|femme|man|woman|mari[ée]e?|c[ée]libataire|"
    r"married|single|religion|origine|ethnic\w*|enceinte|pregnan\w*)\b",
    re.I,
)


@dataclass
class Context:
    cv: CVProfile
    offer: OfferProfile
    matches: list[SkillMatch]
    cv_text: str = ""
    possessed: set[str] = field(default_factory=set)       # compétences du CV (forme pliée)
    offer_skills: set[str] = field(default_factory=set)
    not_possessed: set[str] = field(default_factory=set)   # compétences de l'offre manquantes ou proches
    free_names: dict[str, str] = field(default_factory=dict)  # compétences hors taxonomie (forme pliée -> nom)
    allowed_durations: set[float] = field(default_factory=set)
    allowed_levels: set[int] = field(default_factory=set)
    allowed_degree_text: str = ""        # CV + offre
    cv_degree_text: str = ""             # CV seul : une recommandation « basis = cv » ne peut attribuer que ces diplômes
    cv_levels: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        tax = get_taxonomy()
        self.possessed = {fold(s.name) for s in self.cv.skills}
        # les compétences « à valoriser » sont dans le CV : elles sont possédées
        self.offer_skills = {fold(m.skill) for m in self.matches}
        # l'intitulé du poste fait partie de l'offre : une compétence qui y figure (« Développeur Python ») est autorisée
        self.offer_skills |= {fold(m.canonical) for m in tax.find(self.offer.title, listy=False)}
        self.not_possessed = {fold(m.skill) for m in self.matches if m.status in ("manquante", "proche")} - self.possessed
        for s in [*self.cv.skills, *self.offer.required, *self.offer.preferred]:
            if not s.in_taxonomy:
                self.free_names[fold(s.name)] = s.name
        years = self.cv.total_experience_years
        self.allowed_durations = {years, round(years), float(int(years)), float(int(years) + 1)}
        if self.offer.min_years:
            self.allowed_durations.add(float(self.offer.min_years))
        for e in self.cv.experiences:
            self.allowed_durations.add(float(e.months))
            self.allowed_durations.add(round(e.months / 12, 1))
        for m in _DURATION.finditer(self.cv_text + "\n" + "\n".join(self.offer.missions + self.offer.qualifications)):
            self.allowed_durations.add(float(m.group(1).replace(",", ".")))
        cv_levels = [lv for e in self.cv.education for lv in _levels(e)]
        offer_levels = [lv for q in self.offer.qualifications for lv in _levels(q)]
        self.allowed_levels = set(cv_levels) | set(offer_levels)
        self.cv_levels = set(cv_levels)
        self.cv_degree_text = fold("\n".join([self.cv_text, *self.cv.education]))
        self.allowed_degree_text = fold("\n".join([self.cv_text, *self.cv.education, *self.offer.qualifications]))
        _ = tax  # taxonomie chargée une fois


def _normalize(name: str) -> str:
    canon, _, _ = get_taxonomy().normalize(name)
    return fold(canon or name)


def mentioned_skills(text: str, ctx: Context) -> set[str]:
    """Compétences (formes pliées) que le texte évoque, hors langues parlées."""
    tax = get_taxonomy()
    out = {fold(m.canonical) for m in tax.find(text, listy=False) if tax.type_of(m.canonical) != "lang"}
    f = fold(text)
    for folded in ctx.free_names:
        if re.search(rf"(?<![a-z0-9+#]){re.escape(folded)}(?![a-z0-9+#])", f):
            out.add(folded)
    return out


def verify_text(text: str, ctx: Context, *, basis: str = "cv", cited: list[str] | None = None, kind: str = "") -> list[str]:
    problems: list[str] = []
    cited_norm = {_normalize(c) for c in (cited or [])}
    mentioned = mentioned_skills(text, ctx)
    universe = ctx.possessed | ctx.offer_skills

    # 1. compétences hors CV et offre
    for name in sorted((mentioned | cited_norm) - universe):
        problems.append(f"compétence absente du CV et de l'offre : « {name} »")

    # 2/3. cohérence des statuts
    if basis == "cv":
        for name in sorted((mentioned | cited_norm) & ctx.not_possessed):
            problems.append(f"« {name} » n'est pas dans le CV mais est présentée comme acquise")
    else:  # suggestion : ne cite que ce que le candidat n'a pas
        for name in sorted(cited_norm & ctx.possessed):
            problems.append(f"« {name} » est déjà dans le CV : ce n'est pas une suggestion de développement")
        # une phrase qui évoque une compétence à acquérir ne doit pas affirmer que le candidat la possède
        for sentence in re.split(r"(?<=[.!?;])\s+", text):
            if _POSSESSION.search(sentence) and mentioned_skills(sentence, ctx) & cited_norm:
                problems.append("une compétence à acquérir est présentée comme possédée")
                break
    if kind == "combler" and basis != "suggestion":
        problems.append("un conseil de développement doit avoir le statut « suggestion »")
    if kind == "valoriser" and basis != "cv":
        problems.append("une mise en valeur doit s'appuyer sur le CV")

    # 4. durées
    for m in _DURATION.finditer(text):
        val = float(m.group(1).replace(",", "."))
        if all(abs(val - a) > 0.05 for a in ctx.allowed_durations):
            problems.append(f"durée non présente dans le CV ni dans l'offre : « {m.group(0)} »")

    # 5. diplômes
    levels_ok = ctx.cv_levels if basis == "cv" else ctx.allowed_levels
    degree_text = ctx.cv_degree_text if basis == "cv" else ctx.allowed_degree_text
    for lv in _levels(text):
        if lv not in levels_ok:
            problems.append(f"niveau de diplôme non présent dans le CV ni dans l'offre : Bac+{lv}")

    for m in _DEGREE_TERM.finditer(text):
        stem = re.match(r"[a-z]+", fold(m.group(0)))
        if stem and stem.group(0)[:6] not in degree_text:
            problems.append(f"diplôme non présent dans le CV ni dans l'offre : « {m.group(0)} »")

    # 6. attributs sensibles
    if _SENSITIVE.search(text):
        problems.append("mention d'un attribut sensible (âge, genre, nationalité...)")
    return problems


def verify_recommendation(rec: Recommendation, ctx: Context) -> list[str]:
    return verify_text(rec.text, ctx, basis=rec.basis, cited=rec.cited_skills, kind=rec.kind)


def verify_set(rs: RecommendationSet, ctx: Context) -> tuple[RecommendationSet | None, list[str]]:
    """Retourne (ensemble filtré des recommandations valides | None si le résumé est rejeté, motifs de rejet)."""
    rejected: list[str] = []
    summary_problems = verify_text(rs.summary, ctx, basis="cv")
    if summary_problems:
        rejected.append(f"résumé rejeté : {'; '.join(summary_problems)}")
        return None, rejected
    kept: list[Recommendation] = []
    for rec in rs.recommendations:
        problems = verify_recommendation(rec, ctx)
        if problems:
            rejected.append(f"« {rec.text[:70]}… » rejetée : {'; '.join(problems)}")
        else:
            kept.append(rec)
    if not kept:
        return None, rejected
    return RecommendationSet(summary=rs.summary, recommendations=kept), rejected
