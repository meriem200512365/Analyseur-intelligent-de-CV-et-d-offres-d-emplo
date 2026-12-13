"""Schémas Pydantic : profils extraits, résultats de comparaison, rapport, sortie du LLM."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

SkillType = Literal["tech", "soft", "tool", "lang"]
Status = Literal["acquise", "proche", "manquante", "a_valoriser"]


class Skill(BaseModel):
    name: str                      # forme canonique (T6)
    raw: str = ""                  # forme trouvée dans le texte
    type: SkillType = "tech"
    in_taxonomy: bool = True
    section: Optional[str] = None  # section du CV où elle a été trouvée
    importance: Literal["required", "preferred"] = "required"  # utile pour l'offre


class Experience(BaseModel):
    title: str = ""
    period: str = ""
    months: int = 0
    text: str = ""


class CVProfile(BaseModel):
    language: str = "fr"
    sections_found: list[str] = []
    skills: list[Skill] = []
    experiences: list[Experience] = []
    education: list[str] = []
    certifications: list[str] = []
    projects: list[str] = []
    languages_spoken: list[str] = []
    total_experience_years: float = 0.0
    evidence: dict[str, str] = {}   # compétence canonique -> extrait du CV qui la prouve
    warnings: list[str] = []


class OfferProfile(BaseModel):
    language: str = "fr"
    title: str = ""
    required: list[Skill] = []
    preferred: list[Skill] = []
    min_years: Optional[float] = None
    qualifications: list[str] = []
    missions: list[str] = []
    warnings: list[str] = []


class SkillMatch(BaseModel):
    skill: str
    requirement: Literal["required", "preferred"]
    status: Status
    similarity: float
    matched_with: Optional[str] = None   # compétence du CV qui a servi de rapprochement
    evidence: Optional[str] = None       # extrait du CV (acquise / à valoriser)


class ScoreFactor(BaseModel):
    key: str
    label: str
    value: float          # 0..1
    weight: float
    points: float         # contribution au score sur 100
    explanation: str


class Score(BaseModel):
    total: float
    factors: list[ScoreFactor]
    disclaimer: str


class Recommendation(BaseModel):
    kind: Literal["valoriser", "adapter", "combler", "preparer"]
    text: str = Field(min_length=10, max_length=600)
    cited_skills: list[str] = []
    # cv : s'appuie sur ce que le candidat possède ; suggestion : à acquérir (jamais présenté comme acquis)
    basis: Literal["cv", "suggestion"] = "cv"


class RecommendationSet(BaseModel):
    summary: str = Field(min_length=10, max_length=700)
    recommendations: list[Recommendation] = Field(min_length=1, max_length=12)


class Verification(BaseModel):
    passed: bool
    attempts: int
    rejected: list[str] = []
    fallback_used: bool = False
    generator: str = "template"


class Report(BaseModel):
    id: str
    created_at: str
    cv_language: str
    offer_language: str
    cv: CVProfile
    offer: OfferProfile
    matches: list[SkillMatch]
    score: Score
    strengths: list[str]
    recommendations: RecommendationSet
    verification: Verification
    warnings: list[str] = []
    timings_s: dict[str, float] = {}
