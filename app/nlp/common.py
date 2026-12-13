"""Utilitaires partagés : dates, durées d'expérience, niveaux de diplôme, années exigées."""
from __future__ import annotations

import re
from datetime import date

from .taxonomy import fold

_MONTHS = {
    "janvier": 1, "janv": 1, "jan": 1, "january": 1, "fevrier": 2, "fev": 2, "feb": 2, "february": 2, "mars": 3,
    "mar": 3, "march": 3, "avril": 4, "avr": 4, "apr": 4, "april": 4, "mai": 5, "may": 5, "juin": 6, "jun": 6,
    "june": 6, "juillet": 7, "juil": 7, "jul": 7, "july": 7, "aout": 8, "aug": 8, "august": 8, "septembre": 9,
    "sept": 9, "sep": 9, "september": 9, "octobre": 10, "oct": 10, "october": 10, "novembre": 11, "nov": 11,
    "november": 11, "decembre": 12, "dec": 12, "december": 12,
}
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_POINT = rf"(?:(?:{_MONTH_NAMES})\.?\s+)?(?:19|20)\d{{2}}|(?:0?[1-9]|1[0-2])\s*[/.-]\s*(?:19|20)\d{{2}}"
_NOW = r"pr[ée]sent|present|aujourd'hui|aujourd’hui|now|actuel|actuellement|current|en cours|ongoing|date"
DATE_RANGE = re.compile(
    rf"(?P<s>{_POINT})\s*(?:-|–|—|to|à|a|au|jusqu'à|jusqu'a|jusqu’à|until)\s*(?P<e>{_POINT}|{_NOW})", re.I
)


def _point(token: str, default_month: int) -> tuple[int, int, bool]:
    """-> (année, mois, mois_connu)"""
    f = fold(token).strip()
    if re.fullmatch(_NOW, f, re.I):
        t = date.today()
        return t.year, t.month, True
    m = re.match(r"(\d{1,2})\s*[/.-]\s*((?:19|20)\d{2})", f)
    if m:
        return int(m.group(2)), int(m.group(1)), True
    m = re.match(rf"({_MONTH_NAMES})\.?\s+((?:19|20)\d{{2}})", f)
    if m:
        return int(m.group(2)), _MONTHS[m.group(1)], True
    m = re.search(r"((?:19|20)\d{2})", f)
    return (int(m.group(1)), default_month, False) if m else (date.today().year, default_month, False)


def parse_range(match: re.Match) -> tuple[int, int, int]:
    """-> (index_mois_début, index_mois_fin, nb_mois), index = année*12 + mois."""
    y1, m1, k1 = _point(match.group("s"), 1)
    y2, m2, k2 = _point(match.group("e"), 12)
    start = y1 * 12 + m1
    end = y2 * 12 + m2
    if not (k1 and k2):  # années seules : on ne compte pas l'année de fin en entier
        end = y2 * 12 + (m2 if k2 else 6)
        start = y1 * 12 + (m1 if k1 else 6)
    months = max(end - start, 0)
    if months == 0:
        months = 1
    return start, start + months, months


def union_months(intervals: list[tuple[int, int]]) -> int:
    """Nombre de mois couverts par l'union des intervalles (évite de compter deux fois les chevauchements)."""
    total, cur_end = 0, None
    for s, e in sorted(intervals):
        if cur_end is None or s > cur_end:
            total += e - s
            cur_end = e
        elif e > cur_end:
            total += e - cur_end
            cur_end = e
    return total


# ---------------------------------------------------------------- diplômes
def _levels(text: str) -> list[int]:
    f = fold(text)
    levels: list[int] = [int(m.group(1)) for m in re.finditer(r"bac\s*\+\s*(\d)", f)]
    if re.search(r"\b(doctorat|phd|ph\.d|doctorate)\b", f):
        levels.append(8)
    if re.search(r"\b(master|mastere|ingenieur|engineer|engineering degree|mba|msc|m2|cycle ingenieur)\b", f):
        levels.append(5)
    if re.search(r"\b(licence|license|bachelor|bsc|licence pro)\b", f):
        levels.append(3)
    if re.search(r"\b(dut|bts|deug|deust|associate|technicien superieur|classes? preparatoires?|cpge)\b", f):
        levels.append(2)
    return levels


def education_level(text: str) -> int | None:
    """Niveau en années après le bac : Bac+2 -> 2, Licence -> 3, Master/Ingénieur -> 5, Doctorat -> 8."""
    lv = _levels(text)
    return max(lv) if lv else None


def required_education_level(text: str) -> int | None:
    """Niveau minimal exigé : le plus bas des niveaux cités (« Bac+3 à Bac+5 » -> 3)."""
    lv = _levels(text)
    return min(lv) if lv else None


_YEARS_A = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:(?:à|a|-|to)\s*\d{1,2}\s*)?(?:ans?|years?|yrs?)\s*"
    r"(?:d['’\s]*(?:exp[ée]rience|exp)|of\s+(?:[\w-]+\s+){0,3}experience|(?:[\w-]+\s+){0,2}experience|minimum)",
    re.I,
)
_YEARS_B = re.compile(
    r"exp[ée]rience\s+(?:de\s+|d['’]\s*|of\s+)?(?:minimum\s+|at least\s+|min\.?\s+)?(\d{1,2})\s*\+?\s*(?:ans?|years?)", re.I
)


def required_years(text: str) -> float | None:
    vals = [int(m.group(1)) for m in _YEARS_A.finditer(text)] + [int(m.group(1)) for m in _YEARS_B.finditer(text)]
    vals = [v for v in vals if 0 < v <= 30]
    return float(min(vals)) if vals else None
