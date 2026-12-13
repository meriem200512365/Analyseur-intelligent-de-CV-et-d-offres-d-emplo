"""Taxonomie de compétences, détection dans le texte (T4) et normalisation (T6).

La taxonomie est lue dans data/skills_*.txt. Elle joue le rôle de la liste ESCO + liste
complémentaire du cahier des charges : on peut la remplacer par un export ESCO sans toucher au code.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

_PUNCT_MAP = {"’": "'", "‘": "'", "–": "-", "—": "-", "œ": "o", "æ": "a", " ": " "}


def fold(text: str) -> str:
    """Minuscule + suppression des accents, en conservant la longueur (offsets alignés)."""
    out = []
    for ch in text:
        ch = _PUNCT_MAP.get(ch, ch)
        d = unicodedata.normalize("NFKD", ch)
        base = next((c for c in d if not unicodedata.combining(c)), ch)
        out.append(base.lower() if len(base.lower()) == 1 else base)
    return "".join(out)


@dataclass
class Entry:
    name: str
    type: str
    families: list[str]
    aliases: list[str] = field(default_factory=list)


@dataclass
class Mention:
    canonical: str
    raw: str
    start: int
    end: int


_SEPARATORS = re.compile(r"[,;|•·/]")


def is_listy(line: str) -> bool:
    """Ligne qui ressemble à une liste de compétences (virgules, puces, barres)."""
    return len(_SEPARATORS.findall(line)) >= 2 or bool(re.match(r"^\s*[-•*▪●◦]\s*\S+", line) and len(line) < 60)


class Taxonomy:
    def __init__(self, files: list[Path] | None = None):
        self.entries: dict[str, Entry] = {}
        for f in files or sorted(DATA_DIR.glob("skills_*.txt")):
            self._load(f)
        self.alias_index: dict[str, str] = {}
        self.ambiguous: dict[str, str] = {}
        for e in self.entries.values():
            for a in {e.name, *e.aliases}:
                fa = fold(a).strip()
                if not fa:
                    continue
                if len(fa) <= 2:
                    self.ambiguous[fa] = e.name
                else:
                    self.alias_index.setdefault(fa, e.name)
        keys = sorted(self.alias_index, key=len, reverse=True)
        pattern = "|".join(re.escape(k) for k in keys)
        self._regex = re.compile(rf"(?<![a-z0-9+#])(?:{pattern})(?![a-z0-9+#])")
        self._fuzzy_keys = [k for k in self.alias_index if len(k) >= 5]

    def _load(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 4:
                continue
            name, typ, fams, aliases = parts[0], parts[1], parts[2], parts[3]
            self.entries[name] = Entry(
                name=name,
                type=typ,
                families=[f for f in fams.split(",") if f],
                aliases=[a.strip() for a in aliases.split(";") if a.strip()],
            )

    # ------------------------------------------------------------------ accès
    def type_of(self, canonical: str) -> str:
        e = self.entries.get(canonical)
        return e.type if e else "tech"

    def families_of(self, canonical: str) -> list[str]:
        e = self.entries.get(canonical)
        return e.families if e else []

    def names(self) -> list[str]:
        return list(self.entries)

    # ----------------------------------------------------------- détection (T4)
    def find(self, text: str, listy: bool | None = None) -> list[Mention]:
        """Repère les compétences de la taxonomie dans `text` (PhraseMatcher maison)."""
        if listy is None:
            listy = is_listy(text)
        folded = fold(text)
        found: list[Mention] = []
        for m in self._regex.finditer(folded):
            found.append(Mention(self.alias_index[m.group(0)], text[m.start():m.end()], m.start(), m.end()))
        # alias très courts (R, C, Go, JS, ML...) : seulement dans un contexte de liste ou écrits en capitales
        for alias, canon in self.ambiguous.items():
            if len(alias) == 1 or canon in ("Go",):
                if not listy:
                    continue
                pat = rf"(?<![\w+#.-]){re.escape(canon)}(?![\w+#-])"
                for m in re.finditer(pat, text):
                    found.append(Mention(canon, m.group(0), m.start(), m.end()))
            else:
                if listy:
                    pat, flags = rf"(?<![\w+#.-]){re.escape(alias)}(?![\w+#-])", re.IGNORECASE
                else:
                    pat, flags = rf"(?<![\w+#.-]){re.escape(alias.upper())}(?![\w+#-])", 0
                for m in re.finditer(pat, text, flags):
                    found.append(Mention(canon, m.group(0), m.start(), m.end()))
        # dédoublonnage : on garde la mention la plus longue quand deux se chevauchent
        found.sort(key=lambda x: (x.start, -(x.end - x.start)))
        result: list[Mention] = []
        last_end = -1
        for mt in found:
            if mt.start >= last_end:
                result.append(mt)
                last_end = mt.end
        return result

    # ----------------------------------------------------- normalisation (T6)
    def normalize(self, raw: str, semantic_fn=None) -> tuple[str | None, str, float]:
        """Compétence brute -> (canonique | None, méthode, score).

        1. dictionnaire d'alias ; 2. RapidFuzz ; 3. plus proche voisin par embeddings (optionnel).
        """
        f = fold(raw).strip(" .,:;-–•*\t")
        f = re.sub(r"\b(v|version)?\s?\d+(\.\d+)*\+?$", "", f).strip()  # « Python 3.11 » -> « python »
        if not f:
            return None, "vide", 0.0
        if f in self.alias_index:
            return self.alias_index[f], "alias", 1.0
        if f in self.ambiguous:  # « JS », « R »... : la normalisation ne s'applique qu'à des items déjà jugés compétences
            return self.ambiguous[f], "alias", 1.0
        if len(f) >= 5:
            hit = process.extractOne(f, self._fuzzy_keys, scorer=fuzz.ratio, score_cutoff=88)
            if hit:
                return self.alias_index[hit[0]], "fuzzy", hit[1] / 100.0
        if semantic_fn is not None:
            res = semantic_fn(raw)
            if res:
                return res[0], "embedding", float(res[1])
        return None, "inconnu", 0.0


@lru_cache(maxsize=1)
def get_taxonomy() -> Taxonomy:
    return Taxonomy()
