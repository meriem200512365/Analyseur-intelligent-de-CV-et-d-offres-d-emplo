"""BF1 — Import du CV (PDF, DOCX, texte) avec contrôle du format et de la taille ; gestion d'erreurs (section 6.2).

Les fichiers sont traités en mémoire et jamais conservés. Les cas d'exception renvoient un message clair, jamais une trace technique.
"""
from __future__ import annotations

import io
import re
import zipfile

ALLOWED = {".pdf", ".docx", ".txt", ".md"}


class UserError(Exception):
    """Erreur affichable telle quelle à l'utilisateur ; `retry` indique qu'il peut réessayer."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def _ext(filename: str) -> str:
    m = re.search(r"(\.[A-Za-z0-9]+)$", filename or "")
    return m.group(1).lower() if m else ""


def extract_text(filename: str, data: bytes, max_mb: float = 5) -> tuple[str, list[str]]:
    """Retourne (texte, avertissements)."""
    ext = _ext(filename)
    if not data:
        raise UserError("empty_file", "Le fichier est vide. Choisissez un autre fichier ou collez le texte de votre CV.")
    if len(data) > max_mb * 1024 * 1024:
        raise UserError("file_too_large", f"Le fichier dépasse {max_mb:g} Mo. Réduisez-le ou collez le texte de votre CV.", 413)
    if ext not in ALLOWED:
        raise UserError("unsupported_format", "Format non pris en charge. Importez un PDF, un DOCX ou un fichier texte.", 415)

    warnings: list[str] = []
    if ext == ".pdf":
        text = _pdf(data)
    elif ext == ".docx":
        text = _docx(data)
    else:
        text = _plain(data)

    text = re.sub(r"[ \t]+\n", "\n", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 30:
        raise UserError(
            "no_text",
            "Aucun texte exploitable dans ce fichier (document scanné ou image ? la reconnaissance de caractères n'est pas "
            "prise en charge dans cette version). Collez le texte de votre CV pour continuer.",
            422,
        )
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) > 40 and sum(len(ln) for ln in lines) / len(lines) < 22:
        warnings.append(
            "La mise en page de ce CV (colonnes, tableaux) semble avoir fragmenté le texte : l'extraction peut être "
            "peu fiable. Vérifiez le texte ci-dessous et corrigez-le si besoin."
        )
    return text, warnings


def _pdf(data: bytes) -> str:
    if not data.startswith(b"%PDF"):
        raise UserError("corrupt_file", "Ce fichier n'est pas un PDF valide ou il est illisible.", 422)
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UserError("encrypted_file", "Ce PDF est protégé par un mot de passe. Retirez la protection et réessayez.", 422)
        return "\n".join((page.extract_text() or "") for page in reader.pages[:12])
    except UserError:
        raise
    except Exception:
        raise UserError("corrupt_file", "Ce fichier PDF est illisible. Essayez un autre export ou collez le texte de votre CV.", 422)


def _docx(data: bytes) -> str:
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise UserError("corrupt_file", "Ce fichier n'est pas un DOCX valide ou il est illisible.", 422)
    try:
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                cells = []
                for cell in row.cells:
                    if cell.text not in cells:
                        cells.append(cell.text)
                parts.append("  ".join(c.replace("\n", " ") for c in cells))
        return "\n".join(parts)
    except Exception:
        raise UserError("corrupt_file", "Ce fichier DOCX est illisible. Essayez un autre export ou collez le texte de votre CV.", 422)


def _plain(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise UserError("corrupt_file", "Le fichier texte est illisible.", 422)
