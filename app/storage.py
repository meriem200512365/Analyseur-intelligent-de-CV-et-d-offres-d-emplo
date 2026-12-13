"""Stockage : historique (BF13, avec accord), journaux d'administration (BF11), avis utilisateurs, purge (BNF3).

Règles de confidentialité :
  * le fichier du CV n'est jamais conservé : il est traité en mémoire puis libéré (au-delà de 1 Mo, le serveur web le
    place brièvement dans le dossier temporaire du système, supprimé à la fin de la requête). Par précaution, le dossier
    temporaire est balayé au démarrage puis chaque heure : tout fichier de plus de `purge_after_hours` heures (24 h par
    défaut) y est supprimé (BNF3) ;
  * un rapport n'est mémorisé que si l'utilisateur a coché l'accord d'historique ; il ne contient ni le texte brut du
    CV, ni nom, ni coordonnées (anonymisés avant extraction) ;
  * l'utilisateur peut supprimer une analyse ou tout son historique à tout moment ;
  * les journaux ne contiennent aucun contenu de CV ni d'offre : seulement des événements techniques.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import config as config_mod

_lock = threading.Lock()
HISTORY_RETENTION_DAYS = 30


def _db_path() -> Path:
    config_mod.RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    return config_mod.RUNTIME_DIR / "app.sqlite3"


@contextmanager
def db():
    with _lock:
        con = sqlite3.connect(_db_path(), timeout=10)
        con.row_factory = sqlite3.Row
        try:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS history(
                    id TEXT PRIMARY KEY, client TEXT NOT NULL, created_at TEXT NOT NULL,
                    title TEXT, score REAL, report_json TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS idx_history_client ON history(client, created_at);
                CREATE TABLE IF NOT EXISTS logs(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, level TEXT NOT NULL,
                    event TEXT NOT NULL, detail TEXT);
                CREATE TABLE IF NOT EXISTS feedback(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, report_id TEXT, rating INTEGER NOT NULL,
                    comment TEXT);
                """
            )
            yield con
            con.commit()
        finally:
            con.close()


def client_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------ historique
def save_report(client_token: str, report: dict) -> None:
    with db() as con:
        con.execute(
            "INSERT OR REPLACE INTO history(id, client, created_at, title, score, report_json) VALUES(?,?,?,?,?,?)",
            (report["id"], client_hash(client_token), report["created_at"], report["offer"].get("title", "")[:120],
             report["score"]["total"], json.dumps(report, ensure_ascii=False)),
        )


def list_history(client_token: str) -> list[dict]:
    with db() as con:
        rows = con.execute(
            "SELECT id, created_at, title, score FROM history WHERE client=? ORDER BY created_at DESC LIMIT 100",
            (client_hash(client_token),),
        ).fetchall()
    return [dict(r) for r in rows]


def get_report(client_token: str, report_id: str) -> dict | None:
    with db() as con:
        row = con.execute(
            "SELECT report_json FROM history WHERE id=? AND client=?", (report_id, client_hash(client_token))
        ).fetchone()
    return json.loads(row["report_json"]) if row else None


def delete_report(client_token: str, report_id: str) -> bool:
    with db() as con:
        cur = con.execute("DELETE FROM history WHERE id=? AND client=?", (report_id, client_hash(client_token)))
        return cur.rowcount > 0


def delete_all(client_token: str) -> int:
    with db() as con:
        return con.execute("DELETE FROM history WHERE client=?", (client_hash(client_token),)).rowcount


# --------------------------------------------------------------------- journaux et avis
def log_event(level: str, event: str, detail: str = "") -> None:
    try:
        with db() as con:
            con.execute("INSERT INTO logs(ts, level, event, detail) VALUES(?,?,?,?)", (_now(), level.upper(), event, detail[:500]))
    except sqlite3.Error:
        pass  # la journalisation ne doit jamais faire échouer une analyse


def read_logs(level: str | None = None, limit: int = 100) -> list[dict]:
    q, args = "SELECT ts, level, event, detail FROM logs", []
    if level:
        q += " WHERE level=?"
        args.append(level.upper())
    q += " ORDER BY id DESC LIMIT ?"
    args.append(max(1, min(limit, 500)))
    with db() as con:
        return [dict(r) for r in con.execute(q, args).fetchall()]


def add_feedback(report_id: str, rating: int, comment: str = "") -> None:
    with db() as con:
        con.execute("INSERT INTO feedback(ts, report_id, rating, comment) VALUES(?,?,?,?)",
                    (_now(), report_id[:32], int(rating), comment[:500]))


def stats() -> dict:
    with db() as con:
        n_hist = con.execute("SELECT COUNT(*) c FROM history").fetchone()["c"]
        n_err = con.execute("SELECT COUNT(*) c FROM logs WHERE level='ERROR'").fetchone()["c"]
        n_an = con.execute("SELECT COUNT(*) c FROM logs WHERE event='analysis_ok'").fetchone()["c"]
        fb = con.execute("SELECT COUNT(*) c, AVG(rating) a FROM feedback").fetchone()
    return {
        "analyses_ok": n_an, "errors": n_err, "history_rows": n_hist,
        "feedback_count": fb["c"], "feedback_avg": round(fb["a"], 2) if fb["a"] is not None else None,
    }


# ----------------------------------------------------------------------------------- purge
def tmp_dir() -> Path:
    d = config_mod.RUNTIME_DIR / "tmp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def purge(max_age_hours: float = 24) -> dict:
    """Supprime les fichiers temporaires de plus de `max_age_hours` et les historiques arrivés à échéance."""
    removed_files = 0
    cutoff = time.time() - max_age_hours * 3600
    for f in tmp_dir().iterdir():
        try:
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink()
                removed_files += 1
        except OSError:
            pass
    limit = (datetime.now(timezone.utc) - timedelta(days=HISTORY_RETENTION_DAYS)).isoformat(timespec="seconds")
    with db() as con:
        removed_rows = con.execute("DELETE FROM history WHERE created_at < ?", (limit,)).rowcount
        con.execute("DELETE FROM logs WHERE ts < ?", ((datetime.now(timezone.utc) - timedelta(days=90)).isoformat(timespec="seconds"),))
    return {"files": removed_files, "history_rows": removed_rows}
