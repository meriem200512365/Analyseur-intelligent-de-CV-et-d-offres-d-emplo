"""API FastAPI + interface web. Lancement : uvicorn app.main:app  (voir README.md)."""
from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config as config_mod
from . import storage
from .llm.backends import LLMError, get_backend
from .nlp import embeddings
from .parsing import UserError, extract_text
from .pipeline import analyze
from .report_pdf import build_pdf
from .schemas import Report

log = logging.getLogger("cva.api")
STATIC = Path(__file__).parent / "static"
COOKIE = "cva_client"


def _purge_loop() -> None:
    while True:
        try:
            hours = float(config_mod.load()["privacy"]["purge_after_hours"])
            res = storage.purge(hours)
            if res["files"] or res["history_rows"]:
                storage.log_event("INFO", "purge", str(res))
        except Exception:  # noqa: BLE001 - la purge ne doit jamais arrêter le serveur
            pass
        time.sleep(3600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    storage.purge(float(config_mod.load()["privacy"]["purge_after_hours"]))   # balayage au démarrage
    threading.Thread(target=_purge_loop, daemon=True, name="purge").start()
    yield


app = FastAPI(title="Analyseur intelligent de CV et d'offres d'emploi", version="1.0.0", lifespan=lifespan)


# ------------------------------------------------------------------------------ sécurité / erreurs
@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    if request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https":
        resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"   # HTTPS (BNF3)
    return resp


def _err(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.exception_handler(UserError)
async def user_error_handler(_: Request, exc: UserError):
    storage.log_event("WARNING", "user_error", exc.code)
    return _err(exc.code, exc.message, exc.status)


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    return _err("invalid_request", "Requête invalide : vérifiez les champs envoyés et réessayez.", 422)


def client_token(request: Request, response: Response) -> str:
    """Identifiant anonyme de navigateur (cookie HttpOnly) : sert uniquement à retrouver son propre historique."""
    token = request.cookies.get(COOKIE)
    if not token or len(token) < 20:
        token = secrets.token_urlsafe(24)
        secure = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
        response.set_cookie(COOKIE, token, max_age=30 * 86400, httponly=True, samesite="strict", secure=secure)
    return token


# ------------------------------------------------------------------------------------- pages
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(STATIC / "admin.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/limits")
def public_limits():
    """Seuils affichés à l'utilisateur (longueurs minimales, taille maximale), lus dans la configuration."""
    lim = config_mod.load()["limits"]
    return {k: lim[k] for k in ("min_cv_chars", "min_offer_chars", "max_text_chars", "max_file_mb")}


# --------------------------------------------------------------------------------------- CV
@app.post("/api/parse-cv")
def parse_cv(cv_file: UploadFile = File(...)):
    """BF1 : extrait le texte d'un CV importé, pour que l'utilisateur puisse le vérifier ou le corriger."""
    limits = config_mod.load()["limits"]
    data = cv_file.file.read(int(limits["max_file_mb"] * 1024 * 1024) + 1)
    text, warnings = extract_text(cv_file.filename or "", data, limits["max_file_mb"])
    del data   # le fichier n'est jamais conservé
    return {"text": text, "warnings": warnings, "chars": len(text)}


@app.post("/api/analyze")
def analyze_endpoint(
    request: Request,
    response: Response,
    offer_text: str = Form(""),
    cv_text: str = Form(""),
    cv_file: UploadFile | None = File(None),
    save_history: bool = Form(False),
):
    cfg = config_mod.load()
    warnings: list[str] = []
    if not cv_text.strip() and cv_file is not None and cv_file.filename:
        data = cv_file.file.read(int(cfg["limits"]["max_file_mb"] * 1024 * 1024) + 1)
        cv_text, warnings = extract_text(cv_file.filename, data, cfg["limits"]["max_file_mb"])
        del data
    if not cv_text.strip():
        raise UserError("no_cv", "Importez votre CV ou collez son texte pour lancer l'analyse.", 422)
    token = client_token(request, response)
    started = time.monotonic()
    try:
        report = analyze(cv_text, offer_text, cfg=cfg, cv_warnings=warnings)
    except UserError:
        raise
    except LLMError as exc:
        storage.log_event("ERROR", "llm_unavailable", str(exc))
        raise UserError("model_unavailable", "Le modèle d'IA est momentanément indisponible. Réessayez dans un instant.", 503)
    except RuntimeError as exc:   # backend d'embeddings explicitement demandé mais indisponible
        storage.log_event("ERROR", "model_unavailable", str(exc))
        raise UserError("model_unavailable", "Le modèle d'analyse est indisponible. Réessayez ou contactez l'administrateur.", 503)
    except Exception as exc:  # noqa: BLE001
        log.exception("analyse échouée")
        storage.log_event("ERROR", "analysis_failed", f"{type(exc).__name__}")
        raise UserError("internal_error", "Une erreur inattendue est survenue pendant l'analyse. Réessayez.", 500)
    data = report.model_dump()
    saved = False
    if save_history:   # BF13 : uniquement avec l'accord explicite de l'utilisateur
        storage.save_report(token, data)
        saved = True
    storage.log_event(
        "INFO", "analysis_ok",
        f"{report.score.total} gen={report.verification.generator} fallback={report.verification.fallback_used} "
        f"t={time.monotonic() - started:.2f}s",
    )
    data["saved"] = saved
    return data


@app.post("/api/export-pdf")
def export_pdf(report: Report = Body(...)):
    """BF10 : le rapport est renvoyé par le client ; rien n'est relu depuis le disque."""
    pdf = build_pdf(report)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="rapport-{report.id}.pdf"'})


# ---------------------------------------------------------------------------------- historique
@app.get("/api/history")
def history(request: Request, response: Response):
    return storage.list_history(client_token(request, response))


@app.get("/api/history/{report_id}")
def history_item(report_id: str, request: Request, response: Response):
    rep = storage.get_report(client_token(request, response), report_id)
    if rep is None:
        raise UserError("not_found", "Analyse introuvable.", 404)
    return rep


@app.delete("/api/history/{report_id}")
def history_delete(report_id: str, request: Request, response: Response):
    if not storage.delete_report(client_token(request, response), report_id):
        raise UserError("not_found", "Analyse introuvable.", 404)
    return {"deleted": 1}


@app.delete("/api/history")
def history_delete_all(request: Request, response: Response):
    return {"deleted": storage.delete_all(client_token(request, response))}


class Feedback(BaseModel):
    report_id: str = Field(max_length=32)
    rating: int = Field(ge=1, le=5)
    comment: str = Field(default="", max_length=500)


@app.post("/api/feedback")
def feedback(fb: Feedback):
    """Note d'utilité (objectif O6 / BNF8 : moyenne cible ≥ 4/5)."""
    storage.add_feedback(fb.report_id, fb.rating, fb.comment)
    return {"ok": True}


# ----------------------------------------------------------------------------- administration
def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    expected = os.environ.get("CVA_ADMIN_TOKEN", "")
    if not expected:
        raise UserError("admin_disabled", "Administration désactivée : définissez la variable d'environnement CVA_ADMIN_TOKEN.", 503)
    if not x_admin_token or not secrets.compare_digest(x_admin_token, expected):
        raise UserError("forbidden", "Jeton d'administration invalide.", 403)


@app.get("/api/admin/status", dependencies=[Depends(require_admin)])
def admin_status():
    cfg = config_mod.load()
    try:
        emb = embeddings.get_embedder(cfg["embeddings"])
        emb_name, emb_err = emb.name, embeddings.LAST_FALLBACK_REASON
    except RuntimeError as exc:
        emb_name, emb_err = "indisponible", str(exc)
    key_env = cfg["llm"].get("api_key_env") or "LLM_API_KEY"
    return {
        "embeddings": {"actif": emb_name, "repli_pourquoi": emb_err},
        "llm": {"backend": cfg["llm"]["backend"], "model": cfg["llm"]["model"], "cle_api_presente": bool(os.environ.get(key_env))},
        "stats": storage.stats(),
    }


@app.get("/api/admin/config", dependencies=[Depends(require_admin)])
def admin_get_config():
    return config_mod.load()


@app.put("/api/admin/config", dependencies=[Depends(require_admin)])
def admin_put_config(patch: dict = Body(...)):
    th, w = patch.get("thresholds") or {}, patch.get("weights") or {}
    cur = config_mod.load()
    tau_h, tau_b = float(th.get("tau_h", cur["thresholds"]["tau_h"])), float(th.get("tau_b", cur["thresholds"]["tau_b"]))
    if not (0 < tau_b < tau_h <= 1):
        raise UserError("invalid_config", "Les seuils doivent vérifier 0 < τ_b < τ_h ≤ 1.", 422)
    if w and (any(float(v) < 0 for v in w.values()) or sum(float(v) for v in {**cur["weights"], **w}.values()) <= 0):
        raise UserError("invalid_config", "Les poids doivent être positifs.", 422)
    llm = patch.get("llm") or {}
    if llm.get("backend") and llm["backend"] not in ("template", "anthropic", "openai_compatible"):
        raise UserError("invalid_config", "Backend LLM inconnu (template, anthropic ou openai_compatible).", 422)
    if "temperature" in llm and not 0 <= float(llm["temperature"]) <= 1.5:
        raise UserError("invalid_config", "La température doit être comprise entre 0 et 1,5.", 422)
    emb = patch.get("embeddings") or {}
    if emb.get("backend") and emb["backend"] not in ("auto", "sentence-transformers", "hashing"):
        raise UserError("invalid_config", "Backend d'embeddings inconnu (auto, sentence-transformers ou hashing).", 422)
    new = config_mod.save_overrides(patch)
    embeddings._cache.clear()
    storage.log_event("INFO", "config_changed", ",".join(k for k in patch if k in new))
    return new


@app.get("/api/admin/logs", dependencies=[Depends(require_admin)])
def admin_logs(level: str | None = None, limit: int = 100):
    return storage.read_logs(level, limit)


@app.post("/api/admin/test-llm", dependencies=[Depends(require_admin)])
def admin_test_llm():
    cfg = config_mod.load()
    try:
        backend = get_backend(cfg["llm"])
    except LLMError as exc:
        return {"ok": False, "detail": str(exc)}
    if backend is None:
        return {"ok": True, "detail": "Mode « template » : aucun modèle externe n'est appelé."}
    t0 = time.monotonic()
    try:
        backend.complete("Réponds uniquement par le mot OK.", "ping")
    except LLMError as exc:
        storage.log_event("ERROR", "llm_test_failed", str(exc))
        return {"ok": False, "detail": str(exc)}
    return {"ok": True, "detail": f"{backend.name} répond en {time.monotonic() - t0:.1f} s."}


@app.post("/api/admin/purge", dependencies=[Depends(require_admin)])
def admin_purge():
    res = storage.purge(float(config_mod.load()["privacy"]["purge_after_hours"]))
    storage.log_event("INFO", "purge_manual", str(res))
    return res


app.mount("/static", StaticFiles(directory=STATIC), name="static")
