import io
import os
import time

from docx import Document
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app import storage
from app.main import app

ADMIN = {"X-Admin-Token": "test-admin-token"}


def make_pdf(lines):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    y = 800
    for ln in lines:
        c.drawString(50, y, ln)
        y -= 16
    c.save()
    return buf.getvalue()


def make_docx(lines):
    d = Document()
    for ln in lines:
        d.add_paragraph(ln)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_analyze_ok(client, cv_text, offer_text):
    r = client.post("/api/analyze", data={"cv_text": cv_text, "offer_text": offer_text})
    assert r.status_code == 200
    rep = r.json()
    assert 0 <= rep["score"]["total"] <= 100 and "estimation" in rep["score"]["disclaimer"]
    assert {m["status"] for m in rep["matches"]} >= {"acquise", "a_valoriser", "manquante"}
    assert rep["verification"]["passed"] and rep["recommendations"]["recommendations"]
    assert rep["timings_s"]["total"] < 30 and rep["saved"] is False
    assert "sara.benali" not in r.text and "+212" not in r.text      # aucune donnée personnelle dans le rapport


def test_analyze_errors_are_clear(client, cv_text, offer_text):
    cases = [
        ({"cv_text": "", "offer_text": offer_text}, 422, "no_cv"),
        ({"cv_text": "trop court", "offer_text": offer_text}, 422, "cv_too_short"),
        ({"cv_text": cv_text, "offer_text": "trop court"}, 422, "offer_too_short"),
        ({"cv_text": cv_text, "offer_text": "Nous cherchons une personne sympathique pour rejoindre notre belle équipe. " * 3}, 422, "offer_unreadable"),
    ]
    for data, status, code in cases:
        r = client.post("/api/analyze", data=data)
        assert r.status_code == status and r.json()["error"]["code"] == code and r.json()["error"]["message"]


def test_parse_pdf_docx_txt(client):
    lines = ["Compétences", "Python, SQL, Docker", "Expérience professionnelle", "Stage Data - 06/2024 - 09/2024", "- API avec FastAPI"]
    for name, data in [("cv.pdf", make_pdf(lines)), ("cv.docx", make_docx(lines)), ("cv.txt", "\n".join(lines).encode())]:
        r = client.post("/api/parse-cv", files={"cv_file": (name, data)})
        assert r.status_code == 200, (name, r.text)
        assert "Python, SQL, Docker" in r.json()["text"]


def test_parse_errors(client):
    def err(name, data):
        r = client.post("/api/parse-cv", files={"cv_file": (name, data)})
        return r.status_code, r.json()["error"]["code"]

    assert err("a.txt", b"") == (400, "empty_file")
    assert err("a.exe", b"abc") == (415, "unsupported_format")
    assert err("a.pdf", b"ceci n'est pas un pdf") == (422, "corrupt_file")
    assert err("a.docx", b"zzz") == (422, "corrupt_file")
    assert err("a.txt", b"x" * (5 * 1024 * 1024 + 10)) == (413, "file_too_large")
    assert err("blank.pdf", make_pdf([])) == (422, "no_text")          # PDF sans texte (scanné) : pas d'OCR


def test_analyze_from_uploaded_file(client, cv_text, offer_text):
    r = client.post("/api/analyze", data={"offer_text": offer_text}, files={"cv_file": ("cv.txt", cv_text.encode())})
    assert r.status_code == 200 and r.json()["cv"]["skills"]


def test_history_requires_consent_and_is_private(cv_text, offer_text):
    with TestClient(app) as a, TestClient(app) as b:
        r = a.post("/api/analyze", data={"cv_text": cv_text, "offer_text": offer_text})
        assert a.get("/api/history").json() == []                      # sans accord : rien n'est conservé
        r = a.post("/api/analyze", data={"cv_text": cv_text, "offer_text": offer_text, "save_history": "true"})
        rid = r.json()["id"]
        assert r.json()["saved"] and [h["id"] for h in a.get("/api/history").json()] == [rid]
        assert a.get(f"/api/history/{rid}").status_code == 200
        assert b.get("/api/history").json() == [] and b.get(f"/api/history/{rid}").status_code == 404   # isolation
        assert b.delete(f"/api/history/{rid}").status_code == 404
        assert a.delete(f"/api/history/{rid}").status_code == 200 and a.get("/api/history").json() == []
        a.post("/api/analyze", data={"cv_text": cv_text, "offer_text": offer_text, "save_history": "true"})
        assert a.delete("/api/history").json()["deleted"] == 1


def test_export_pdf(client, cv_text, offer_text):
    rep = client.post("/api/analyze", data={"cv_text": cv_text, "offer_text": offer_text}).json()
    rep.pop("saved")
    r = client.post("/api/export-pdf", json=rep)
    assert r.status_code == 200 and r.content.startswith(b"%PDF") and "attachment" in r.headers["content-disposition"]
    assert client.post("/api/export-pdf", json={"id": "x"}).status_code == 422


def test_feedback_and_stats(client):
    assert client.post("/api/feedback", json={"report_id": "abc", "rating": 5}).status_code == 200
    assert client.post("/api/feedback", json={"report_id": "abc", "rating": 9}).status_code == 422
    assert storage.stats()["feedback_avg"] is not None


def test_admin_requires_token(client):
    assert client.get("/api/admin/config").status_code == 403
    assert client.get("/api/admin/config", headers={"X-Admin-Token": "mauvais"}).status_code == 403
    assert client.get("/api/admin/config", headers=ADMIN).status_code == 200
    saved = os.environ.pop("CVA_ADMIN_TOKEN")
    try:
        assert client.get("/api/admin/config", headers=ADMIN).status_code == 503     # désactivée sans jeton configuré
    finally:
        os.environ["CVA_ADMIN_TOKEN"] = saved


def test_admin_config_validation_and_effect(client, cv_text, offer_text):
    bad = [{"thresholds": {"tau_h": 0.5, "tau_b": 0.6}}, {"llm": {"backend": "inconnu"}}, {"llm": {"temperature": 5}},
           {"embeddings": {"backend": "nope"}}, {"weights": {"required": -1}}]
    for patch in bad:
        assert client.put("/api/admin/config", json=patch, headers=ADMIN).status_code == 422, patch
    r = client.put("/api/admin/config", json={"thresholds": {"tau_h": 0.9, "tau_b": 0.7}, "llm": {"api_key": "secret"}}, headers=ADMIN)
    assert r.status_code == 200 and r.json()["thresholds"]["tau_h"] == 0.9
    assert "api_key" not in r.json()["llm"]                           # on n'enregistre jamais de clé d'API
    rep = client.post("/api/analyze", data={"cv_text": cv_text, "offer_text": offer_text}).json()
    assert rep["score"]["total"] >= 0


def test_admin_logs_status_and_llm_test(client, cv_text, offer_text):
    client.post("/api/analyze", data={"cv_text": cv_text, "offer_text": offer_text})
    logs = client.get("/api/admin/logs?limit=20", headers=ADMIN).json()
    assert any(entry["event"] == "analysis_ok" for entry in logs)
    assert "sara" not in str(logs).lower()                            # les journaux ne contiennent aucun contenu de CV
    st = client.get("/api/admin/status", headers=ADMIN).json()
    assert "hashing" in st["embeddings"]["actif"] and st["llm"]["backend"] == "template"
    assert client.post("/api/admin/test-llm", headers=ADMIN).json()["ok"] is True


def test_llm_unavailable_falls_back_instead_of_failing(client, cv_text, offer_text, monkeypatch):
    monkeypatch.delenv("CVA_LLM_BACKEND")      # les variables d'environnement priment sur la configuration d'administration
    client.put("/api/admin/config", json={"llm": {"backend": "openai_compatible", "model": "x", "base_url": "http://127.0.0.1:9/v1", "timeout_s": 1}}, headers=ADMIN)
    r = client.post("/api/analyze", data={"cv_text": cv_text, "offer_text": offer_text})
    assert r.status_code == 200
    body = r.json()
    assert body["verification"]["fallback_used"] and body["recommendations"]["recommendations"]
    assert any("gabarit" in w for w in body["warnings"])
    t = client.post("/api/admin/test-llm", headers=ADMIN).json()
    assert t["ok"] is False and t["detail"]


def test_purge_removes_old_temp_files_only():
    d = storage.tmp_dir()
    old, new = d / "old.tmp", d / "new.tmp"
    old.write_bytes(b"x"), new.write_bytes(b"x")
    os.utime(old, (time.time() - 25 * 3600,) * 2)
    res = storage.purge(24)
    assert res["files"] >= 1 and not old.exists() and new.exists()
    new.unlink()


def test_security_headers_and_pages(client):
    r = client.get("/")
    assert r.status_code == 200 and "Analyseur" in r.text
    assert r.headers["x-content-type-options"] == "nosniff" and "default-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/admin").status_code == 200 and client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/health").headers["cache-control"] == "no-store"
    assert client.get("/", headers={"x-forwarded-proto": "https"}).headers.get("strict-transport-security")
