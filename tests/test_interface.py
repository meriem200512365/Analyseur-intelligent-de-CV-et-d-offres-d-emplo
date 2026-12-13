"""Interface : pages, ressources statiques et règles de sécurité côté navigateur (CSP, pas d'innerHTML)."""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"


def test_limits_endpoint_exposes_only_public_limits(client):
    r = client.get("/api/limits")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"min_cv_chars", "min_offer_chars", "max_text_chars", "max_file_mb"}
    assert body["min_cv_chars"] > 0 and body["min_offer_chars"] > 0 and body["max_file_mb"] > 0


def test_user_and_admin_pages_load_their_assets(client):
    home = client.get("/").text
    assert 'href="/static/style.css"' in home and 'src="/static/app.js"' in home
    assert 'href="/static/favicon.svg"' in home
    admin = client.get("/admin").text
    assert 'href="/static/style.css"' in admin and 'src="/static/admin.js"' in admin
    fav = client.get("/static/favicon.svg")
    assert fav.status_code == 200 and fav.headers["content-type"].startswith("image/svg+xml")


def test_pages_have_no_inline_script(client):
    # La CSP du serveur (script-src 'self') bloque les scripts en ligne : tout le JavaScript reste dans des fichiers.
    for page in (client.get("/").text, client.get("/admin").text):
        assert not re.search(r"<script(?![^>]*\bsrc=)", page)


def test_scripts_never_use_innerhtml():
    # Règle de sécurité : le texte du CV ou de l'offre n'est jamais inséré comme HTML.
    for name in ("app.js", "admin.js"):
        code = (STATIC / name).read_text(encoding="utf-8")
        assert not re.search(r"\.innerHTML\b|insertAdjacentHTML|document\.write", code), name
