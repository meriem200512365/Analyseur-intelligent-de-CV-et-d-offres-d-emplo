import json

import httpx
import pytest

from app import config
from app.llm.backends import AnthropicBackend, LLMError, OpenAICompatibleBackend, get_backend
from app.llm.generate import generate_recommendations, parse_llm_json, template_recommendations
from app.llm.verify import Context, verify_recommendation, verify_text
from app.nlp.compare import compare
from app.nlp.embeddings import HashingEmbedder
from app.nlp.extract_cv import extract_cv
from app.nlp.extract_offer import extract_offer
from app.nlp.scoring import compute_score
from app.schemas import Recommendation


@pytest.fixture()
def ctx(cv_text, offer_text):
    cv, offer = extract_cv(cv_text), extract_offer(offer_text)
    matches = compare(cv, offer, cv_text, HashingEmbedder(), 0.80, 0.55)
    return Context(cv=cv, offer=offer, matches=matches, cv_text=cv_text)


def test_statuses_for_fixture(ctx):
    st = {m.skill: m.status for m in ctx.matches}
    assert st["Python"] == "acquise" and st["FastAPI"] == "a_valoriser" and st["Kubernetes"] == "proche"
    assert st["Airflow"] == "manquante"


@pytest.mark.parametrize("text,basis,cited,kind,expected", [
    ("Mettez en avant votre expérience sur Rust.", "cv", [], "valoriser", "absente du CV"),
    ("Mettez en avant votre expérience sur Airflow.", "cv", [], "valoriser", "n'est pas dans le CV"),
    ("Vous avez 9 ans d'expérience en Python.", "cv", [], "adapter", "durée"),
    ("Votre doctorat est un atout.", "cv", [], "adapter", "diplôme"),
    ("Votre Master en IA est un atout.", "cv", [], "adapter", "diplôme"),
    ("En tant que femme, vous avez un profil rare.", "cv", [], "adapter", "sensible"),
    ("Vous maîtrisez Airflow, ajoutez-le.", "suggestion", ["Airflow"], "combler", "possédée"),
    ("Pour progresser, pratiquez Airflow.", "cv", ["Airflow"], "combler", "suggestion"),
    ("Pour progresser, pratiquez Python.", "suggestion", ["Python"], "combler", "déjà dans le CV"),
])
def test_verifier_rejects_inventions(ctx, text, basis, cited, kind, expected):
    problems = verify_text(text, ctx, basis=basis, cited=cited, kind=kind)
    assert problems and any(expected in p for p in problems), problems


def test_verifier_accepts_faithful_text(ctx):
    assert verify_text("Mettez en avant Python et SQL en tête de votre CV.", ctx, basis="cv", cited=["Python", "SQL"], kind="adapter") == []
    assert verify_text("Airflow est demandé : piste pour progresser, pas une compétence acquise.", ctx,
                       basis="suggestion", cited=["Airflow"], kind="combler") == []
    assert verify_text("L'offre demande 2 ans d'expérience ; votre CV en totalise 0.2 an(s).", ctx, basis="cv") == []


def test_template_output_passes_verification_and_separates_statuses(ctx):
    rs = template_recommendations(ctx, 60.0, "fr")
    assert all(not verify_recommendation(r, ctx) for r in rs.recommendations)
    grow = [r for r in rs.recommendations if r.basis == "suggestion"]
    assert grow and all(r.kind == "combler" for r in grow)
    en = template_recommendations(ctx, 60.0, "en")
    assert all(not verify_recommendation(r, ctx) for r in en.recommendations)


class Scripted:
    def __init__(self, *answers):
        self.answers, self.calls, self.name = list(answers), 0, "scripted"

    def complete(self, system, user):
        self.calls += 1
        a = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        if isinstance(a, Exception):
            raise a
        return a


def _good(ctx):
    rs = template_recommendations(ctx, 60.0, "fr")
    return json.dumps(rs.model_dump(), ensure_ascii=False)


def test_llm_output_is_filtered_then_accepted(ctx):
    rs = json.loads(_good(ctx))
    rs["recommendations"].append({"kind": "valoriser", "basis": "cv", "cited_skills": ["Rust"], "text": "Mettez en avant votre expérience Rust."})
    out, ver = generate_recommendations(ctx, 60.0, "fr", {"max_attempts": 2}, backend=Scripted(json.dumps(rs)))
    assert not ver.fallback_used and ver.generator == "scripted" and any("Rust" in r or "rust" in r for r in ver.rejected)
    assert all("Rust" not in r.text for r in out.recommendations)


def test_regeneration_after_rejection_then_success(ctx):
    bad = json.dumps({"summary": "Vous avez 15 ans d'expérience.", "recommendations": [
        {"kind": "adapter", "basis": "cv", "cited_skills": [], "text": "Mettez en avant votre expérience de 15 ans."}]})
    fake = Scripted(bad, _good(ctx))
    out, ver = generate_recommendations(ctx, 60.0, "fr", {"max_attempts": 2}, backend=fake)
    assert fake.calls == 2 and ver.attempts == 2 and not ver.fallback_used


@pytest.mark.parametrize("answer", ["pas du json", '{"summary": "x"}', LLMError("réseau"), json.dumps({"summary": "Résumé suffisant.", "recommendations": []})])
def test_fallback_on_unusable_llm(ctx, answer):
    out, ver = generate_recommendations(ctx, 60.0, "fr", {"max_attempts": 2}, backend=Scripted(answer))
    assert ver.fallback_used and ver.generator == "template" and out.recommendations
    assert all(not verify_recommendation(r, ctx) for r in out.recommendations)


def test_deadline_skips_llm(ctx):
    fake = Scripted(_good(ctx))
    _, ver = generate_recommendations(ctx, 60.0, "fr", {"max_attempts": 2}, backend=fake, deadline=0.0)
    assert fake.calls == 0 and ver.fallback_used


def test_parse_llm_json_tolerates_fences(ctx):
    assert parse_llm_json("```json\n" + _good(ctx) + "\n```").recommendations


def test_recommendation_schema_limits():
    with pytest.raises(Exception):
        Recommendation(kind="valoriser", text="court")


# ---------------------------------------------------------------- backends HTTP (transport simulé, sans réseau)
def test_anthropic_backend_request_and_parsing(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"], seen["key"] = str(request.url), request.headers.get("x-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "{\"ok\": true}"}]})

    monkeypatch.setenv("TEST_KEY", "sk-test")
    b = AnthropicBackend({"model": "m", "api_key_env": "TEST_KEY", "temperature": 0.1}, httpx.MockTransport(handler))
    assert b.complete("sys", "user") == '{"ok": true}'
    assert seen["url"].endswith("/v1/messages") and seen["key"] == "sk-test"
    assert seen["body"]["temperature"] == 0.1 and seen["body"]["system"] == "sys"


def test_openai_compatible_backend(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://localhost:11434/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "bonjour"}}]})

    b = OpenAICompatibleBackend({"model": "mistral"}, httpx.MockTransport(handler))
    assert b.complete("s", "u") == "bonjour"


def test_backend_errors_are_wrapped(monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    with pytest.raises(LLMError):
        AnthropicBackend({"api_key_env": "NOPE"}).complete("s", "u")
    boom = httpx.MockTransport(lambda r: httpx.Response(500, json={}))
    monkeypatch.setenv("K", "x")
    with pytest.raises(LLMError):
        AnthropicBackend({"api_key_env": "K"}, boom).complete("s", "u")
    with pytest.raises(LLMError):
        OpenAICompatibleBackend({}).complete("s", "u")           # aucun modèle configuré
    assert get_backend({"backend": "template"}) is None
    with pytest.raises(LLMError):
        get_backend({"backend": "inconnu"})


def test_prompt_contains_no_raw_cv_text_or_contacts(ctx, cv_text):
    from app.llm.generate import build_payload

    payload = json.dumps(build_payload(ctx, 60.0, "fr"), ensure_ascii=False)
    assert "sara.benali" not in payload and "+212" not in payload and cv_text[:40] not in payload
