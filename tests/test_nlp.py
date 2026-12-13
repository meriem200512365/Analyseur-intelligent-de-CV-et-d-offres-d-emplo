from app.nlp.anonymize import anonymize
from app.nlp.common import DATE_RANGE, education_level, parse_range, required_education_level, required_years
from app.nlp.extract_cv import extract_cv
from app.nlp.extract_offer import extract_offer
from app.nlp.lang import detect_language
from app.nlp.scoring import compute_score
from app.nlp.sections import segment
from app.nlp.taxonomy import fold, get_taxonomy
from app.schemas import CVProfile, OfferProfile, SkillMatch


def test_language_detection():
    assert detect_language("Nous recherchons un développeur avec une bonne maîtrise de Python pour notre équipe.") == "fr"
    assert detect_language("We are looking for a developer with strong experience in the following areas.") == "en"


def test_taxonomy_special_names_and_short_aliases():
    t = get_taxonomy()
    names = lambda s, **k: {m.canonical for m in t.find(s, **k)}  # noqa: E731
    assert {"C++", "C#", "Node.js", ".NET", "CI/CD"} <= names("C++ et C#, Node.js, .NET ; CI/CD")
    assert "R" not in names("Il a lu the rest of the report")          # pas de faux positif sur un mot courant
    assert "R" in names("Langages : Python, R, SQL")                      # mais détecté dans une liste
    assert "Go" in names("Python, Go, Rust") and "Go" not in names("Let's go to the market")
    assert names("apprentissage automatique et machine learning") == {"Machine Learning"}


def test_normalization():
    t = get_taxonomy()
    assert t.normalize("Postgre SQL")[0] == "PostgreSQL"
    assert t.normalize("Python 3.11")[0] == "Python"
    assert t.normalize("JS")[0] == "JavaScript"
    assert t.normalize("k8s")[0] == "Kubernetes"
    assert t.normalize("technologie totalement inconnue")[0] is None


def test_anonymization_removes_personal_data_but_keeps_dates():
    text = "Sara Benali\nNée le 12/03/2002\nNationalité : marocaine\nsara@mail.com | +212 6 12 34 56 78\nStage 06/2024 - 09/2024\nCycle 2022 - 2027\n"
    out, removed = anonymize(text)
    assert "Sara" not in out and "sara@mail.com" not in out and "12 34 56" not in out and "marocaine" not in out
    assert "06/2024 - 09/2024" in out and "2022 - 2027" in out
    assert {"nom", "email", "téléphone", "données sensibles"} <= set(removed)


def test_job_title_is_not_mistaken_for_a_name():
    out, _ = anonymize("Data Scientist Junior\nPython, SQL\n")
    assert "Data Scientist Junior" in out


def test_sections_and_fallback():
    seg = segment("Profil\nBla\nCompétences\nPython\nFormation\nMaster 2020 - 2022\n")
    assert set(seg.headers_found) == {"profil", "competences", "formation"} and not seg.used_fallback
    fb = segment("Python, SQL, Docker\nStage 2023 - 2024 chez X\nMaster en informatique\n")
    assert fb.used_fallback and {"competences", "experiences", "formation"} <= set(fb.sections)


def test_dates_and_experience_duration(cv_text):
    for s, months in [("06/2024 - 09/2024", 3), ("2021 - 2023", 24), ("Août 2020 à décembre 2021", 16)]:
        m = DATE_RANGE.search(fold(s))
        assert parse_range(m)[2] == months
    cv = extract_cv(cv_text)
    assert 0.2 <= cv.total_experience_years <= 0.3


def test_overlapping_experiences_are_not_double_counted():
    text = "Expérience\nPoste A 01/2020 - 12/2020\n- x\nPoste B 06/2020 - 12/2021\n- y\n"
    assert extract_cv(text).total_experience_years == round(23 / 12, 1)


def test_education_and_years_rules():
    assert education_level("Master en informatique") == 5 and education_level("Licence pro") == 3
    assert required_education_level("Bac+3 à Bac+5") == 3
    assert required_years("3 ans d'expérience minimum") == 3.0
    assert required_years("At least 5 years of professional experience") == 5.0
    assert required_years("stage de 6 mois") is None


def test_cv_extraction_flags_visibility(cv_text):
    cv = extract_cv(cv_text)
    sec = {s.name: s.section for s in cv.skills}
    assert sec["Python"] == "competences" and sec["FastAPI"] == "experiences"
    assert "FastAPI" in cv.evidence


def test_offer_requirement_markers(offer_text):
    o = extract_offer(offer_text)
    assert {s.name for s in o.required} >= {"Python", "SQL", "FastAPI", "Kubernetes"}
    assert {s.name for s in o.preferred} == {"Airflow"}
    assert o.min_years == 2.0 and o.title.startswith("Data Scientist")


def test_offer_inline_markers_and_noise():
    o = extract_offer("Profil recherché\n- Python (requis), Docker (apprécié)\n- Notions de Docker appréciées\n")
    assert {s.name for s in o.required} == {"Python"} and {s.name for s in o.preferred} == {"Docker"}
    o2 = extract_offer("Analyste (H/F)\nProfil\n- 1 an d'expérience sur un poste d'analyse ou de reporting\n- SQL\n")
    assert [s.name for s in o2.required] == ["SQL"]            # pas de « f) » ni « de reporting »


def _m(skill, status, req="required"):
    return SkillMatch(skill=skill, requirement=req, status=status, similarity=1.0)


def test_score_formula_and_renormalisation():
    w = {"required": 0.45, "preferred": 0.15, "experience": 0.15, "education": 0.10, "semantic": 0.15}
    cv, offer = CVProfile(total_experience_years=3), OfferProfile(min_years=2)
    sc = compute_score(cv, offer, [_m("A", "acquise"), _m("B", "manquante")], 0.4, (0.0, 0.4), w)
    f = {x.key: x for x in sc.factors}
    assert f["required"].value == 0.5 and f["experience"].value == 1.0 and f["semantic"].value == 1.0
    assert f["preferred"].weight == 0 and f["education"].weight == 0         # facteurs sans objet ignorés
    assert abs(sum(x.weight for x in sc.factors) - 1.0) < 0.01
    assert abs(sc.total - sum(x.points for x in sc.factors)) < 0.11 and 0 <= sc.total <= 100
    assert "estimation" in sc.disclaimer


def test_credit_values():
    w = {"required": 1.0, "preferred": 0, "experience": 0, "education": 0, "semantic": 0}
    ms = [_m("a", "acquise"), _m("b", "a_valoriser"), _m("c", "proche"), _m("d", "manquante")]
    sc = compute_score(CVProfile(), OfferProfile(), ms, 0.0, (0, 1), w)
    assert sc.total == round(100 * (1 + 0.85 + 0.5 + 0) / 4, 1)


def test_free_skills_keep_their_importance_and_lose_marker_words():
    o = extract_offer("Data Scientist\nProfil recherché\n- Bonne maîtrise de XGBoost\n- Python, SQL et dbt\n"
                      "Atouts\nExpérience avec Looker\n- Notions de Streamlit appréciées\n")
    req = {s.name for s in o.required}
    pref = {s.name: s.in_taxonomy for s in o.preferred}
    assert {"XGBoost", "Python", "SQL", "dbt"} <= req
    assert pref == {"Looker": False, "Streamlit": False}
