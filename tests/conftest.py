import os
import sys
import tempfile
from pathlib import Path

# Environnement isolé et déterministe, défini AVANT l'import de l'application.
_TMP = tempfile.mkdtemp(prefix="cva_tests_")
os.environ["CVA_RUNTIME_DIR"] = _TMP
os.environ["CVA_ADMIN_TOKEN"] = "test-admin-token"
os.environ["CVA_EMBEDDINGS_BACKEND"] = "hashing"
os.environ["CVA_LLM_BACKEND"] = "template"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

CV = """Sara Benali
sara.benali@example.com | +212 6 12 34 56 78
Compétences
Langages : Python, SQL
Outils : Docker, Git
Expérience professionnelle
Stagiaire Data Scientist - Société X   06/2024 - 09/2024
- Développé une API REST avec FastAPI et PostgreSQL
Formation
Cycle ingénieur - EMSI 2022 - 2027
Langues
Anglais (courant)
"""
OFFER = """Poste : Data Scientist junior
Profil recherché
- Bac+5 (Master ou ingénieur)
- Python, SQL, FastAPI, MySQL, Kubernetes
- Anglais courant
- 2 ans d'expérience minimum
Atouts
Airflow est un plus
"""


@pytest.fixture(scope="session")
def cv_text():
    return CV


@pytest.fixture(scope="session")
def offer_text():
    return OFFER


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _reset_config():
    from app import config

    yield
    if config.CONFIG_FILE.exists():
        config.CONFIG_FILE.unlink()
