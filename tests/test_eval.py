import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_evaluation_script_meets_targets(tmp_path):
    out = tmp_path / "res.json"
    subprocess.run([sys.executable, str(ROOT / "eval" / "evaluate.py"), "--out", str(out)], check=True, capture_output=True, cwd=ROOT)
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["T3_fuite_donnees_personnelles"]["fuites"] == 0
    assert r["T4_competences_cv"]["f1"] >= 0.80 and r["T5_competences_offre"]["f1"] >= 0.80
    assert r["T9_spearman"]["rho"] >= 0.60
    assert r["T11_inventions_sorties_normales"]["inventions"] == 0
    assert r["T11_llm_factice"]["passees"] == 0 and r["T11_llm_factice"]["inventions_injectees"] > 50
    assert r["BNF1_temps_s"]["max"] < 30
