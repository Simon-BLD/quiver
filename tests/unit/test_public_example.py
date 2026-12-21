"""M18.0: the public engineering example (examples/public/light_aircraft_wing) is reproducible from the repository.

* the structural model, its verification checks S1-S3 and every stored input file are regenerated and match, with a
  fresh C1 coupling check on both meshes; the comparison detects a changed or missing input (negative control);
* the baseline flutter run (DLM 8 x 16, about 15 s) reproduces the documented expected result; it runs in a temporary
  folder (aero-matrix store and output), so nothing in the repository is written.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "examples" / "public" / "light_aircraft_wing"
sys.path[:0] = [str(EX), str(ROOT / "tools"), str(ROOT / "src")]


def test_structural_checks_and_stored_inputs_are_reproduced():
    r = subprocess.run([sys.executable, str(EX / "generate.py"), "--check"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout) == {"modes_csv_match": True, "frequencies_match": True, "checks_pass": True,
                                    "all_inputs_match": True, "differing_inputs": [],
                                    "C1_fresh_pass": {"baseline": True, "r2": True}}


def test_input_comparison_detects_a_changed_or_missing_file(tmp_path):
    """Negative control of generate.py --check (Codex review B F2): a rebuilt input that differs, or is absent, is named."""
    import generate as G
    G.build(G.load_params(), tmp_path)
    assert G.compare_inputs(tmp_path) == []
    case = tmp_path / "lawing_baseline.case.json"
    d = json.loads(case.read_text(encoding="utf-8"))
    d["description"] = str(d.get("description", "")) + " (changed)"
    case.write_text(json.dumps(d, indent=1), encoding="utf-8")
    (tmp_path / "runs" / "lawing_r2.run.json").unlink()
    differ = G.compare_inputs(tmp_path)
    assert "lawing_baseline.case.json" in differ and "missing in rebuild: runs/lawing_r2.run.json" in differ, differ


def test_stored_structural_results_pass():
    st = json.loads((EX / "structural_results.json").read_text(encoding="utf-8"))
    assert all(c["pass"] for c in st["checks"].values())
    assert all(m["C1_pass"] for m in st["integration"]["meshes"].values())


def test_baseline_flutter_run_matches_expected(tmp_path):
    run = json.loads((EX / "runs" / "lawing_baseline.run.json").read_text(encoding="utf-8"))
    run["case"] = str(EX / "lawing_baseline.case.json")
    run["coupling"] = str(EX / "aero" / "lawing_baseline_ips.coupling.json")
    run["aero_matrices"]["sources"] = [{"kind": "store", "path": str(tmp_path / "store")}]
    run["output"]["dir"] = str(tmp_path / "out" / "baseline")
    rp = tmp_path / "lawing_baseline.run.json"
    rp.write_text(json.dumps(run), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "aerocase" / "run_flutter.py"), "run", str(rp), "--authorize-dlm"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    import check_results as CR
    got = CR.result_of("baseline", tmp_path / "out")
    exp = json.loads((EX / "expected_results.json").read_text(encoding="utf-8"))["results"]["baseline"]
    for key in ("outcome", "conclusive", "first_instability_kind", "onset_branch"):
        assert got[key] == exp[key], key
    for key in ("onset_V_m_s", "onset_f_hz", "onset_k", "divergence_V_m_s"):
        assert got[key] == pytest.approx(exp[key], rel=CR.RTOL), key
