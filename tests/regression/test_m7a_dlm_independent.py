"""M7a regression: independent verification of the compressible unsteady DLM (docs/m7a_preregistration.md).

Stated tolerances (pre-registered):
* 2-D limit vs Jordan (Possio-based), M 0.5-0.7, k <= 0.3: lift |Q| 2 %, phase 1.5 deg; moment 3 %, 2 deg
* compressible-specific margin vs the M = 0 Theodorsen error of the same mesh: <= 1 % point, <= 1 deg
* AR 2 rectangular wing vs TR R-48 kernel-function theory: |C_L| 5 %, phase 4 deg; |C_M| 10 %, 6 deg
* frozen baselines untouched (M6 manifest, M3b manifest, implementation freeze)
One fresh 2-D point (M 0.7, nu 0.4) and one fresh AR 2 point (1/k 3, M 0.55) are recomputed (about 40 s).
"""
import hashlib
import json
import sys

import numpy as np
import pytest

from agard_flutter.reference_cases import ROOT

RES = ROOT / "results" / "m7a"
sys.path.insert(0, str(ROOT / "tools" / "m7a"))
pytestmark = pytest.mark.skipif(not (RES / "compare_2d.json").exists(), reason="M7a results not generated")


def test_2d_acceptance_stored():
    rows = [r for r in json.load(open(RES / "compare_2d.json"))["rows"]
            if r["span"] == "Q_ARinf" and r["method"] == "quartic" and r["M"] > 0 and r["k"] <= 0.3]
    assert len(rows) >= 18
    for r in rows:
        m = r["m"]
        for n in ("l_z (Q_Lh)", "l_a (Q_La)"):
            assert abs(m[n]["mag_pct"]) <= 2.0 and abs(m[n]["phase_deg"]) <= 1.5, (r["M"], r["nu"], n)
        assert m["m_z (Q_Mh)"]["vec_pct"] <= 3.0 and abs(m["m_z (Q_Mh)"]["phase_deg"]) <= 2.0
        assert abs(m["m_a (Q_Ma)"]["mag_pct"]) <= 3.0 and abs(m["m_a (Q_Ma)"]["phase_deg"]) <= 2.0
        for n, v in r["margin"].items():
            assert v["vec_pct"] <= 1.0 and v["phase_deg"] <= 1.0, (r["M"], r["nu"], n)


def test_2d_fresh_point_matches_jordan():
    from compare_2d import metrics, reference
    from dlm_2d_compressible import section_Q
    J = json.load(open(ROOT / "data" / "processed" / "m7a" / "jordan_rm2932_reference.json"))
    Q20 = section_Q(20.0, 16, 0.7, 0.4, "quartic", cache=False)[0]
    Q40 = section_Q(40.0, 16, 0.7, 0.4, "quartic", cache=False)[0]
    m = metrics(2 * Q40 - Q20, reference(0.7, 0.4, J))
    assert abs(m["l_a (Q_La)"]["mag_pct"]) < 1.0 and abs(m["l_a (Q_La)"]["phase_deg"]) < 0.5
    assert abs(m["m_a (Q_Ma)"]["mag_pct"]) < 1.0 and abs(m["m_a (Q_Ma)"]["phase_deg"]) < 0.5


def test_ar2_fresh_point_vs_kernel_function():
    import csv
    from ar2_rect_r48 import coeffs
    d = {}
    for r in csv.reader(open(ROOT / "data" / "raw" / "m7a" / "tr_r48_fig3_theory_digitised.csv")):
        if len(r) == 3 and r[0] != "quantity":
            d.setdefault(r[0], []).append((float(r[1]), float(r[2])))
    th = {q: float(np.interp(3.0, *np.array(sorted(v)).T)) for q, v in d.items()}
    c = coeffs(16, 0.55, 1 / 3, "quartic")
    assert abs(c["CL_amp"] / th["CL_amp"] - 1) < 0.05 and abs(c["CL_phase_deg"] - th["CL_phase_deg"]) < 4.0
    assert abs(c["CM_amp"] / th["CM_amp"] - 1) < 0.10 and abs(c["CM_phase_deg"] - th["CM_phase_deg"]) < 6.0


def test_gaf_perturbation_baseline_is_frozen_R():
    m6 = json.load(open(ROOT / "results" / "m6" / "prediction_manifest.json"))["baseline_predictions"]
    d = json.load(open(RES / "gaf_perturbation.json"))
    for M in (0.499, 0.678):
        b = next(r for r in d["results"] if r["M"] == M and r["case"] == "baseline")
        assert b["V"] == pytest.approx(m6[str(M)]["V"], rel=1e-9) and b["f_hz"] == pytest.approx(m6[str(M)]["f_hz"], rel=1e-9)
    assert all(r["V"] and r["converged"] and not r["warnings"] for r in d["results"])


def test_frozen_state_unchanged():
    fr = json.load(open(RES / "implementation_freeze.json"))
    for p, h in fr["frozen_results_sha256"].items():
        if p.endswith("benchmark_register.csv"):
            continue                    # append-only file (prefix guarded by the register snapshot test)
        assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h, p
    for p, h in fr["gaf_tables_sha256"].items():
        assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h, p
