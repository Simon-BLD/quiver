"""M3b regression: structural-model flutter sensitivity (results/m3b). Criteria stated before the production run:

* Case R through the Q_ss cache reproduces the frozen M6 baseline (V_f, f_f) to 1e-9 relative, both Mach numbers
* every primary and diagnostic case: p-k converged, no warnings, p-k vs k-method neutral point < 0.1 % (V, omega)
  (g = 0 in all M3b cases), determinant residual < 1e-8
* GAF tables of A and B equal Phi^T Q_ss Phi (reproducible), and Case R GAF from Q_ss = M6 dense table to 1e-12 (checked at
  generation for every (M, k): max_rel_err_vs_M6_table)
* M3b manifest checksums verify; M6 and M3 frozen results unchanged (separate tests)
"""
import json

import numpy as np
import pytest

from agard_flutter.reference_cases import ROOT

RES = ROOT / "results" / "m3b"
pytestmark = pytest.mark.skipif(not (RES / "prediction_manifest.json").exists(), reason="M3b results not generated")


def load(n):
    return json.load(open(RES / n, encoding="utf-8"))


def test_manifest():
    import hashlib
    man = load("prediction_manifest.json")
    for g in ("inputs_sha256", "outputs_sha256"):
        for p, h in man[g].items():
            if p.startswith("work/") and not (ROOT / p).exists():
                continue           # regenerable cache (git-ignored); verified when present
            assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h, p


def test_case_R_reproduces_frozen_M6():
    m6 = json.load(open(ROOT / "results" / "m6" / "prediction_manifest.json", encoding="utf-8"))["baseline_predictions"]
    P = load("predictions.json")["results"]
    for M in (0.499, 0.678):
        r = next(x for x in P if x["M"] == M and x["label"] == "R")["critical"]
        assert r["V"] == pytest.approx(m6[str(M)]["V"], rel=1e-9) and r["f_hz"] == pytest.approx(m6[str(M)]["f_hz"], rel=1e-9)


def test_all_cases_converged_and_cross_checked():
    for r in load("predictions.json")["results"]:
        assert r["critical"] is not None, r["label"]
        assert r["pk_all_converged"] and not r["warnings"], r["label"]
        km = r["kmethod"]
        assert abs(km["dV_rel"]) < 1e-3 and abs(km["domega_rel"]) < 1e-3, r["label"]
        assert r["critical"]["sigma_ratio"] < 1e-8, r["label"]
        assert not r["divergence_V"], r["label"]


def test_qss_cache_checks():
    files = sorted((ROOT / "work" / "m3b").glob("qss_*_perf.json"))
    if not files:
        pytest.skip("Q_ss cache not present (regenerable)")
    for p in files:
        d = json.load(open(p))
        assert d["max_rel_err_vs_direct"] < 1e-12 and d["max_rel_err_vs_M6_table"] < 1e-12


def test_exported_gaf_tables_reproducible():
    import sys
    sys.path.insert(0, str(ROOT / "tools" / "m3b"))
    if not list((ROOT / "work" / "m3b").glob("qss_32x64*.npz")):
        pytest.skip("Q_ss cache not present (regenerable)")
    from agard_flutter.coupling.gaf import GAFTable
    from m3b_common import align_to, fem_modes, gaf_table, ref_modes
    R = ref_modes()
    for X in ("A", "B"):
        tabs = gaf_table(align_to(fem_modes(X), R)[0], "32x64", "ips_rot", X)
        for t in tabs:
            s = GAFTable.load(ROOT / "data" / "processed" / "gaf" / "m3b" /
                              f"agard_weakened3_gaf_case{X}_M{str(t.mach).replace('.', 'p')}_32x64_quartic_ips_rot.npz")
            assert np.allclose(s.Q, t.Q, rtol=0, atol=1e-13 * np.abs(t.Q).max())
