"""M6 regression: frozen AGARD flutter predictions (results/m6), dense GAF tables, interpolation in k.

Criteria (docs/m6_preregistration.md, fixed before the first flutter run):
* frozen manifest: every input/output SHA-256 unchanged (predictions cannot be altered after validation);
* reproducibility: re-running the baseline case reproduces the frozen V_f and f_f to 1e-9 (relative);
* p-k vs k-method neutral point within 0.1 % in V and omega; determinant residual sigma_min/sigma_max < 1e-8;
* all oscillatory p-k points converged in the baseline sweeps; no unresolved tracking warnings;
* dense tables equal the M5 production tables at the M5 nodes (1e-12);
* selected GAF interpolation: estimated error of the dense table < 0.5 % (modes 1-4, 0.05 <= k <= 1).
"""
import json
import sys

import numpy as np
import pytest

from agard_flutter.reference_cases import ROOT

RES = ROOT / "results" / "m6"
sys.path.insert(0, str(ROOT / "tools" / "m6"))

pytestmark = pytest.mark.skipif(not (RES / "prediction_manifest.json").exists(), reason="M6 results not generated")


def load(name):
    return json.load(open(RES / name, encoding="utf-8"))


def test_frozen_manifest_checksums():
    """Every frozen file matches its SHA-256 exactly; the benchmark register is append-only (M3 change, documented in
    M3 report §2): its frozen snapshot matches the hash and all frozen rows are unchanged in the current register."""
    from m6_common import APPEND_ONLY, sha256, verify_frozen_manifest
    man = load("prediction_manifest.json")
    assert man["frozen"] is True
    assert verify_frozen_manifest(man) == []
    for p, snap in APPEND_ONLY.items():
        assert sha256(ROOT / snap) == man["inputs_sha256"][p]
    exact = [p for g in ("inputs_sha256", "outputs_sha256") for p in man[g] if p not in APPEND_ONLY]
    assert all(sha256(ROOT / p) == man[g][p] for g in ("inputs_sha256", "outputs_sha256") for p in man[g] if p in exact)


def test_gaf_dense_tables_and_interpolation_selection():
    g = load("gaf_interpolation.json")
    assert all(v < 1e-12 for v in g["consistency_with_M5"].values())
    sel = g["selection"]
    assert sel["scores"][f"{sel['method']}/{sel['lowk']}"] == min(sel["scores"].values())
    assert g["dense_table_loo_max_0.05_1"] < 5e-3


@pytest.mark.parametrize("M", [0.499, 0.678])
def test_baseline_pk_kmethod_determinant(M):
    P = load("predictions.json")["results"]
    for lab in ("A baseline", "B hybrid"):
        r = next(r for r in P if r["case"]["mach"] == M and r["case"]["label"] == lab)
        c, km = r["critical"], r["kmethod"]
        assert c is not None and r["pk_all_converged"] and not r["warnings"]
        assert abs(km["dV_rel"]) < 1e-3 and abs(km["domega_rel"]) < 1e-3 and km["mac_with_pk"] > 0.999
        assert c["sigma_ratio"] < 1e-8 and km["sigma_ratio"] < 1e-8
        assert not r["divergence_V"]


@pytest.mark.parametrize("M", [0.499, 0.678])
def test_baseline_reproducible(M):
    from m6_common import make_case, run_case
    P = load("predictions.json")["results"]
    frozen = next(r for r in P if r["case"]["mach"] == M and r["case"]["label"] == "A baseline")["critical"]
    r = run_case(make_case(M, "A baseline"))["critical"]
    assert r["V"] == pytest.approx(frozen["V"], rel=1e-9) and r["f_hz"] == pytest.approx(frozen["f_hz"], rel=1e-9)


@pytest.mark.parametrize("M", [0.499, 0.678])
def test_solver_numerics_converged(M):
    """V step, p-k tolerances and k-method sampling change V_f by < 0.01 % (pre-registered)."""
    P = {r["case"]["label"]: r for r in load("predictions.json")["results"] if r["case"]["mach"] == M}
    V0 = P["A baseline"]["critical"]["V"]
    for lab in ("A dV 1.0", "A dV 5.0", "A dV 10.0", "A tol 1e-6/1e-5"):
        assert abs(P[lab]["critical"]["V"] / V0 - 1) < 1e-4, lab
    for lab in ("A n_k 200", "A n_k 800"):
        assert abs(P[lab]["kmethod"]["V"] / V0 - 1) < 1e-4, lab
