"""M17 verification matrix (docs/m17/preregistration.md section 7; acceptance criteria section 5).

Categories (never mixed): SV software verification, NR numerical regression, IS independent solver comparison,
SR synthetic robustness. Nothing here is experimental validation (EV). Tolerances are the preregistered ones.

  #2  SR  TP-2015 section, sweep ending below the onset        -> no_onset_in_resolved_sweep
  #3  SR  same section at 8x / 16x density                     -> fold / incomplete start set refused: inconclusive (B-2)
          32x density                                           -> the scan never leaves the k range (C2)
  #4  SR  dV halved                                             -> refined onset V within 1e-6 relative
  #5  SR  cubic vs linear GAF interpolation (sensitivity)       -> onset shift <= 1e-3 relative, reported
  #6  SR  non-finite GAF                                        -> numerical_failure
  #11 NR+IS OI-60 fixture (20 kB GAF asset)                     -> A2-A4 and P1 (the frozen run-2 values are in the asset test)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools" / "m9_5", ROOT / "tools" / "pk_export"):
    sys.path.insert(0, str(p))

import analytic as an  # noqa: E402
from aerocase import outcome as O  # noqa: E402
from aerocase.flutterrun import analyse_modal, assess_instability  # noqa: E402

from agard_flutter.coupling.gaf import GAFTable  # noqa: E402
from agard_flutter.reference_cases import load_tp2015_standard_case  # noqa: E402

S = {"interpolation": "cubic", "low_k": "none", "v_start_margin": 1.15, "k_min": 0.01, "n_k": 400, "tol_abs": 1e-12,
     "tol_rel": 1e-11}
ASSET = ROOT / "tests/data/m17/oi60_fixture_gaf.npz"
ASSET_SHA = "181c28435cffee3a61094b30d2414228c4189e569dd0696b3f1f059208145739"
#: frozen M16 run 2 (build 0.15.0.dev0) and the M17 reproduction (verification_logs/M17_evidence): root 0 at the 7 speeds
RUN2_G0 = [2.299119191649509, 2.3667635568427743, 2.4346076153252483, 2.502598242807529, 2.570678979350304,
           2.638791167454301, 2.7068751723754905]
RUN2_F0 = [23.794267150387512, 23.86502718753378, 23.941291081250714, 24.023546618652848, 24.11226131721717,
           24.207874684774147, 24.310790312954094]


@pytest.fixture(scope="module")
def tp():
    c = load_tp2015_standard_case()
    tab, f, _ = an.section_modal(c.section)
    return c, tab, f


def outcome_of(fa, st):
    a = assess_instability(fa, st, (float(fa.pk.V[0]), float(fa.pk.V[-1])) if fa is not None else None)
    return O.derive(st, a, [float(fa.pk.V[0]), float(fa.pk.V[-1])] if fa is not None else None), a


def onset(tab, f, rho, sweep, settings=S):
    s, fa, st, err = analyse_modal(tab, f, rho, 0.0, settings, sweep)
    assert err is None and st == "flutter_onset_found"
    return fa.critical["V"], fa


# ---------------------------------------------------------------------------------------------- #2 stable sweep
def test_2_sweep_below_onset_is_no_onset_in_resolved_sweep(tp):
    c, tab, f = tp
    Vf, _ = onset(tab, f, c.rho, (None, 120.0, 0.5))
    s, fa, st, err = analyse_modal(tab, f, c.rho, 0.0, S, (None, 0.9 * Vf, 0.5))
    oc, a = outcome_of(fa, st)
    assert st == "no_onset_in_sweep" and a["classification"] == "no_instability_in_sweep"
    assert oc["outcome"] == "no_onset_in_resolved_sweep" and oc["conclusive"]


# ---------------------------------------------------------------------------------------------- #3 dense sections
# Observed (M17, Amendment B-2): at 8x / 16x density the frozen continuation left 2 926 / 11 703 leaves unresolved. With
# SR-010 the remaining entries are the ones the preregistered certification correctly refuses: a FOLD (two consistent
# roots of one branch annihilate; the census count drops by 2 while one tracked root is lost) at 8x, and an incomplete
# tracked set at V0 at 16x (census 3 roots, 1 tracked). Both stay unresolved -> inconclusive, never a stability statement.
def _section(tp, mult):
    c, tab, f = tp
    s, fa, st, err = analyse_modal(tab, f, c.rho * mult, 0.0, S, (None, 120.0, 0.5))
    assert err is None
    return fa, st


def test_3_8x_fold_is_refused_endpoint_certified_inconclusive(tp):
    fa, st = _section(tp, 8)
    cont = fa.continuation
    assert len(cont["unresolved"]) == 1 and 0.85 < cont["unresolved"][0] < 0.9        # frozen: 2 926
    (ev,) = cont["events"]
    assert ev["kind"] == "ROOT_LEFT_OSCILLATORY_DOMAIN" and not ev["certified"]
    cs, ce = ev["census_start"], ev["census_end"]
    assert cs["n_census"] - ce["n_census"] == 2                       # pair annihilation, not a single-root exit
    assert cont["endpoint_certified"] is True and cont["endpoint_census"]["census"]["static_unstable"] == 0
    oc, a = outcome_of(fa, st)
    assert a["classification"] == "inconclusive" and not oc["conclusive"]


def test_3_16x_incomplete_start_set_inconclusive(tp):
    fa, st = _section(tp, 16)
    cont = fa.continuation
    assert len(cont["unresolved"]) == 2 and cont["unresolved"][-1] == 1.0                # frozen: 11 703
    end = cont["endpoint_census"]["census"]
    assert cont["endpoint_certified"] is False and end["complete"] and end["n_census"] == 3 and end["n_tracked"] == 1
    oc, a = outcome_of(fa, st)
    assert a["classification"] == "inconclusive" and not oc["conclusive"]


def _caller_lines():
    import linecache
    f, out = sys._getframe(2), []
    while f is not None:
        out.append(linecache.getline(f.f_code.co_filename, f.f_lineno).strip())
        f = f.f_back
    return out


def test_3b_32x_scan_never_leaves_the_k_range(tp, monkeypatch):
    """C2 (Codex review B F11): the frozen run failed in the pk_solve global SCAN (k = 2.0129 > k_max = 2). Every k the
    scan samples is recorded (non-vacuous: the scan IS reached) and stays <= k_max; the run still stops on a k-range
    exit of the fixed-point iterate (a genuine exit, census at V0 incomplete above k_max), reported as numerical_failure."""
    import agard_flutter.pk_solver as PKS
    c, tab, f = tp
    scan_k, origin = [], {}
    eig = PKS.pk_eigensystem

    def wrapped(system, V, k):
        lines = _caller_lines()
        if any("for kk in ks" in ln for ln in lines):
            scan_k.append(float(k))
        try:
            return eig(system, V, k)
        except ValueError:
            origin.setdefault("lines", lines)
            raise

    monkeypatch.setattr(PKS, "pk_eigensystem", wrapped)
    s, fa, st, err = analyse_modal(tab, f, c.rho * 32, 0.0, S, (None, 120.0, 0.5))
    assert scan_k and max(scan_k) <= tab.k[-1]                          # the scan ran, and only inside the table
    assert st == "aborted_k_range" and "2.0577" in err
    assert any("pj, xj, mats, mj = evaluate(k)" in ln for ln in origin["lines"][:3])    # fixed-point iterate, not the scan
    assert O.derive(st, None, None)["outcome"] == "numerical_failure"


@pytest.mark.xfail(strict=True, reason="Amendment A-9 / B-6: NOT MET. The census at V0 (static count 1) expects 'unstable "
                   "at V0' for the 32x section; the analysis stops on a k-range exit (numerical_failure). Kept visible.")
def test_3c_32x_expected_unstable_at_v0_per_census(tp):
    c, tab, f = tp
    s, fa, st, err = analyse_modal(tab, f, c.rho * 32, 0.0, S, (None, 120.0, 0.5))
    a = assess_instability(fa, st, None if fa is None else (float(fa.pk.V[0]), float(fa.pk.V[-1])))
    assert O.derive(st, a, None)["outcome"] == "unstable_at_sweep_start"


# ---------------------------------------------------------------------------------------------- #4 / #5 sensitivity
def test_4_onset_independent_of_sweep_step(tp):
    c, tab, f = tp
    V1, _ = onset(tab, f, c.rho, (None, 120.0, 0.5))
    V2, _ = onset(tab, f, c.rho, (None, 120.0, 0.25))
    assert abs(V2 - V1) / V1 <= 1e-6


def test_5_onset_sensitivity_to_gaf_interpolation(tp):
    c, tab, f = tp
    V1, _ = onset(tab, f, c.rho, (None, 120.0, 0.5))
    V2, _ = onset(tab, f, c.rho, (None, 120.0, 0.5), dict(S, interpolation="linear"))
    print(f"interpolation sensitivity: cubic {V1:.9g}  linear {V2:.9g}  rel {(V2 - V1) / V1:.3e}")
    assert abs(V2 - V1) / V1 <= 1e-3


# ---------------------------------------------------------------------------------------------- #6 numerical failure
def test_6_non_finite_gaf_is_numerical_failure(tp):
    """A non-finite GAF reaching the driver is an error status -> numerical_failure (M17: GAFTable accepts it and the
    interpolator construction raised out of analyse_modal: an unhandled crash instead of a status)."""
    c, tab, f = tp
    Q = tab.Q.copy()
    Q[len(tab.k) // 2:, 0, 1] = np.nan
    bad = GAFTable(mach=tab.mach, k=tab.k, Q=Q, b_ref=tab.b_ref, mode_ids=tab.mode_ids, meta=tab.meta)
    s, fa, st, err = analyse_modal(bad, f, c.rho, 0.0, S, (None, 120.0, 0.5))
    oc = O.derive(st, assess_instability(fa, st, None), None)
    assert fa is None and st == "aborted_error" and oc["outcome"] == "numerical_failure" and not oc["conclusive"]


# ---------------------------------------------------------------------------------------------- #11 OI-60 fixture
@pytest.fixture(scope="module")
def fixture_run():
    import hashlib
    assert hashlib.sha256(ASSET.read_bytes()).hexdigest() == ASSET_SHA
    z = np.load(ASSET, allow_pickle=False)
    meta = json.loads(str(z["meta_json"][()]))
    tab = GAFTable(mach=meta["mach"], k=z["k"], Q=z["Q"], b_ref=meta["b_ref_m"], mode_ids=tuple(int(m) for m in z["mode_ids"]),
                   meta={"units": "Q [m]"})
    sw = meta["sweep"]
    import agard_flutter.pk_solver as pks
    frozen, n = pks.pk_solve, {"calls": 0}

    def counted(*a, **k):
        n["calls"] += 1
        return frozen(*a, **k)

    pks.pk_solve = counted

    def progress(d):                                    # review B F12: continuation calls counted at pk_sweep_start
        if d.get("phase") == "pk_sweep_start":
            n.setdefault("cont", n["calls"])
    try:
        s, fa, st, err = analyse_modal(tab, z["freq_hz"], meta["rho_kg_m3"], meta["g_struct"], meta["settings"],
                                       (sw["V_start"], sw["V_end"], sw["dV"]), progress=progress)
    finally:
        pks.pk_solve = frozen
    return s, fa, st, err, n


def test_11_fixture_A2_one_certified_loss_event(fixture_run):
    s, fa, st, err, _ = fixture_run
    cont = fa.continuation
    assert cont["unresolved"] == [] and cont["endpoint_certified"] is True
    (ev,) = cont["events"]
    assert ev["kind"] == "ROOT_LEFT_OSCILLATORY_DOMAIN" and ev["certified"] and ev["root"] == 1
    lo, hi = ev["frac_interval"]
    assert (lo, hi) == (0.49335937500000004, 0.49340820312500006)            # = the frozen transition leaf (F1)
    assert ev["census_start"]["n_census"] - ev["census_end"]["n_census"] == 1


def test_11_fixture_A3_values_equal_frozen_run2(fixture_run):
    s, fa, st, err, _ = fixture_run
    pts0 = fa.pk.points[0]
    assert np.allclose([p.g for p in pts0], RUN2_G0, rtol=1e-8, atol=0)
    assert np.allclose([p.freq_hz for p in pts0], RUN2_F0, rtol=1e-8, atol=0)
    assert all(not p.oscillatory for p in fa.pk.points[1])                  # root 1 real at all 7 speeds (as frozen)


def test_11_fixture_A3_against_frozen_worktree_run(fixture_run):
    """Amendment A-9: per root label and speed |p_new - p_frozen| / |p_frozen| <= 1e-8 against the frozen run computed in
    the M16 baseline worktree on the same asset (tools/m17/bench_fixture.py, verification_logs/M17_evidence/bench);
    QEP residual <= 1e-8 and |Im p b/V - k| <= 1e-12 + 1e-11 k for every converged point."""
    s, fa, st, err, _ = fixture_run
    z = np.load(ROOT / "verification_logs/M17_evidence/bench/before_fixture.npz", allow_pickle=False)
    assert np.array_equal(z["V"], fa.pk.V)
    pn, pf = fa.pk.array("p"), z["p"]
    assert np.all(np.abs(pn - pf) <= 1e-8 * np.abs(pf))
    assert np.array_equal(fa.pk.array("oscillatory"), z["oscillatory"])
    assert np.array_equal(fa.pk.array("converged"), z["converged"])
    for col in fa.pk.points:
        for pt in col:
            if pt.converged:
                assert pt.residual <= 1e-8


def _independent_consistency(s, fa):
    """max over converged points of |Im p(k) b/V - k| / (1e-12 + 1e-11 k), p(k) from a NEW eigen-solve at the point's k."""
    from agard_flutter.pk_solver import pk_eigensystem
    worst = 0.0
    for col in fa.pk.points:
        for pt in col:
            if pt.converged:
                P = pk_eigensystem(s, pt.V, pt.k)[0]
                pe = P[np.argmin(np.abs(P - pt.p))]
                worst = max(worst, abs(pe.imag * s.b_ref / pt.V - pt.k) / (1e-12 + 1e-11 * pt.k))
    return worst


def test_11_fixture_A9_consistency_measured(fixture_run):
    """Codex review B F12: the A-9 consistency evaluated INDEPENDENTLY (new eigen-solve at k). Measured worst ratio 1.86
    (1.68e-11 against 9.0e-12 at V = 302 m/s), from the frozen fixed-point acceptance (|dk| at the previous iterate,
    SR-002: consistency gate not applied on that path). Pre-existing: the frozen worktree run (before_fixture.npz) has the
    same worst ratio 1.862 at the same point (V 302 m/s, root 4); the tracked values are not bitwise equal to it (max
    |dp| 2.1e-8 1/s, |dk| 1.7e-11; A3 relative 1e-8 met). Pinned here so that any change is seen."""
    s, fa, *_ = fixture_run
    w = _independent_consistency(s, fa)
    print(f"A-9 independent consistency, worst ratio to tolerance: {w:.4g}")
    assert 1.0 < w < 2.0


@pytest.mark.xfail(strict=True, reason="Amendment A-9 consistency criterion in its INDEPENDENT form is NOT MET by the frozen "
                   "pk_solve fixed-point acceptance (worst 1.86 x tolerance on the OI-60 fixture); pre-existing, kept visible")
def test_11_fixture_A9_consistency_within_tolerance(fixture_run):
    s, fa, *_ = fixture_run
    assert _independent_consistency(s, fa) <= 1.0


def test_11_fixture_A4_outcome_unstable_at_sweep_start(fixture_run):
    s, fa, st, err, _ = fixture_run
    oc, a = outcome_of(fa, st)
    assert st == "no_onset_in_sweep"                                        # the legacy status is unchanged
    assert a["n_unresolved"] == 0 and a["classification"] == "flutter"
    assert oc["outcome"] == "unstable_at_sweep_start" and oc["conclusive"] and oc["first_instability"]["V_m_s"] == fa.pk.V[0]


def test_11_fixture_P1_pk_solve_calls(fixture_run):
    *_, n = fixture_run
    print(f"fixture pk_solve calls: continuation {n['cont']}, whole analysis {n['calls']}")
    assert n["cont"] <= 2077                            # P1 (continuation only, Amendment A-11)
