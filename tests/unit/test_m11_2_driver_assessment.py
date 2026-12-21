"""M11.2: the driver assessment (tools/aerocase/flutterrun.assess_instability; CP-008 section 5, SR-002 companion).

Earliest demonstrated instability (divergence / flutter), unresolved evidence -> inconclusive (never stable), aborted
-> no statement, label / scaling invariance of the conclusion. Oracles: the closed-form divergence speed of a constant
aerodynamic stiffness, the TP2015 standard case critical point of the frozen driver (fa.critical), and the legacy
status, which must be unchanged.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools", ROOT / "tools" / "m9_1", ROOT / "tools" / "m9_5", ROOT / "tests" / "unit", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analytic as an  # noqa: E402
from aerocase.flutterrun import analyse_modal, assess_instability  # noqa: E402
from agard_flutter.coupling.gaf import GAFTable  # noqa: E402
from agard_flutter.reference_cases import load_tp2015_standard_case  # noqa: E402

S = {"interpolation": "cubic", "low_k": "none", "v_start_margin": 1.15, "k_min": 0.01, "n_k": 400, "tol_abs": 1e-12,
     "tol_rel": 1e-11}


def _assess(fa, st):
    return assess_instability(fa, st, None if fa is None else (float(fa.pk.V[0]), float(fa.pk.V[-1])))


@pytest.fixture(scope="module")
def tp():
    c = load_tp2015_standard_case()
    tab, f, _ = an.section_modal(c.section)
    s, fa, st, err = analyse_modal(tab, f, c.rho, 0.0, S, (None, 120.0, 0.5))
    assert st == "flutter_onset_found" and err is None
    return c, tab, f, fa, st


def test_flutter_case_is_classified_flutter_at_the_frozen_critical_speed(tp):
    c, tab, f, fa, st = tp
    a = _assess(fa, st)
    assert a["classification"] == "flutter" and a["unresolved"] == [] and a["ambiguous_identity_V"] == []
    assert a["first_instability"]["V_m_s"] == fa.critical["V"] and not a["first_instability"]["upper_bound_only"]


def test_conclusion_is_invariant_under_mode_permutation_sign_and_scaling(tp):
    c, tab, f, fa, st = tp
    a0 = _assess(fa, st)
    for kw in ({"perm": [1, 0], "signs": [-1, 1]}, {"modal_mass": [2.5, 0.4]}):
        t, ff, m = an.transformed(tab, f, **kw)
        _, fb, sb, _ = analyse_modal(t, ff, c.rho, 0.0, S, (None, 120.0, 0.5), m)
        b = _assess(fb, sb)
        assert b["classification"] == a0["classification"] and sb == st
        assert abs(b["first_instability"]["V_m_s"] / a0["first_instability"]["V_m_s"] - 1) <= 1e-9


def test_conclusion_does_not_depend_on_branch_labels(tp):
    """Stability conclusions independent of label permutations: reversing the order of the tracked branches (and of
    every per-record class list) changes no assessment field."""
    c, tab, f, fa, st = tp
    fb = copy.copy(fa)
    fb.pk = copy.copy(fa.pk)
    fb.pk.points = list(reversed(fa.pk.points))
    fb.stability = [copy.copy(r) for r in fa.stability]
    for r in fb.stability:
        r.tracked = list(reversed(r.tracked))
    a, b = _assess(fa, st), _assess(fb, st)
    assert a["classification"] == b["classification"] and a["first_instability"]["V_m_s"] == b["first_instability"]["V_m_s"]
    assert a["unresolved"] == b["unresolved"]


def test_unresolved_step_below_the_onset_makes_the_case_inconclusive(tp):
    c, tab, f, fa, st = tp
    Vc = fa.critical["V"]
    fb = copy.copy(fa)
    fb.pk = copy.copy(fa.pk)
    fb.pk.steps = [{"V": Vc - 5.0, "why": "two roots selected the same eigenvalue", "status": "unresolved:x; joint UNRESOLVED",
                    "notes": []}]
    a = _assess(fb, st)
    assert a["classification"] == "inconclusive" and a["unresolved_before_first_instability"] == 1
    assert "NOT a stability statement" in a["note"]
    fb.pk.steps = [{"V": Vc + 5.0, "why": "x", "status": "unresolved:x", "notes": []}]     # above the onset: listed only
    a = _assess(fb, st)
    assert a["classification"] == "flutter" and len(a["unresolved"]) == 1


def test_ambiguous_identity_is_visible_but_does_not_change_the_label_free_conclusion(tp):
    c, tab, f, fa, st = tp
    fb = copy.copy(fa)
    fb.pk = copy.copy(fa.pk)
    fb.pk.steps = [{"V": fa.critical["V"] - 5.0, "why": "x", "status": "joint:AMBIGUOUS_IDENTITY", "notes": []}]
    a = _assess(fb, st)
    assert a["classification"] == "flutter" and a["ambiguous_identity_V"] == [fa.critical["V"] - 5.0]
    assert "ambiguous branch identity" in a["note"]


def test_nonconverged_point_or_inconsistent_record_below_the_onset_is_inconclusive(tp):
    c, tab, f, fa, st = tp
    i = int(np.searchsorted(fa.pk.V, fa.critical["V"])) - 3
    fb = copy.copy(fa)
    fb.pk = copy.copy(fa.pk)
    fb.pk.points = [list(col) for col in fa.pk.points]
    fb.pk.points[0][i] = copy.copy(fa.pk.points[0][i])
    fb.pk.points[0][i].converged = False
    assert _assess(fb, st)["classification"] == "inconclusive"
    fc = copy.copy(fa)
    fc.stability = [copy.copy(r) for r in fa.stability]
    fc.stability[i].consistent = False
    assert _assess(fc, st)["classification"] == "inconclusive"


def _const_table(Q2, b=0.3, kmax=2.0):
    k = np.round(np.arange(0, 41) * kmax / 40, 12)
    return GAFTable(mach=0.0, k=k, Q=np.repeat(np.asarray(Q2, complex)[None], len(k), 0), b_ref=b, mode_ids=(1, 2))


def test_static_divergence_is_the_first_instability_with_the_closed_form_speed():
    f = np.array([2.0, 5.0])
    c1, rho = 2.0, 1.0
    V_div = np.sqrt(2 * (2 * np.pi * f[0]) ** 2 / (rho * c1))
    s, fa, st, err = analyse_modal(_const_table([[c1, 0], [0, 0]]), f, rho, 0.0, S, (None, 1.7 * V_div, V_div / 50))
    a = _assess(fa, st)
    assert a["first_instability"]["kind"] == "divergence" and abs(a["first_instability"]["V_m_s"] / V_div - 1) <= 1e-6
    assert a["classification"] in ("divergence", "inconclusive") and a["classification"] != "no_instability_in_sweep"


def test_sweep_ending_below_every_instability_is_no_instability_in_sweep_only(tp):
    c, tab, f, fa, st = tp
    _, fb, sb, _ = analyse_modal(tab, f, c.rho, 0.0, S, (None, 0.8 * fa.critical["V"], 0.5))
    a = _assess(fb, sb)
    assert sb == "no_onset_in_sweep" and a["classification"] == "no_instability_in_sweep"
    assert "nothing is stated beyond it" in a["note"]


@pytest.mark.parametrize("status", ["rejected_k_range", "aborted_k_range", "aborted_error"])
def test_aborted_status_gives_no_stability_statement(status):
    a = assess_instability(None, status, None)
    assert a["classification"] == "aborted" and a["first_instability"] is None


def test_OI59_frozen_collapse_is_reported_unresolved_and_the_case_inconclusive(monkeypatch):
    """OI-59 (SR-002 stage 1): the frozen bisection cannot resolve T8 point 19 at 26.934 m/s (two tracked roots on one
    eigenvalue). Before M11.2 the sweep read 'no_onset_in_sweep' with a warning only; now the step is recorded in
    PKSweep.steps and the driver classifies the case INCONCLUSIVE (never stable). The joint re-solve (stage 2) is
    deferred (M11.2 report section 4). M11.3: pinned with the SR-003 continuation switched OFF (continuation=False
    reproduces the stage-1 path); the SR-003 behaviour is pinned in the test below."""
    import functools
    import hump_search as hs
    from hump_point_diag import combo_of
    from agard_flutter import flutter3d, pk_solver
    monkeypatch.setattr(flutter3d, "pk_sweep", functools.partial(pk_solver.pk_sweep, continuation=False))
    c = load_tp2015_standard_case()
    tab, f, sw = hs.sweep_of(hs.section(c, *combo_of(19)), c.rho)
    s, fa, st, err = analyse_modal(tab, f, c.rho, 0.0, hs.SETTINGS, (None, 27.5, sw[2]))
    assert st == "no_onset_in_sweep" and err is None                          # legacy status unchanged
    assert fa.pk.steps and abs(fa.pk.steps[0]["V"] - 26.934) < 1e-3
    assert fa.pk.steps[0]["status"] == "unresolved:two roots selected the same eigenvalue"
    assert any("unresolved after" in w for w in fa.pk.warnings)                # frozen warning text unchanged
    a = _assess(fa, st)
    assert a["classification"] == "inconclusive" and a["n_unresolved"] == len(fa.pk.steps)
    assert len(a["unresolved"]) <= 100


def test_OI59_sr003_continuation_resolves_point_19():
    """SR-003 (M11.3): the same sweep engages the certified continuation at the frozen failure (26.934 m/s), recognises
    the p-k fold pair (birth, death) and the S-curve of column 0, and leaves no unresolved evidence: the driver states
    no instability inside 17.5..27.5 m/s (NOT a stability statement beyond it; divergence lies at 76.2 m/s)."""
    import hump_search as hs
    from hump_point_diag import combo_of
    c = load_tp2015_standard_case()
    tab, f, sw = hs.sweep_of(hs.section(c, *combo_of(19)), c.rho)
    s, fa, st, err = analyse_modal(tab, f, c.rho, 0.0, hs.SETTINGS, (None, 27.5, sw[2]))
    assert st == "no_onset_in_sweep" and err is None
    cont = fa.pk.continuation
    assert cont is not None and abs(cont["engaged_at_V"] - 26.934) < 1e-3
    assert cont["trigger"] == "two roots selected the same eigenvalue" and not cont["budget_exhausted"]
    assert fa.pk.steps[0]["status"].startswith("sr003:continuation engaged")
    assert [e["kind"] for e in cont["events"]] == ["FOLD_BIRTH", "FOLD_DEATH", "S_CURVE"]
    assert all(cs["complete"] for cs in fa.pk.census)
    a = _assess(fa, st)
    assert a["classification"] == "no_instability_in_sweep" and a["n_unresolved"] == 0
    assert a["continuation"]["events"] == ["FOLD_BIRTH", "FOLD_DEATH", "S_CURVE"] and a["continuation"]["columns_ended"] == []
    assert "certified continuation (SR-003" in a["note"] and not a["continuation"]["work_limit_reached"]
    # step 54 of the frozen grid (V0 + 54 dV, the OI-59 collapse): two DISTINCT columns, each an independently verified
    # consistent root (k = Im p b/V, relative QEP residual at round-off) -- the root the frozen tracker lost is tracked
    from agard_flutter.pk_solver import pk_eigensystem
    V54 = float(fa.pk.V[0]) + 54 * sw[2]
    i = int(np.argmin(np.abs(np.asarray(fa.pk.V) - V54)))
    assert abs(fa.pk.V[i] - V54) < 1e-9 * V54
    ps = [col[i].p for col in fa.pk.points]
    assert all(np.isfinite(ps)) and abs(ps[0] - ps[1]) > 1e-3 * abs(ps[0])
    for col in fa.pk.points:
        pt = col[i]
        k = pt.p.imag * s.b_ref / V54
        assert abs(k - pt.k) <= 1e-10 * k
        _, _, (M, B, K) = pk_eigensystem(s, V54, k)
        F = M * pt.p ** 2 + B * pt.p + K
        sv = np.linalg.svd(F, compute_uv=False)
        assert sv[-1] / (abs(pt.p) ** 2 * np.linalg.norm(M, 2) + abs(pt.p) * np.linalg.norm(B, 2) + np.linalg.norm(K, 2)) < 1e-12


def test_numerically_neutral_root_is_not_an_instability(tp):
    """M11.2 reconstruction finding: the inert in-plane AGARD mode has g = +1.4e-14 at V_start; the record-based evidence
    must apply the neutrality rule (g > 1e-9, formulation section 4.5), never report flutter at V_start."""
    c, tab, f, fa, st = tp
    fb = copy.copy(fa)
    fb.pk = copy.copy(fa.pk)
    fb.pk.points = [list(col) for col in fa.pk.points]
    for i in range(len(fb.pk.V)):                                # make branch 0 'neutral-unstable' everywhere
        pt = copy.copy(fb.pk.points[0][i])
        pt.p = complex(1e-15 * abs(pt.p.imag), pt.p.imag) if pt.oscillatory else pt.p
        fb.pk.points[0][i] = pt
    from agard_flutter.stability import RootClass
    fb.stability = [copy.copy(r) for r in fa.stability]
    for r in fb.stability:                                         # as in the AGARD records: class 'unstable' from Re p > 0
        r.tracked = [RootClass.UNSTABLE_OSCILLATORY] + list(r.tracked[1:])
    assert fb.stability[0].unstable                                # the pre-fix rule would have reported V_start
    a = _assess(fb, st)
    assert a["first_instability"]["V_m_s"] == fa.critical["V"] and a["classification"] == "flutter"


def _fake_continued(census, n=3):
    """Minimal continued-sweep stand-in: two columns WITHOUT roots (NaN, e.g. fold-terminated) on every row, the census
    carrying the label-free roots."""
    from types import SimpleNamespace as NS
    from agard_flutter.pk_solver import PKPoint
    V = [float(c["V"]) for c in census]
    nan = complex(np.nan, np.nan)
    col = [PKPoint(v, nan, float("nan"), np.full(2, np.nan, complex), False, 0, "sr003:fold-terminated", float("nan"),
                   False, float("nan"), []) for v in V]
    pk = NS(V=np.array(V), points=[list(col), list(col)], steps=[], census=census,
            continuation={"engaged_at_V": V[0], "trigger": "test", "events": [{"kind": "FOLD_TERMINATED", "column": 0,
                          "V_interval": [V[0], V[1]], "ids": [0]}], "evals": 10, "budget_exhausted": False})
    recs = [NS(V=v, static_unstable=0, consistent=True) for v in V]
    return NS(pk=pk, stability=recs, divergence=[], critical=None, continuation={})


def _row(V, roots, complete=True, reasons=()):
    return {"V": V, "complete": complete, "roots_p": roots, "reasons": list(reasons)}


def test_census_root_without_a_column_is_an_instability_candidate():
    """SR-003: an unstable consistent root that no column follows (columns ended at a fold) is never treated as stable:
    the first complete census row with g > G_NOISE is an upper-bound flutter candidate."""
    fa = _fake_continued([_row(10.0, [[-1.0, 50.0]]), _row(11.0, [[-1e-12, 50.0]]), _row(12.0, [[0.5, 50.0]])])
    a = _assess(fa, "no_onset_in_sweep")
    assert a["classification"] == "flutter" and a["first_instability"]["V_m_s"] == 12.0
    assert a["first_instability"]["upper_bound_only"] and a["first_instability"]["previous_stable_record_V_m_s"] == 11.0
    assert a["continuation"]["columns_ended"] == [0]


def test_incomplete_census_row_before_an_instability_is_inconclusive():
    fa = _fake_continued([_row(10.0, [[-1.0, 50.0]]), _row(11.0, None, complete=False, reasons=["sign change of G inside "
                          "an uncertified interval"]), _row(12.0, [[0.5, 50.0]])])
    a = _assess(fa, "no_onset_in_sweep")
    assert a["classification"] == "inconclusive" and a["unresolved_before_first_instability"] == 1
    assert "census incomplete" in a["unresolved"][0]["reason"]
    fa2 = _fake_continued([_row(10.0, [[-1.0, 50.0]]), _row(11.0, [[-1.0, 50.0]]), _row(12.0, None, complete=False)])
    a2 = _assess(fa2, "no_onset_in_sweep")
    assert a2["classification"] == "inconclusive"                      # never "no instability" with an incomplete row
