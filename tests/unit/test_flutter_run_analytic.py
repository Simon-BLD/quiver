"""M9.5 analytic tests of the case-driven flutter execution core (docs/m9_5_preregistration.md §4 T0-T9, G2, G3).

The execution core is ``tools/aerocase/flutterrun.analyse_modal`` (modal system assembly + the frozen flutter3d.analyse);
the analytic systems are built in tools/m9_5/analytic.py (Theodorsen typical section in unit-modal-mass modal form).
Tolerances are the preregistered ones; no value is tuned.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools", ROOT / "tools" / "m9_5"):
    sys.path.insert(0, str(p))

import analytic as an  # noqa: E402
from aerocase import flightstate  # noqa: E402
from aerocase.flutterrun import FIXED_SOLVER, analyse_modal, modal_system, solver_settings  # noqa: E402

from agard_flutter.coupling.gaf import GAFTable  # noqa: E402
from agard_flutter.coupling.gaf_interp import GAFInterpolator  # noqa: E402
from agard_flutter.k_method import solve_flutter_determinant  # noqa: E402
from agard_flutter.pk_solver import pk_solve  # noqa: E402
from agard_flutter.reference_cases import load_tp2015_standard_case  # noqa: E402
from agard_flutter.units import FT  # noqa: E402

S = {"interpolation": "cubic", "low_k": "none", "v_start_margin": 1.15, "k_min": 0.01, "n_k": 400, "tol_abs": 1e-12,
     "tol_rel": 1e-11}
SWEEP = (None, 120.0, 0.5)                      # auto start, V_end [m/s], dV [m/s]


@pytest.fixture(scope="module")
def tp():
    c = load_tp2015_standard_case()
    tab, f, Phi = an.section_modal(c.section)
    return c, tab, f


def _run(tab, f, rho, g=0.0, sweep=SWEEP, modal_mass=None, settings=S):
    s, fa, st, err = analyse_modal(tab, f, rho, g, settings, sweep, modal_mass)
    return s, fa, st, err


@pytest.fixture(scope="module")
def t2(tp):
    c, tab, f = tp
    s, fa, st, err = _run(tab, f, c.rho)
    assert st == "flutter_onset_found" and err is None
    return fa.critical


def _rel(a, b):
    return abs(a - b) / abs(b)


# ------------------------------------------------------------------------------------------------ T0
def test_T0_modal_system_equals_agard_system_bitwise():
    from agard_flutter.coupling.modal import load_weakened3
    from agard_flutter.flutter3d import agard_system
    ms = load_weakened3((1, 2, 3, 4, 5, 6))
    tab = GAFTable.load(ROOT / "data/processed/gaf/m6_dense/agard_weakened3_gaf_M0p499_32x64_quartic_ips_rot_dense.npz")
    Qk = GAFInterpolator(tab, "cubic", "none", tuple(ms.mode_ids))
    for g in (0.0, 0.02):
        a = agard_system(ms, Qk, 0.427764, g)
        b = modal_system(ms.freq_hz, Qk, 0.427764, g, None, ms.mode_ids)
        for k in ("M", "B", "K", "K_hyst", "W"):
            assert np.array_equal(getattr(a, k), getattr(b, k)), k
        assert a.b_ref == b.b_ref and a.rho == b.rho and a.Q is b.Q


def test_modal_system_rejects_mode_set_mismatch(tp):
    c, tab, f = tp
    with pytest.raises(ValueError, match="mode sets differ"):
        modal_system(f, GAFInterpolator(tab, "cubic", "none", tab.mode_ids), c.rho, 0.0, None, (2, 1))


# ------------------------------------------------------------------------------------------------ T1
@pytest.mark.parametrize("g", [0.0, 0.03])
def test_T1_zero_aerodynamics_gives_in_vacuo_roots(tp, g):
    c, tab, f = tp
    z = GAFTable(mach=0.0, k=tab.k, Q=np.zeros_like(tab.Q), b_ref=tab.b_ref, mode_ids=tab.mode_ids)
    s, fa, st, err = _run(z, f, c.rho, g, (None, 60.0, 2.0))
    assert st == "no_onset_in_sweep" and fa.critical is None and not fa.pk_points
    fr, gg = fa.pk.array("freq_hz"), fa.pk.array("g")
    assert np.abs(fr / (f * np.sqrt(1 - g**2 / 4))[None, :] - 1).max() <= 1e-10     # p = -g w/2 +- i w sqrt(1 - g^2/4)
    assert np.abs(gg + g / np.sqrt(1 - g**2 / 4)).max() <= 1e-10                       # reported g = 2 Re p / Im p


# ------------------------------------------------------------------------------------------------ T2
def test_T2_tp2015_standard_case_through_the_driver_core(tp, t2):
    c, tab, f = tp
    ref = c.reference
    assert abs(t2["V"] / FT - ref["V_f_ft_s"]["NACA496"]) <= 0.005
    assert abs(t2["k"] - ref["k_f"]["NACA496"]) <= 0.00005


def test_T2_critical_point_satisfies_the_flutter_determinant(tp, t2):
    """Independent path: the flutter determinant (k_method.solve_flutter_determinant) from the p-k point."""
    c, tab, f = tp
    s, fa, st, err = _run(tab, f, c.rho)
    fd = solve_flutter_determinant(s, t2["k"], t2["V"])
    assert _rel(t2["V"], fd.V) <= 1e-8 and _rel(t2["k"], fd.k) <= 1e-8


# ------------------------------------------------------------------------------------------------ T3 / T4
def test_T3_modal_rescaling_is_invariant(tp, t2):
    c, tab, f = tp
    t, ff, m = an.transformed(tab, f, modal_mass=[2.5, 0.4])
    _, fa, st, _ = _run(t, ff, c.rho, modal_mass=m)
    for k in ("V", "f_hz", "k"):
        assert _rel(fa.critical[k], t2[k]) <= 1e-9, k


def test_T4_mode_permutation_and_sign_are_invariant(tp, t2):
    c, tab, f = tp
    t, ff, _ = an.transformed(tab, f, perm=[1, 0], signs=[-1, 1])
    _, fa, st, _ = _run(t, ff, c.rho)
    for k in ("V", "f_hz", "k"):
        assert _rel(fa.critical[k], t2[k]) <= 1e-9, k
    assert fa.critical["branch"] == t2["branch"]                      # labels: ascending in-vacuo frequency


# ------------------------------------------------------------------------------------------------ T5
def test_T5_consistent_length_unit_scaling(tp, t2):
    """The same physical section in millimetres: b' = 1000 b, m' = m / 1000, rho' = rho / 1e9 -> V' = 1000 V, k equal."""
    c, _, _ = tp
    lam = 1000.0
    tab, f, _ = an.section_modal(an.scaled_section(c.section, lam))
    _, fa, st, _ = _run(tab, f, c.rho / lam**3, sweep=(None, 120.0 * lam, 0.5 * lam))
    assert _rel(fa.critical["V"], lam * t2["V"]) <= 1e-9
    assert _rel(fa.critical["k"], t2["k"]) <= 1e-9
    assert _rel(fa.critical["f_hz"], t2["f_hz"]) <= 1e-9


# ------------------------------------------------------------------------------------------------ T6
def test_T6_structural_damping_raises_V_and_satisfies_the_qep(tp, t2):
    c, tab, f = tp
    g = 0.03
    s, fa, st, _ = _run(tab, f, c.rho, g)
    cr = fa.critical
    assert cr["V"] > t2["V"]                                            # damping is stabilising here
    Qk = GAFInterpolator(tab, "cubic", "none", tab.mode_ids)
    w = 2 * np.pi * cr["f_hz"]
    d = an.qep_det(Qk, f, c.rho, g, tab.b_ref, cr["V"], w)              # p = i omega at g_pk = 0, viscous B = g w_i
    assert abs(d) <= 1e-9


# ------------------------------------------------------------------------------------------------ T7
def test_T7_two_decoupled_sections_give_two_onsets_on_two_branches(tp, t2):
    c, tab, f = tp
    lam = 1.3
    sec2 = an.ts.TypicalSection(b=c.section.b, a=c.section.a, x_alpha=c.section.x_alpha, r_alpha_sq=c.section.r_alpha_sq,
                                omega_h=lam * c.section.omega_h, omega_alpha=lam * c.section.omega_alpha, m=c.section.m)
    tab2, f2, _ = an.section_modal(sec2, mode_ids=(3, 4))
    both = an.block_diag_tables(tab, tab2)
    ff = np.concatenate([f, f2])
    _, fa, st, _ = _run(both, ff, c.rho, sweep=(None, 160.0, 0.5))
    on = [d for d in fa.pk_points if d["direction"] == "onset"]
    assert len(on) == 2 and len({d["branch"] for d in on}) == 2
    V = sorted(d["V"] for d in on)
    assert _rel(fa.critical["V"], t2["V"]) <= 1e-9 and _rel(V[0], t2["V"]) <= 1e-9
    assert _rel(V[1], lam * t2["V"]) <= 1e-9                           # same nondimensional problem, omega x 1.3


# ------------------------------------------------------------------------------------------------ T8 (DEV-5b)
# Owner decision 2026-12-18 (after M11.5): DEV-5 is split.
#   DEV-5a  hump-mode detection capability   SATISFIED  -> tests/unit/test_m11_4_synthetic_hump.py (passing)
#   DEV-5b  T8 hump-mode demonstration       NOT DEMONSTRATED -> this strict xfail
# The preregistered T8 criterion below (M9.5) is unchanged and not relaxed. The strict xfail records an outcome of the
# T8 grid (no onset-recovery-onset section exists in it); it is neither a solver defect nor experimental evidence.
@pytest.mark.xfail(strict=True, reason="DEV-5b T8 hump-mode demonstration NOT DEMONSTRATED: the preregistered T8 grid "
                   "contains no section with >= 3 crossings on one branch. M9.5 search: no hit, 6 points unresolved "
                   "(OI-58 aborted_error x3, OI-59 aborted_timeout x3). M11.5 full reassessment: 162/162 complete, no "
                   "recovery or second onset on any branch (verification_logs/M11_5_full_T8_reassessment_report.md). "
                   "Not a solver defect: detection capability is DEV-5a, satisfied by test_m11_4_synthetic_hump.py")
def test_T8_multiple_crossings_on_one_branch():
    """DEV-5b (originally DEV-5, M9.5 Task 11 T8): hump mode found by the documented search
    (tools/m9_5/hump_search.py); every crossing on the branch is checked against the flutter determinant and its
    direction against the sign of g on the p-k grid around it. Criterion unchanged since the M9.5 preregistration; the
    test keeps its name so earlier records stay traceable."""
    import hump_search as hs
    rec = json.loads(hs.OUT.read_text(encoding="utf-8"))
    sel = rec["selected"]
    assert sel is not None, "the documented search found no hump-mode section"
    c = load_tp2015_standard_case()
    p = sel["parameters"]
    sec = hs.section(c, p["kappa"], p["wh_wa"], p["x_alpha"], p["a"], p["r_alpha_sq"])
    tab, f, sw = hs.sweep_of(sec, c.rho)
    s, fa, st, err = analyse_modal(tab, f, c.rho, 0.0, hs.SETTINGS, sw)
    br = int(sel["hump"][0])
    cr = sorted((d for d in fa.pk_points if d["branch"] == br), key=lambda d: d["V"])
    assert len(cr) >= 3
    dirs = [d["direction"] for d in cr]
    assert all(a != b for a, b in zip(dirs, dirs[1:])) and dirs[:3] == ["onset", "recovery", "onset"]
    V = np.asarray(fa.pk.V)
    g = fa.pk.array("g")[:, br]
    for d in cr:
        fd = solve_flutter_determinant(s, d["k"], d["V"])
        assert _rel(d["V"], fd.V) <= 1e-8
        i = int(np.searchsorted(V, d["V"]))
        assert (g[i - 1] < 0 < g[i]) if d["direction"] == "onset" else (g[i - 1] > 0 > g[i])


# ------------------------------------------------------------------------------------------------ T9
def _const_table(Q2, b=0.3, kmax=2.0):
    k = np.round(np.arange(0, 41) * kmax / 40, 12)
    return GAFTable(mach=0.0, k=k, Q=np.repeat(np.asarray(Q2, complex)[None], len(k), 0), b_ref=b, mode_ids=(1, 2))


def test_T9_static_divergence_gives_a_real_root_without_eigenvector():
    import pk_eigen_export as px
    f = np.array([2.0, 5.0])
    c1, rho = 2.0, 1.0
    tab = _const_table([[c1, 0], [0, 0]])                             # D = -w^2 + w1^2 - q c1 (aero 'negative stiffness')
    V_div = np.sqrt(2 * (2 * np.pi * f[0]) ** 2 / (rho * c1))
    s, fa, st, err = analyse_modal(tab, f, rho, 0.0, S, (None, 1.7 * V_div, V_div / 50))
    assert any(abs(v / V_div - 1) <= 1e-6 for v in fa.divergence)
    osc = np.array([[pt.oscillatory for pt in col] for col in fa.pk.points])      # (n_root, n_V)
    V = np.asarray(fa.pk.V)
    assert not osc[0, V > V_div * 1.01].any() and osc[0, V < V_div * 0.99].all()
    arrays, _ = px.export_sweep(s, fa.pk, fa.pk_points)
    assert np.all(arrays["status"][0, V > V_div * 1.01] == 2)          # never an eigenvector for a real root
    assert fa.critical is None or fa.critical["branch"] != 0


def test_divergence_speed_on_a_scan_grid_node_is_found():
    """OI-57 (corrected by SR-002; was a strict xfail): a divergence speed exactly on a scan-grid node is found."""
    from agard_flutter.stability import divergence_speeds
    f = np.array([2.0, 5.0])
    c1, rho = 2.0, 1.0
    V_div = np.sqrt(2 * (2 * np.pi * f[0]) ** 2 / (rho * c1))
    from agard_flutter.coupling.gaf_interp import GAFInterpolator as GI
    tab = _const_table([[c1, 0], [0, 0]])
    s = modal_system(f, GI(tab, "cubic", "none", tab.mode_ids), rho, 0.0, None, tab.mode_ids)
    assert any(abs(v / V_div - 1) <= 1e-6 for v in divergence_speeds(s, 2.0 * V_div))


def _oi58():
    import oi58_repro as rp
    rec = json.loads(rp.OUT.read_text(encoding="utf-8"))
    c, tab, f, sw, s, Qk = rp.system()
    m = rec["minimal_reproduction"]
    x = np.array([complex(*z) for z in m["x_prev"]])
    q = pk_solve(s, m["V"], m["k_start"], x, complex(*m["p_prev"]), tol_abs=rp.hs.SETTINGS["tol_abs"],
                 tol_rel=rp.hs.SETTINGS["tol_rel"])
    return rec, q, (c, tab, f, sw, s)


def test_OI58_minimal_reproduction_single_pk_solve_call():
    """OI-58 (corrected by SR-002): the pk_solve call that the frozen M9.5 solver returned as a converged oscillatory
    point on a real root (recorded in results/m9_5/regression/m9_5_oi58_repro.json, tools/m9_5/oi58_repro.py; the
    record is unchanged evidence of the frozen defect) now returns the SAME real eigenvalue, rejected: not converged,
    not oscillatory, no damping value (g is NaN, never a division by Im p = 0)."""
    rec, q, _ = _oi58()
    assert q.method == "brent-scan: real root (rejected)" and not q.converged and not q.oscillatory
    assert q.p.imag == 0.0 and q.p.real < 0 and complex(*rec["sweep_point"]["p"]) == q.p    # the recorded root itself
    assert np.isnan(q.g)
    # real-root classes (frozen stability.py): the misflagged root is a STABLE aperiodic root, not flutter, not divergence
    cl = rec["classification"]
    assert cl["returned_root_class"] == "stable non-oscillatory" and cl["static_unstable_count_at_V"] == 0
    # ... but the same system HAS a real-root instability (static divergence) later in the requested sweep
    assert cl["divergence_speeds_below_V_end"] and cl["divergence_speeds_below_V_end"][0] > rec["sweep_point"]["V"]


def test_OI58_real_root_is_classified_non_oscillatory():
    """OI-58 (corrected by SR-002; was a strict xfail)."""
    _, q, _ = _oi58()
    assert not q.oscillatory


def test_OI58_driver_never_reports_stable_and_divergence_comes_first():
    """OI-58 (corrected by SR-002): the frozen driver aborted this sweep with ZeroDivisionError (the record keeps that
    evidence). With the correction it completes; it must never read as stable: the static divergence at 34.078 m/s
    (closed scan, independent census M11.1) precedes the p-k onset at 37.36 m/s (census: Re p crosses zero between
    37.30 and 37.42 m/s), so the FIRST instability is divergence. The driver status string alone does not say so
    (review r22 F2): the M11.2 companion driver change (flutterrun.assess_instability) states it."""
    rec, _, (c, tab, f, sw, s) = _oi58()
    import oi58_repro as rp
    _, fa, st, err = analyse_modal(tab, f, c.rho, 0.0, rp.hs.SETTINGS, sw)
    assert rec["driver"]["status"] == "aborted_error"                       # frozen evidence, unchanged
    assert fa is not None and err is None and st != "no_onset_in_sweep"
    assert len(fa.divergence) >= 1 and abs(fa.divergence[0] - 34.078) < 0.01
    assert fa.critical is not None and abs(fa.critical["V"] - 37.36) < 0.05
    assert fa.divergence[0] < fa.critical["V"]                               # divergence is the first instability
    # M11.2 companion driver change (CP-008 section 5): the assessment block names it
    from aerocase.flutterrun import assess_instability
    a = assess_instability(fa, st, (float(fa.pk.V[0]), float(fa.pk.V[-1])))
    assert a["first_instability"]["kind"] == "divergence" and abs(a["first_instability"]["V_m_s"] - 34.078) < 0.01
    assert a["classification"] in ("divergence", "inconclusive") and a["classification"] != "no_instability_in_sweep"
    if a["classification"] == "divergence":
        assert a["unresolved_before_first_instability"] == 0
    assert any(c["kind"] == "flutter" and abs(c["V_m_s"] - 37.36) < 0.05 for c in a["instability_candidates"])


def test_T9_k_range_exits_are_errors_never_stable(tp):
    c, tab, f = tp
    s, fa, st, err = analyse_modal(tab, f, c.rho, 0.0, S, (1.0, 60.0, 1.0))         # start far below the k range
    assert st == "rejected_k_range" and fa is None and "k_max" in err
    stiff = _const_table([[-4.0e3, 0], [0, -4.0e3]], b=c.section.b)                  # strong aerodynamic stiffening
    s, fa, st, err = analyse_modal(stiff, f, c.rho, 0.0, dict(S, v_start_margin=1.0001), (None, 60.0, 1.0))
    assert st in ("aborted_k_range", "aborted_error") and fa is None and err


# ------------------------------------------------------------------------------------------------ G2 / gates
def _case(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def test_G2_fixed_mach_sweep_is_labelled_and_dynamic_pressure_is_the_system_one(tp):
    case = _case("cases/agard445_6_generic/agard445_6_R_generic_import.case.json")
    sw = flightstate.resolve_sweeps(case, ["sweep_tp3_M0p499"])[0]
    assert sw.convention == "fixed_mach_density_velocity_sweep" and "NOT an atmospheric trajectory" in sw.record["label"]
    assert sw.mach == 0.499 and sw.rho == 0.427764 and sw.V_start is None
    c, tab, f = tp
    s = modal_system(f, GAFInterpolator(tab, "cubic", "none", tab.mode_ids), sw.rho, 0.0, None, tab.mode_ids)
    assert s.q_inf(200.0) == 0.5 * sw.rho * 200.0**2
    w = 2 * np.pi * f[0]
    D = s.flutter_matrix(w, 200.0)
    assert np.allclose(D, -w**2 * np.eye(2) + s.K_hyst - s.q_inf(200.0) * s.Q(w * s.b_ref / 200.0), rtol=0, atol=0)


def test_G2_matched_point_reported_and_matched_sweep_rejected():
    plate = _case("cases/synthetic_plate/synthetic_plate_segmented_m9_5.case.json")
    sw = flightstate.resolve_sweeps(plate, ["vg_M0p5"])[0]
    assert sw.matched_V == pytest.approx(0.5 * 320.5, rel=1e-12)
    with pytest.raises(flightstate.FlightStateError) as e:
        flightstate.resolve_sweeps(plate, ["matched_M0p3"])
    assert {p["code"] for p in e.value.problems} == {"UNSUPPORTED_SOLVER_OPTION"}


def test_G2_driver_rechecks_flight_states_without_the_validator():
    """Defence in depth: the driver's own checks (the M9.1 validator rejects these first in a real run)."""
    case = _case("cases/agard445_6_generic/agard445_6_R_generic_import.case.json")
    st = next(s for s in case["flight_conditions"]["states"] if s["id"] == "tp3_M0p499")
    for mut, code in ((lambda: st.update(mach=0.55), "FLIGHT_STATE_INCONSISTENT"),
                      (lambda: st.update(mach=0.97), "MACH_LIMITATION"),
                      (lambda: st.update(density={"value": -1.0, "unit": "kg/m^3"}), "FLIGHT_STATE_INCONSISTENT"),
                      (lambda: st.update(speed_of_sound={"value": 340.0, "unit": "m/s"},
                                         velocity={"value": 180.0, "unit": "m/s"}), "FLIGHT_STATE_INCONSISTENT")):
        c2 = json.loads(json.dumps(case))
        st = next(s for s in c2["flight_conditions"]["states"] if s["id"] == "tp3_M0p499")
        mut()
        if code == "MACH_LIMITATION":
            c2["aerodynamics"]["mach_numbers"] = [0.678, 0.901, 0.97]
        with pytest.raises(flightstate.FlightStateError) as e:
            flightstate.resolve_sweeps(c2, ["sweep_tp3_M0p499"])
        assert code in {p["code"] for p in e.value.problems}


def test_solver_settings_gate_has_no_defaults():
    case = _case("cases/agard445_6_generic/agard445_6_R_generic_import.case.json")
    st, P = solver_settings(case)
    assert P == [] and st["fixed"] == FIXED_SOLVER and st["k_nodes"][0] == 0.0
    c2 = json.loads(json.dumps(case))
    c2["aerodynamics"]["reduced_frequencies"]["interpolation"]["extrapolation"] = "linear"
    c2["flutter"].pop("k_method")
    c2["flutter"]["tracking"]["max_refine"] = 8
    _, P = solver_settings(c2)
    assert {p["where"] for p in P} == {"/aerodynamics/reduced_frequencies/interpolation/extrapolation", "/flutter/k_method",
                                        "/flutter/*/max_refine"}
    assert {p["code"] for p in P} == {"UNSUPPORTED_SOLVER_OPTION"}


def test_frame_consistency_gate():
    from aerocase.flutterrun import frame_consistency
    case = _case("cases/agard445_6_generic/agard445_6_R_generic_import.case.json")
    spec = _case("cases/coupling/agard445_6_R_ips_r.coupling.json")
    assert frame_consistency(case, spec) == []
    spec["transform"]["translation_m"] = [1e-9, 0.0, 0.0]
    assert [p["code"] for p in frame_consistency(case, spec)] == ["COUPLING_CASE_MISMATCH"]
    spec["transform"]["translation_m"] = [0.0, 0.0, 0.0]
    case["frames"].append({"id": "s", "parent": "wing", "origin": {"value": [0.0, 1e-9, 0.0], "unit": "m"},
                           "x_axis": [1.0, 0.0, 0.0], "y_axis": [0.0, 1.0, 0.0]})
    case["structure"]["frame"] = "s"                                    # structure declared 1 nm outboard
    assert [p["code"] for p in frame_consistency(case, spec)] == ["COUPLING_CASE_MISMATCH"]
    spec["transform"]["translation_m"] = [0.0, 1e-9, 0.0]               # ... and the coupling says the same
    assert frame_consistency(case, spec) == []


# ------------------------------------------------------------------------------------------------ G3
#: Git-excluded legacy Q_ss caches (external assets, data/external_assets/; OI-62): tests that reuse them skip without them
QSS = [ROOT / "work/m3b/qss_32x64_M0p499.npz", ROOT / "work/m3b/qss_32x64_M0p678.npz", ROOT / "work/m7/qss_32x64_M0p901.npz"]
needs_qss = pytest.mark.skipif(not all(p.exists() for p in QSS), reason="Git-excluded legacy Q_ss caches not present")


@needs_qss
def test_G3_plan_lists_reuse_without_numerical_work():
    import negatives as ng
    from aerocase.flutterrun import plan_text, prepare
    with ng.Counters() as cnt:
        prep = prepare(ROOT / "cases/flutter_runs/agard445_6_R.run.json")
        txt = plan_text(prep)
    assert all(v == 0 for v in cnt.n.values()), cnt.n
    for m, r in prep.resolutions.items():
        assert r.provider == "legacy_cache_operator_equivalent"
        eq = r.record["equivalence"]
        assert len(r.record["sha256"]) == 64 and max(eq["operator_max_rel_diff"].values()) <= eq["operator_tolerance"] == 1e-10
    assert "legacy_cache_operator_equivalent" in txt


def test_G3_plan_lists_missing_matrices_without_numerical_work(tmp_path):
    """Needs no excluded asset: the matrices come from an empty store, so all three are missing and estimated."""
    import negatives as ng
    from aerocase.flutterrun import prepare
    with ng.Counters() as cnt:
        cl = ng.Clone("agard445_6_R.run.json", tmp_path)
        ng.m_missing_over_budget(cl)
        (tmp_path / "empty_store").mkdir()
        prep2 = prepare(cl.write())
    assert all(v == 0 for v in cnt.n.values()), cnt.n
    miss = [r for r in prep2.resolutions.values() if r.provider == "missing"]
    assert len(miss) == 3 and all(r.record["estimate"]["wall_s"] > 600 for r in miss)
    assert prep2.plan["compute"]["within_budget"] is False and prep2.plan["compute"]["allowed"] is True


# ------------------------------------------------------------------------------------------------ review findings (M9.5 r3)
def test_T7_lower_critical_on_the_second_block_is_selected(tp, t2):
    """Review F4: the critical point must be the lowest-V onset whatever the branch order (here the second block)."""
    c, tab, f = tp
    lam = 0.85
    sec2 = an.ts.TypicalSection(b=c.section.b, a=c.section.a, x_alpha=c.section.x_alpha, r_alpha_sq=c.section.r_alpha_sq,
                                omega_h=lam * c.section.omega_h, omega_alpha=lam * c.section.omega_alpha, m=c.section.m)
    tab2, f2, _ = an.section_modal(sec2, mode_ids=(3, 4))
    _, fa, st, _ = _run(an.block_diag_tables(tab, tab2), np.concatenate([f, f2]), c.rho, sweep=(None, 120.0, 0.5))
    assert _rel(fa.critical["V"], lam * t2["V"]) <= 1e-9
    on = sorted(d["V"] for d in fa.pk_points if d["direction"] == "onset")
    assert _rel(on[1], t2["V"]) <= 1e-9


def test_fixed_solver_values_are_the_frozen_defaults():
    """Review F6: the gate's FIXED_SOLVER must equal what the frozen modules actually apply."""
    import inspect
    from agard_flutter import flutter3d, pk_solver
    d = lambda fn, k: inspect.signature(fn).parameters[k].default    # noqa: E731
    assert FIXED_SOLVER["max_iter"] == d(pk_solver.pk_solve, "max_iter")
    assert FIXED_SOLVER["oscillatory_tol"] == d(pk_solver.pk_solve, "osc_tol")
    assert FIXED_SOLVER["mac_min"] == d(pk_solver.pk_sweep, "mac_min") == d(flutter3d.density_continuation, "mac_min")
    assert FIXED_SOLVER["max_refine"] == d(pk_solver.pk_sweep, "max_refine")
    assert FIXED_SOLVER["continuation_steps"] == d(flutter3d.density_continuation, "n_steps")
    src = inspect.getsource(flutter3d.analyse)
    # M17 (SR-010): analyse passes the progress callback to pk_sweep. It is a reporting hook, not a solver value;
    # no solver argument beyond the frozen defaults is passed.
    assert FIXED_SOLVER["inert_g_noise"] == 1e-9 and "G_NOISE = 1e-9" in src
    assert "pk_sweep(system, Vs, initial=init, progress=progress, **pk_kw)" in src


def test_any_solver_exception_is_an_error_status(tp, monkeypatch):
    """Review F7: a non-ValueError from the frozen solver is 'aborted_error', never raised past the driver or 'stable'."""
    import agard_flutter.flutter3d as f3
    c, tab, f = tp

    def boom(*a, **k):
        raise np.linalg.LinAlgError("forced")
    monkeypatch.setattr(f3, "analyse", boom)
    s, fa, st, err = _run(tab, f, c.rho)
    assert st == "aborted_error" and fa is None and "LinAlgError" in err


def test_aborted_auto_start_sweep_is_written(tmp_path, monkeypatch):
    """Review F2: an aborted sweep with an automatic start is written as a results file with its error status."""
    from aerocase import flutterio, flutterrun
    if not all(p.exists() for p in QSS):                 # prepare() refuses a run whose legacy caches are absent (OI-62)
        pytest.skip("legacy Q_ss caches not present")
    prep = flutterrun.prepare(ROOT / "cases/flutter_runs/agard445_6_R.run.json")
    prep.sweeps = prep.sweeps[:1]
    assert prep.sweeps[0].V_start is None
    monkeypatch.setattr(flutterrun, "analyse_modal", lambda tab, *a, **k: (None, None, "aborted_error", "forced failure"))
    rec = flutterrun.execute(prep, out_dir=tmp_path, write=True)[0]
    arrays, meta = flutterio.read(rec["files"]["results"])
    assert meta["flutter"]["status"] == "aborted_error" and meta["flutter"]["critical"] is None
    assert meta["flight_condition"]["V_grid_m_s"][0] is None
    md = Path(rec["files"]["summary"]).read_text(encoding="utf-8")          # review r4 F10: no verdict for an error
    assert "NO RESULT" in md and "not a stability verdict" in md and "No converged oscillatory" not in md


def test_store_identifier_covers_everything_the_aic_reads_from_the_mesh():
    """Review r4 F5 (refuted): area and normal are AeroMesh properties computed from the corners in the frozen aero3d
    package (hashed in the software revision); a normal flip (reversed winding) changes the corners, hence the id."""
    from aerocase import aeromatrix as am
    from agard_flutter.aero3d.mesh import AeroMesh
    assert isinstance(AeroMesh.area, property) and isinstance(AeroMesh.normal, property)
    c = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
    m1 = AeroMesh(corners=c, strip=np.array([0]), row=np.array([0]), n_chord=1, n_span=1)
    m2 = AeroMesh(corners=c[:, ::-1].copy(), strip=np.array([0]), row=np.array([0]), n_chord=1, n_span=1)
    assert m1.normal[0, 2] == -m2.normal[0, 2]
    H = np.eye(1)
    ids = [am.identifier(am.identity_record(m.corners, H, H, H, 0.5, [0.0, 1.0], 0.3, "quartic", "symmetric"))
           for m in (m1, m2)]
    assert ids[0] != ids[1]
    assert "aero3d_tree_sha256" in am.software_revision()
