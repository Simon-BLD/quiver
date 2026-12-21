"""p-k method (formulation Eq. 4.1, §4.2-4.5): convergence, safeguards, tracking, consistency."""
import dataclasses

import numpy as np
import pytest

from agard_flutter import typical_section as ts
from agard_flutter.aeroelastic_system import typical_section_system
from agard_flutter.mode_tracking import mac
from agard_flutter.pk_solver import pk_flutter_points, pk_solve, pk_sweep
from agard_flutter.reference_cases import load_tp2015_standard_case


def _onset(fl):
    on = [f for f in fl if f["direction"] == "onset"]
    assert len(on) == 1
    return on[0]


def test_zero_aerodynamics_recovers_structural_frequencies(case):
    """rho = 0: p-k roots are +- i omega of the coupled in-vacuo problem, undamped."""
    s0 = typical_section_system(case.section, 0.0)
    sw = pk_sweep(s0, np.linspace(5.0, 60.0, 12))
    w_ref = ts.in_vacuo_frequencies(case.section)
    for r in range(2):
        p = np.array([pt.p for pt in sw.points[r]])
        assert np.allclose(p.imag, w_ref[r], rtol=1e-12) and np.allclose(p.real, 0.0, atol=1e-10)


def test_structural_damping_only(case):
    """rho = 0, x_alpha = 0, g = 0.04: p = omega(-zeta +- i sqrt(1-zeta^2)), zeta = g/2 (Eq. 1.4)."""
    sec = dataclasses.replace(case.section, x_alpha=0.0, g_h=0.04, g_alpha=0.04)
    s0 = typical_section_system(sec, 0.0)
    pt = pk_sweep(s0, np.array([10.0, 20.0])).points
    zeta = 0.02
    for r, w in enumerate((sec.omega_h, sec.omega_alpha)):
        p = pt[r][-1].p
        assert p.real == pytest.approx(-zeta * w, rel=1e-12)
        assert p.imag == pytest.approx(w * np.sqrt(1 - zeta**2), rel=1e-12)
        assert pt[r][-1].g == pytest.approx(-2 * zeta / np.sqrt(1 - zeta**2), rel=1e-12)


def test_converged_points_are_self_consistent(system, pk_result):
    sw, _ = pk_result
    assert sw.all_converged() and sw.warnings == []
    for col in sw.points:
        for pt in col:
            if pt.oscillatory:
                assert pt.converged and pt.residual < 1e-12
                assert abs(pt.k - pt.p.imag * system.b_ref / pt.V) <= 1e-10 * pt.k
                assert pt.method in ("fixed-point", "relaxed", "brent")


def test_tracking_is_continuous_and_never_frequency_sorted(system, pk_result):
    """Midpoint test: re-solve both roots at every step midpoint from the left references. Each
    midpoint root must lie much closer to the chord midpoint of its own branch than to the other
    root, and correlate with both step ends. A branch jump would violate this."""
    sw, _ = pk_result
    for col in sw.points:
        osc = [pt for pt in col if pt.oscillatory]
        assert min(pt.selection_mac for pt in osc) > 0.9
    for i in range(len(sw.V) - 1):
        pairs = [(sw.points[r][i], sw.points[r][i + 1]) for r in range(2)]
        if not all(a.oscillatory and b.oscillatory for a, b in pairs):
            continue
        Vm = 0.5 * (sw.V[i] + sw.V[i + 1])
        mids = [pk_solve(system, Vm, a.k, a.x, a.p) for a, _ in pairs]
        for r, ((a, b), mid) in enumerate(zip(pairs, mids)):
            other = mids[1 - r]
            assert mid.converged and mid.selection_mac > 0.9
            assert abs(mid.p - 0.5 * (a.p + b.p)) < 0.25 * abs(mid.p - other.p)
            assert mac(mid.x, a.x, system.weight) > 0.9 and mac(mid.x, b.x, system.weight) > 0.9
    # the two roots never select the same eigenvalue
    for i in range(len(sw.V)):
        a, b = sw.points[0][i], sw.points[1][i]
        if a.oscillatory and b.oscillatory:
            assert abs(a.p - b.p) > 1e-6 * abs(a.p)


def test_non_oscillatory_roots_are_flagged_not_hidden(pk_result):
    """Above flutter the plunge-type root becomes overdamped (real); it must be reported."""
    sw, fl = pk_result
    no = sw.non_oscillatory()
    assert len(no) > 0
    Vf = _onset(fl)["V"]
    assert all(r == 0 and V > Vf for r, V in no)
    for r, V in no:
        pt = next(p for p in sw.points[r] if p.V == V)
        assert np.isnan(pt.g) and not pt.converged


def test_pk_equals_k_method_at_neutral_stability(pk_result, k_result):
    fp = _onset(pk_result[1])
    fk = [f for f in k_result[1] if f.direction == "onset"][0]
    assert fp["V"] == pytest.approx(fk.V, rel=1e-10)
    assert fp["k"] == pytest.approx(fk.k, rel=1e-10)
    assert fp["omega"] == pytest.approx(fk.omega, rel=1e-10)
    assert mac(fp["x"], fk.x) == pytest.approx(1.0, abs=1e-10)     # same flutter mode
    assert abs(fp["point"].g) < 1e-9


@pytest.mark.parametrize("tol", [1e-3, 1e-5, 1e-7, 1e-9])
def test_convergence_with_iteration_tolerance(system, pk_result, tol):
    """Error of V_f decreases with the k-iteration tolerance and stays below ~ tol relative."""
    ref = _onset(pk_result[1])["V"]
    sw = pk_sweep(system, np.linspace(40.0, 60.0, 5), tol_abs=tol, tol_rel=tol)
    f = _onset(pk_flutter_points(system, sw, tol_abs=tol, tol_rel=tol))
    assert abs(f["V"] - ref) / ref < 10 * tol


def test_velocity_grid_refinement(system, pk_result):
    """Refined V_f is independent of the velocity grid (1e-10); the un-refined, linearly
    interpolated crossing converges with observed order ~2 in the bracket width."""
    ref = _onset(pk_result[1])["V"]
    widths, errs = [], []
    for dV in (2.0, 1.0, 0.5, 0.25):
        V = np.arange(dV, 80.0 + dV / 2, dV)
        sw = pk_sweep(system, V)
        f = _onset(pk_flutter_points(system, sw))
        assert f["V"] == pytest.approx(ref, rel=1e-10)
        a, b = f["bracket_V"]
        i = list(sw.V).index(a)
        g0, g1 = sw.points[f["branch"]][i].g, sw.points[f["branch"]][i + 1].g
        widths.append(b - a)
        errs.append(abs(a - g0 * (b - a) / (g1 - g0) - ref) / ref)
    # per-step orders scatter because the error also depends on where V_f lies inside the
    # bracket; the overall order over the 8x refinement is the meaningful measure
    order = np.log(errs[0] / errs[-1]) / np.log(widths[0] / widths[-1])
    assert np.all(np.diff(errs) < 0)
    assert 1.7 < order < 2.5, (order, errs)


def test_density_invariance_at_fixed_kappa():
    """At fixed kappa the problem is nondimensional: V_f must not depend on the ASM density."""
    out = []
    for rho in (0.4, 1.225, 3.0):
        c = load_tp2015_standard_case(rho=rho)
        s = typical_section_system(c.section, c.rho)
        out.append(_onset(pk_flutter_points(s, pk_sweep(s, np.linspace(40, 60, 5))))["V"])
    assert np.allclose(out, out[0], rtol=1e-10)


def test_convention_invariance(case):
    res = {}
    for conv in ("project", "theodorsen"):
        s = typical_section_system(case.section, case.rho, conv)
        res[conv] = _onset(pk_flutter_points(s, pk_sweep(s, np.linspace(40, 60, 5))))
    assert res["project"]["V"] == pytest.approx(res["theodorsen"]["V"], rel=1e-11)
    xp, xt = res["project"]["x"], res["theodorsen"]["x"]
    # h component flips sign, alpha does not: (h/alpha)_project = -(h/alpha)_theodorsen
    assert xp[0] / xp[1] == pytest.approx(-xt[0] / xt[1], rel=1e-9)


def test_fallback_and_reporting(system):
    """With one fixed-point iteration allowed, the solver must not accept the iterate: it reports
    and uses the bracketing fallback."""
    x_ref = np.array([0.0, 1.0], dtype=complex)
    pt = pk_solve(system, 50.0, 0.5, x_ref, 1j * 100.0, max_iter=1)
    assert pt.method == "brent" and pt.converged and pt.iterations == 1
    assert abs(pt.k - pt.p.imag * system.b_ref / 50.0) < 1e-10


def test_invalid_inputs_raise(system):
    with pytest.raises(ValueError):
        pk_solve(system, 0.0, 0.5, np.array([0, 1.0]), 100j)
    bad = dataclasses.replace(system, Q=lambda k: np.full((2, 2), np.nan, dtype=complex))
    with pytest.raises(FloatingPointError):
        pk_solve(bad, 50.0, 0.5, np.array([0, 1.0]), 100j)
