"""Eigenvalue classification and stability assessment (M2b Task 3, OI-24)."""
import numpy as np
import pytest

from agard_flutter import aero_2d
from agard_flutter.k_method import k_flutter_points, k_pole_crossings, k_sweep
from agard_flutter.pk_solver import pk_sweep
from agard_flutter.reference_cases import load_tp2015_3dof_case
from agard_flutter.stability import (RootClass, assess_pk_sweep, classify, damping_and_frequency,
                                     divergence_speeds, pk_real_roots, static_unstable_count)
from agard_flutter.time_domain import load_rational_approximation, state_space
from agard_flutter.typical_section_3dof import system_3dof


def test_four_classes():
    assert classify(-1 + 10j) is RootClass.STABLE_OSCILLATORY
    assert classify(+1 - 10j) is RootClass.UNSTABLE_OSCILLATORY
    assert classify(-3 + 0j) is RootClass.STABLE_NONOSCILLATORY
    assert classify(+3 + 1e-14j) is RootClass.UNSTABLE_NONOSCILLATORY
    assert RootClass.UNSTABLE_NONOSCILLATORY.unstable and not RootClass.STABLE_OSCILLATORY.unstable
    g, f = damping_and_frequency(-1 + 10j)
    assert g == pytest.approx(-0.2) and f == pytest.approx(10 / (2 * np.pi))
    assert all(np.isnan(v) for v in damping_and_frequency(-3.0 + 0j))


@pytest.fixture(scope="module")
def long_sweep(system):
    """Standard 2-DOF case swept beyond the divergence speed (V_D = 107.76 m/s)."""
    sw = pk_sweep(system, np.linspace(1.0, 115.0, 115))
    return sw, assess_pk_sweep(system, sw)


def test_divergence_speed_exact(case, system):
    qD = aero_2d.divergence_dynamic_pressure(case.section.K_alpha, case.section.b, case.section.a)
    VD = np.sqrt(2 * qD / case.rho)
    vd = divergence_speeds(system, 150.0)
    assert len(vd) == 1 and vd[0] == pytest.approx(VD, rel=1e-10)
    assert static_unstable_count(system, 0.99 * VD) == 0 and static_unstable_count(system, 1.01 * VD) == 1


def test_assessment_keeps_and_classifies_all_roots(long_sweep, system):
    sw, recs = long_sweep
    VD = divergence_speeds(system, 150.0)[0]
    assert all(r.consistent for r in recs)                     # real-root sign == static criterion
    for r in recs:
        has_div = any(c is RootClass.UNSTABLE_NONOSCILLATORY for c in r.real_classes)
        assert has_div == (r.V > VD)
        assert ("divergence (unstable non-oscillatory)" in r.mechanisms) == (r.V > VD)
        flutter = "flutter (unstable oscillatory)" in r.mechanisms
        assert flutter == (r.V > 52.8104)
    # tracked root that became non-oscillatory keeps a (non-oscillatory) class, never dropped
    assert any(c in (RootClass.STABLE_NONOSCILLATORY, RootClass.UNSTABLE_NONOSCILLATORY)
               for r in recs for c in r.tracked)


def test_pk_real_root_crossing_is_exact_at_divergence(system):
    VD = divergence_speeds(system, 150.0)[0]
    f = lambda V: max(pk_real_roots(system, V))  # noqa: E731
    from scipy.optimize import brentq
    assert brentq(f, 100.0, 112.0, xtol=1e-12) == pytest.approx(VD, rel=1e-7)


def test_time_domain_confirms_divergence_and_oscillatory_artefact(case):
    """Independent finite-state model: (i) a real root crosses zero at the same V_D;
    (ii) where p-k reports the plunge-type root as non-oscillatory (V >= 60 m/s), the finite-state
    model has a heavily damped OSCILLATORY root -> p-k artefact; stability class (stable) agrees."""
    s, _, _, rho = load_tp2015_3dof_case("standard_3dof")
    from scipy.optimize import brentq
    VD = divergence_speeds(system_3dof(s, rho, dofs=("h", "alpha")), 150.0)[0]
    for ident in ("RA1", "RA2"):
        ap = load_rational_approximation(ident)
        f = lambda V: max(e.real for e in state_space(s, rho, V, ap, dofs=("h", "alpha")).eigenvalues()  # noqa: E731
                          if abs(e.imag) < 1e-9)
        VD_td = brentq(f, 100.0, 112.0, xtol=1e-12)
        # steady lift is scaled by C_hat(0) (RA1: exactly 1; RA2: 0.99971) -> V_D / sqrt(C_hat(0))
        assert VD_td == pytest.approx(VD / np.sqrt(ap(0.0).real), rel=1e-9)
    ap = load_rational_approximation("RA2")
    ev = state_space(s, rho, 70.0, ap, dofs=("h", "alpha")).eigenvalues()
    osc = ev[ev.imag > 1e-6]
    assert len(osc) == 2 and all(classify(e) in (RootClass.STABLE_OSCILLATORY, RootClass.UNSTABLE_OSCILLATORY)
                                 for e in osc)
    damped = min(osc, key=lambda e: e.real)
    assert damping_and_frequency(damped)[0] < -1.0          # g < -1: strongly damped, but oscillatory


def test_vg_vf_never_contain_undefined_values(long_sweep):
    sw, _ = long_sweep
    g, f, osc = sw.array("g"), sw.array("freq_hz"), sw.array("oscillatory")
    assert np.all(np.isfinite(g[osc])) and np.all(np.isfinite(f[osc]))
    assert np.all(np.isnan(g[~osc])) and np.all(np.isnan(f[~osc]))
    assert np.any(~osc)


def test_k_method_rejects_pole_crossing_3dof():
    """3-DOF standard case: Re(lambda) of the aileron branch passes through 0 near k = 0.43; this
    is not a flutter point and must not be reported as one."""
    s, dofs, _, rho = load_tp2015_3dof_case("standard_3dof")
    sy = system_3dof(s, rho, dofs=dofs)
    sw = k_sweep(sy, np.geomspace(0.02, 20, 800))
    fl = k_flutter_points(sy, sw)
    assert len(k_pole_crossings(sw)) >= 1
    assert all(abs(f.info["g_at_root"]) < 1e-8 and f.V < 1e3 for f in fl)
    assert sw.unresolved == []


def test_pk_fold_is_reported_not_iterated():
    """3-DOF standard case: the strongly damped root loses its consistent p-k solution (fold of
    f(k) = Im p(k) b/V - k near V = 59.1 m/s). The solver must report it as non-oscillatory
    ('no consistent k (fold)'), the sweep must not bisect endlessly, and the finite-state
    time-domain model must show the root as stable."""
    s, dofs, _, rho = load_tp2015_3dof_case("standard_3dof")
    sy = system_3dof(s, rho, dofs=dofs)
    sw = pk_sweep(sy, np.linspace(0.5, 80.0, 180))
    assert sw.warnings == [] and sw.refinements == 0 and sw.all_converged()
    folds = [(r, pt.V) for r, col in enumerate(sw.points) for pt in col if pt.method == "no consistent k (fold)"]
    assert len(folds) == 1 and 58.0 < folds[0][1] < 60.0
    r = folds[0][0]
    assert all(not pt.oscillatory for pt in sw.points[r] if pt.V >= folds[0][1])
    ev = state_space(s, rho, folds[0][1], load_rational_approximation("RA2")).eigenvalues()
    assert sum(e.real > 0 for e in ev if e.imag >= 0) == 1      # only the flutter root unstable
