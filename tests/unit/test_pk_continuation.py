"""SR-003 (M11.3, OI-59 / OI-66): synthetic tests of the certified, weight-free p-k continuation
(src/agard_flutter/pk_continuation.py). Brief section 9: small analytic (non-Hermitian) eigenproblems only.

Cases: well-separated roots; equal frequency / different damping and vice versa; repeated and near-defective
eigenvalues (numerically indistinguishable -> never certified); crossings (displacement beyond the disjoint-disc bound)
and predictor disagreement; scaling / phase / permutation invariance; real <-> complex transitions; conjugate structure
and incomplete QZ; missing / duplicate candidates (count changes without a unique structural explanation, duplicate
attachment); a p-k fold birth and the OI-59 S-curve (birth + death of the tracked root) on an analytic 1-DOF system;
a column without a successor (FOLD_TERMINATED, never re-attached); bounded work (budget exhaustion is unresolved).
"""
from __future__ import annotations

import numpy as np
import pytest

from agard_flutter import pk_continuation as pc
from agard_flutter import pk_solver
from agard_flutter.aeroelastic_system import AeroelasticSystem

RNG = np.random.default_rng(20261218)


def _system(c=0.0, k0=1.0, w=0.1, M=None, B=None, K=None):
    """1-DOF (or given M, B, K) system with a real Gaussian aerodynamic stiffness term Q(k) = -c exp(-((k-k0)/w)^2).
    b_ref = 1 m, rho = 1 kg/m^3 (q = V^2/2). Q_I = 0, so Re p = -B/2M exactly for the 1-DOF case."""
    M = np.eye(1) if M is None else M
    B = np.array([[0.2]]) if B is None else B
    K = np.array([[100.0]]) if K is None else K
    n = M.shape[0]
    Q = lambda k: (-c * np.exp(-((k - k0) / w) ** 2) * np.ones((n, n)) * (np.eye(n) if n > 1 else 1)).astype(complex)
    return AeroelasticSystem(M=M, B=B, K=K, K_hyst=K.astype(complex), Q=Q, b_ref=1.0, rho=1.0)


# ------------------------------------------------------------------------------------------------ constants
def test_constants_equal_the_frozen_solver():
    assert pc.K_FLOOR == pk_solver.K_FLOOR
    assert pc.DEFAULTS["max_depth"] == 10 and pc.DEFAULTS["osc_tol"] == 1e-9


# ------------------------------------------------------------------------------------------------ matching
def test_well_separated_roots_are_certified_under_any_permutation():
    pa = np.array([-1 + 10j, -2 + 25j, -0.5 + 40j, -3 + 60j])
    pb_true = pa + (0.3 - 0.2j)
    for _ in range(5):
        perm = RNG.permutation(4)
        pb = pb_true[perm]
        m = pc.match(pa, pb)
        assert m.ok and np.array_equal(pb[m.perm], pb_true)


def test_equal_frequency_different_damping_and_vice_versa():
    """Re p and Im p carry the same unit [1/s]: one metric |dp|, no relative weight. Two roots at the same frequency
    with different damping (and the converse) are matched by their complex distance."""
    for pa in (np.array([-1 + 10j, -5 + 10j]), np.array([-1 + 10j, -1 + 14j])):
        pb = pa + 0.4 * np.exp(1j * 0.7)
        m = pc.match(pa, pb[::-1])
        assert m.ok and np.array_equal(m.perm, [1, 0])


def test_scaling_and_rotation_invariance():
    pa = np.array([-1 + 10j, -1.5 + 11j, -0.2 + 30j])
    pb = pa + np.array([0.1 + 0.05j, -0.08 + 0.1j, 0.3j])
    m0 = pc.match(pa, pb)
    for c in (1e-6, 3.0, 1e8):
        for th in (0.0, 1.0, np.pi):
            f = c * np.exp(1j * th)
            m = pc.match(f * pa, f * pb)
            assert np.array_equal(m.perm, m0.perm) and np.allclose(m.rho, m0.rho, rtol=1e-12)


def test_displacement_beyond_half_the_separation_is_not_certified():
    """A crossing within one step: each value moved further than half the separation -> no identity is decided."""
    pa = np.array([-1 + 10j, -1 + 11j])
    pb = np.array([-1 + 10.6j, -1 + 10.4j])
    m = pc.match(pa, pb)
    assert not m.ok and not m.certified.any()


def test_predictor_must_agree_with_the_zero_order_assignment():
    pa = np.array([-1 + 10j, -1 + 12j])
    pb = np.array([-1 + 10.9j, -1 + 11.2j])
    pred = np.array([-1 + 11.25j, -1 + 10.85j])           # secant predicts a crossing; zero order does not
    m = pc.match(pa, pb, pred=pred)
    assert not m.ok and np.all(np.isinf(m.rho))


def test_repeated_eigenvalue_has_no_identity():
    z = -1 + 10j
    m = pc.match(np.array([z, z]), np.array([z, z]), np.full(2, 1e-14), np.full(2, 1e-14))
    assert not m.certified.any() and m.indistinct.all()


def test_near_defective_pair_inside_the_uncertainty_is_never_certified():
    """Two eigenvalues closer than delta_a + delta_b are numerically indistinguishable: even a displacement far below
    the disc bound (rho < 1) cannot decide the identity (only the cluster is meaningful)."""
    z = -1 + 10j
    pa = np.array([z, z + 1e-10, -1 + 20j])
    pb = pa + 1e-13
    d = np.array([1e-9, 1e-9, 1e-12])
    m = pc.match(pa, pb, d, d)
    assert m.rho[0] < 1 and m.rho[1] < 1                    # geometrically "certified" ...
    assert not m.certified[0] and not m.certified[1]       # ... but indistinguishable: refused
    assert m.certified[2] and not m.ok
    m2 = pc.match(pa, pb)                                   # without uncertainty radii the pair is distinguishable
    assert m2.ok


def test_extra_values_count_for_the_separation():
    pa = np.array([-1 + 10j])
    pb = np.array([-1 + 10.2j])
    assert pc.match(pa, pb).ok
    assert not pc.match(pa, pb, extra_b=[-1 + 10.25j]).ok   # a dropped root next to the survivor


def test_unequal_lists_are_refused():
    with pytest.raises(ValueError):
        pc.match(np.array([1j]), np.array([1j, 2j]))


def test_pair_certification_of_a_conjugate_pair_at_the_real_axis():
    """A conjugate pair coalescing on the real axis (real <-> complex transition): individually indistinguishable,
    certified as a SET, upper member -> upper member."""
    x = -3.0
    pa = np.array([x + 1e-3j, x - 1e-3j, -1 + 10j, -1 - 10j])
    pb = np.array([x + 2e-4, x - 2e-4, -1 + 10.01j, -1 - 10.01j]).astype(complex)
    m = pc.match(pa, pb)
    assert not m.ok
    perm = pc._pair_certify(pa, pb, m, 1e-9)
    assert perm is not None and pb[perm[0]].real > pb[perm[1]].real
    assert perm[2] == 2 and perm[3] == 3


# ------------------------------------------------------------------------------------------------ spectrum
def test_spectrum_of_an_analytic_structural_qep():
    """Q = 0, diagonal 2-DOF: p = -zeta w +- i w sqrt(1 - zeta^2) exactly; complete, conjugate-adjacent, tiny errors."""
    w = np.array([10.0, 31.0])
    z = np.array([0.02, 0.05])
    s = _system(M=np.eye(2), B=np.diag(2 * z * w), K=np.diag(w ** 2))
    S = pc.spectrum(s, 5.0, 0.3)
    exact = np.concatenate([-z * w + 1j * w * np.sqrt(1 - z ** 2), -z * w - 1j * w * np.sqrt(1 - z ** 2)])
    assert len(S.p) == 4
    assert max(np.min(np.abs(S.p - e)) for e in exact) < 1e-12 * 31
    assert np.all(S.residual < 1e-14) and np.all(S.eta < 1e-14) and np.all(S.delta < 1e-10)
    for j in range(0, 4, 2):
        assert S.p[j].imag > 0 and abs(S.p[j + 1] - np.conj(S.p[j])) <= 1e-9 * abs(S.p[j])


def test_real_and_complex_eigenvalues_of_an_overdamped_mode():
    s = _system(M=np.eye(2), B=np.diag([2 * 1.5 * 10.0, 2 * 0.1 * 20.0]), K=np.diag([100.0, 400.0]))
    S = pc.spectrum(s, 5.0, 0.3)
    real = np.sort(S.p[S.p.imag == 0].real)
    assert np.allclose(real, sorted([-15 - 10 * np.sqrt(1.25), -15 + 10 * np.sqrt(1.25)]), rtol=1e-12)
    assert (S.p.imag != 0).sum() == 2


def test_incomplete_spectrum_is_an_error_never_a_shorter_candidate_list():
    s = _system(M=np.diag([1.0, 0.0]), B=np.diag([0.1, 0.1]), K=np.diag([100.0, 400.0]))
    with pytest.raises(pc.SpectrumError):
        pc.spectrum(s, 5.0, 0.3)


def test_budget_counts_spectra():
    b = pc.Budget(2)
    s = _system()
    pc.spectrum(s, 5.0, 0.3, b)
    pc.spectrum(s, 5.0, 0.4, b)
    with pytest.raises(pc.BudgetExceeded):
        pc.spectrum(s, 5.0, 0.5, b)


# ------------------------------------------------------------------------------------------------ consistent set
def test_consistent_set_without_aerodynamics_is_the_analytic_one():
    """Q = 0: Im p is independent of k, so G_j = Im p_j b/V - k has the single zero k* = w_d b / V per mode."""
    w, z = np.array([10.0, 31.0]), np.array([0.02, 0.05])
    s = _system(M=np.eye(2), B=np.diag(2 * z * w), K=np.diag(w ** 2))
    V = 20.0
    S = pc.consistent_set(s, V, 2.0)
    wd = w * np.sqrt(1 - z ** 2)
    assert S.complete and len(S.roots) == 2 and S.static_unstable == 0
    got = sorted(S.roots, key=lambda r: r.k)
    assert np.allclose([r.k for r in got], wd / V, rtol=1e-10)
    assert np.allclose([r.p for r in got], -z * w + 1j * wd, rtol=1e-12)
    assert S.n_flutter == 0 and S.n_neutral == 0


def test_fold_birth_is_a_structural_event():
    """Stiffness bump: between V = 7.75 and 8.0 m/s a zero pair of G is born on the same branch (adjacent, opposite
    slopes); the pre-existing root is matched certified."""
    s = _system(c=4.0, k0=1.5, w=0.1)
    Sa, Sb = pc.consistent_set(s, 7.75, 3.0), pc.consistent_set(s, 8.0, 3.0)
    assert Sa.complete and Sb.complete and len(Sa.roots) == 1 and len(Sb.roots) == 3
    tr = pc.transition(Sa, Sb)
    assert tr.kind == "FOLD_BIRTH"
    i, j = tr.fold
    assert Sb.roots[i].branch == Sb.roots[j].branch and Sb.roots[i].slope == -Sb.roots[j].slope


def test_oi59_s_curve_column_moves_to_the_newborn_root():
    """Stiffness dip (OI-59 analogue): birth of a pair below the tracked root in (8.0, 8.25), death of the tracked root
    with the middle root in (8.5, 8.75). The column follows its solution curve (S-curve) to the newborn root; every row
    is certified; nothing is invented."""
    s = _system(c=-1.0, k0=1.0, w=0.08)
    S0 = pc.consistent_set(s, 8.0, 3.0)
    r0 = S0.roots[0]
    res = pc.continue_sweep(s, np.arange(8.0, 9.01, 0.25), [(r0.k, r0.x, r0.p)], 3.0)
    kinds = [e["kind"] for e in res.events]
    assert kinds == ["FOLD_BIRTH", "FOLD_DEATH", "S_CURVE"], kinds
    assert not res.steps and not res.budget_exhausted
    last = res.rows[-1]
    root = last.S.roots[last.ids.index(last.cols[0])]
    assert abs(root.p - (-0.1 + 8.5420j)) < 1e-3 and root.k < 1.0      # the low-k (newborn) root at V = 9
    assert all(st in ("CERTIFIED", "S_CURVE") for r in res.rows for st in r.status)


def test_column_without_a_successor_is_fold_terminated_and_never_reattached():
    """Started at V = 8.25 on the top root: its fold partner was not born during the sweep, so there is no solution
    curve to follow beyond the death fold -> FOLD_TERMINATED (not stable, not unresolved), never re-attached."""
    s = _system(c=-1.0, k0=1.0, w=0.08)
    S0 = pc.consistent_set(s, 8.25, 3.0)
    top = max(S0.roots, key=lambda r: r.k)
    res = pc.continue_sweep(s, np.arange(8.25, 9.01, 0.25), [(top.k, top.x, top.p)], 3.0)
    assert [e["kind"] for e in res.events] == ["FOLD_DEATH", "FOLD_TERMINATED"]
    after = [r for r in res.rows if r.V > res.events[0]["V_interval"][0]]
    assert after and all(r.cols[0] is None and r.status[0] == "FOLD_TERMINATED" for r in after)
    assert all(len(r.S.roots) == 1 for r in after)                     # the surviving root exists in the census


# ------------------------------------------------------------------------------------------------ transitions
def _cs(ps, branches, slopes, V=1.0, complete=True):
    roots = [pc.CRoot(p=complex(p), k=float(abs(p.imag)) / 10, branch=b, slope=s_, rank=t, x=np.ones(1), residual=0.0,
                      kappa=1.0, delta=1e-12) for t, (p, b, s_) in enumerate(zip(ps, branches, slopes))]
    return pc.ConsistentSet(V=V, roots=roots, real=[], static_unstable=0, complete=complete, reasons=[], k_max=2.0,
                            k_first=1e-3)


def test_count_change_without_a_unique_structural_explanation_is_unresolved():
    a = _cs([-1 + 10j, -1 + 20j], [0, 2], [-1, -1])
    # a missing root (count -1) away from the domain edge
    assert pc.transition(a, _cs([-1 + 10j], [0], [-1])).kind == "UNRESOLVED"
    # two new roots with the SAME slope (not a fold pair)
    b = _cs([-1 + 10j, -1 + 12j, -1 + 14j, -1 + 20j], [0, 0, 0, 2], [-1, -1, -1, -1])
    assert pc.transition(a, b).kind == "UNRESOLVED"
    # incomplete set at either end
    assert pc.transition(a, _cs([-1 + 10j, -1 + 20j], [0, 2], [-1, -1], complete=False)).kind == "UNRESOLVED"


def test_duplicate_attachment_is_refused():
    S = _cs([-1 + 10j, -1 + 20j], [0, 2], [-1, -1])
    assert pc._attach(np.array([-1 + 10.1j, -1 + 9.9j]), S) == [None, None]
    assert pc._attach(np.array([-1 + 10.1j, -1 + 19.9j]), S) == [0, 1]


def test_budget_exhaustion_is_unresolved_never_a_result():
    s = _system(c=-1.0, k0=1.0, w=0.08)
    S0 = pc.consistent_set(s, 8.0, 3.0)
    r0 = S0.roots[0]
    res = pc.continue_sweep(s, np.arange(8.0, 9.01, 0.25), [(r0.k, r0.x, r0.p)], 3.0, {"max_evals": 1500})
    assert res.budget_exhausted and res.rows[-1].V < 9.0
    assert res.steps and res.steps[-1]["status"].startswith("unresolved:work limit")
