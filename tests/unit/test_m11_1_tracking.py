"""M11.1: analytic non-Hermitian tests of the CP-007 PROTOTYPE tracker (tools/m11_1/pk_tracking.py; non-frozen, not
used by any production path). Every system has a REAL, k-independent aerodynamic matrix Q0, so the p-k problem at
(V, k) is the k-independent QEP  M p^2 + B p + (K - q Q0) = 0  with exact closed-form eigenvalues; the consistent
reduced frequency is k = Im p b / V exactly. The oracles are those closed forms, never the tracker itself.

Cases (brief §11): distinct roots; identical eigenvectors with different eigenvalues (one overdamped DOF: both real
roots share x); exact crossing (identity by eigenvector, not by frequency order); avoided crossing (no duplicate, no
jump); real <-> complex transition (explicit deficit, never a forced choice); divergence (closed-interval scan finds a
root ON a grid node, OI-57 prototype) and coalescence flutter (label-free count vs the exact q_F); missing and duplicate
candidates; order (DOF permutation), phase and coordinate (non-orthogonal basis change) invariance; near-defective
eigenvalue (kappa gate -> AMBIGUOUS_IDENTITY); bounded runtime (budget). The frozen strict xfails are untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tools" / "m11_1", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pk_tracking as T  # noqa: E402
from agard_flutter.aeroelastic_system import AeroelasticSystem  # noqa: E402

B_REF, RHO = 0.5, 2.0                                    # q = V^2 exactly


def system(M, B, K, Q0, W=None):
    M, B, K, Q0 = (np.asarray(a, float) for a in (M, B, K, Q0))
    return AeroelasticSystem(M=M, B=B, K=K, K_hyst=K.astype(complex), Q=lambda k: Q0.astype(complex),
                             b_ref=B_REF, rho=RHO, W=W)


def exact(s, V):
    """Closed-form eigenvalues of the k-independent QEP (companion form, dense; independent of the tracker)."""
    n = s.M.shape[0]
    Keff = s.K - s.q_inf(V) * s.Q(0.0).real
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(s.M, Keff), -np.linalg.solve(s.M, s.B)]])
    return np.linalg.eigvals(A)


def ref_from(p, x, V):
    return T.Ref(k=p.imag * B_REF / V if p.imag > 0 else 0.0, x=np.asarray(x, complex), p=complex(p))


def test_distinct_roots_converge_to_the_exact_consistent_points():
    s = system(np.eye(2), np.diag([0.2, 0.3]), np.diag([4.0, 25.0]), np.zeros((2, 2)))
    V = 3.0
    ex = sorted((p for p in exact(s, V) if p.imag > 0), key=lambda p: p.imag)
    refs = [ref_from(ex[0] * (1 + 0.01j), [1, 0], V), ref_from(ex[1] * (1 - 0.01j), [0, 1], V)]
    st = T.track_step(s, V, refs)
    assert st.status == "OK"
    for rt, pe in zip(st.roots, ex):
        assert rt.status == "CONVERGED" and abs(rt.p - pe) <= 1e-10 * abs(pe)
        assert abs(rt.k - pe.imag * B_REF / V) <= 1e-12 and rt.consistency <= 1e-11


def test_identical_eigenvectors_different_eigenvalues_are_separated_by_the_eigenvalue():
    """One overdamped DOF: p^2 + 5 p + 4 = 0 -> p = -1, -4, both with x = e1 (MAC = 1). Second DOF oscillatory."""
    s = system(np.eye(2), np.diag([5.0, 0.0]), np.diag([4.0, 9.0]), np.zeros((2, 2)))
    V = 2.0
    refs = [T.Ref(0.0, np.array([1, 0], complex), -1.05), T.Ref(0.0, np.array([1, 0], complex), -3.9),
            ref_from(3j, [0, 1], V)]
    st = T.track_step(s, V, refs)
    assert st.status == "OK"
    assert [r.status for r in st.roots] == ["NON_OSCILLATORY", "NON_OSCILLATORY", "CONVERGED"]
    assert abs(st.roots[0].p + 1) < 1e-12 and abs(st.roots[1].p + 4) < 1e-12 and abs(st.roots[2].p - 3j) < 1e-12
    swapped = T.track_step(s, V, [refs[1], refs[0], refs[2]])            # labels follow the references
    assert abs(swapped.roots[0].p + 4) < 1e-12 and abs(swapped.roots[1].p + 1) < 1e-12


def _sweep(s, Vs, refs, prm=None):
    out = []
    for V in Vs:
        st = T.track_step(s, V, refs, prm)
        out.append(st)
        if st.status not in ("OK", "AMBIGUOUS_IDENTITY"):
            break
        refs = T.next_refs(refs, st)
    return out


def test_exact_crossing_follows_the_eigenvector_not_the_frequency_order():
    """Q0 = diag(0, 1): mode 2 softens (w2^2 = 9 - V^2) and crosses mode 1 (w1 = 2) at V = sqrt(5); no coupling."""
    s = system(np.eye(2), np.diag([0.05, 0.05]), np.diag([4.0, 9.0]), np.diag([0.0, 1.0]))
    Vs = np.linspace(1.5, 2.6, 23)
    refs = [ref_from(2j, [1, 0], Vs[0]), ref_from(np.sqrt(9 - Vs[0] ** 2) * 1j, [0, 1], Vs[0])]
    steps = _sweep(s, Vs, refs)
    assert len(steps) == len(Vs)
    for st in steps:
        assert st.status in ("OK", "AMBIGUOUS_IDENTITY")
        x0, x1 = st.roots[0].x, st.roots[1].x
        assert abs(x0[0]) > 0.999 and abs(x1[1]) > 0.999                # identity = eigenvector branch
        assert abs(st.roots[0].p.imag - np.sqrt(4 - 0.05 ** 2 / 4)) < 1e-9
    assert steps[0].roots[1].p.imag > steps[0].roots[0].p.imag > steps[-1].roots[1].p.imag   # order swapped


def test_avoided_crossing_has_no_duplicate_and_continuous_branches():
    s = system(np.eye(2), np.zeros((2, 2)), np.array([[4.0, 0.05], [0.05, 9.0]]), np.diag([0.0, 1.0]))
    Vs = np.linspace(1.5, 2.6, 45)
    e0 = sorted(exact(s, Vs[0]), key=lambda p: p.imag)
    lam, X = np.linalg.eigh(s.K - s.q_inf(Vs[0]) * np.diag([0.0, 1.0]))
    refs = [ref_from(np.sqrt(lam[0]) * 1j, X[:, 0], Vs[0]), ref_from(np.sqrt(lam[1]) * 1j, X[:, 1], Vs[0])]
    _ = e0
    steps = _sweep(s, Vs, refs)
    assert all(st.status != "DUPLICATE" for st in steps)
    done = [st for st in steps if st.status in ("OK", "AMBIGUOUS_IDENTITY")]
    assert len(done) == len(Vs)
    for a, b in zip(done, done[1:]):
        for r in range(2):                                               # no jump between the branches
            assert abs(b.roots[r].p - a.roots[r].p) < 0.2
    for st in done:                                                      # each branch on its own exact eigenvalue
        lam = np.linalg.eigvalsh(s.K - s.q_inf(st.V) * np.diag([0.0, 1.0]))
        assert abs(st.roots[0].p.imag - np.sqrt(lam[0])) < 1e-9 and abs(st.roots[1].p.imag - np.sqrt(lam[1])) < 1e-9


def test_real_pair_merging_into_a_complex_pair_is_an_explicit_deficit():
    """p^2 + 4 p + (1 + V^2) = 0 (Q0 = -1: aerodynamic stiffening): real pair for V < sqrt(3), complex beyond."""
    s = system([[1.0]], [[4.0]], [[1.0]], [[-1.0]])
    V0 = 1.0
    r = np.roots([1, 4, 1 + V0 ** 2]).real
    refs = [T.Ref(0.0, np.array([1], complex), complex(r[0])), T.Ref(0.0, np.array([1], complex), complex(r[1]))]
    st = T.track_step(s, V0, refs)
    assert st.status == "OK" and all(rt.status == "NON_OSCILLATORY" for rt in st.roots)
    st2 = T.track_step(s, 2.0, T.next_refs(refs, st))                     # merged: ONE upper candidate, TWO references
    assert st2.status == "UNRESOLVED"
    assert sorted(rt.status for rt in st2.roots).count("CANDIDATE_DEFICIT") == 1
    good = [rt for rt in st2.roots if rt.accepted]
    assert len(good) == 1 and abs(good[0].p - complex(-2, np.sqrt(1.0))) < 1e-10      # p = -2 + i sqrt(5 - 4)
    c = T.consistent_roots(s, 2.0, np.linspace(0.01, 2.0, 60))
    assert len(c.oscillatory) == 1 and abs(c.oscillatory[0] - complex(-2, 1)) < 1e-9


def test_missing_candidate_is_reported_never_duplicated():
    s = system(np.eye(2), np.diag([0.1, 0.1]), np.diag([4.0, 9.0]), np.zeros((2, 2)))
    V = 2.0
    refs = [ref_from(2j, [1, 0], V), ref_from(3j, [0, 1], V), ref_from(2.05j, [1, 0.01], V)]   # 3 refs, 2 candidates
    st = T.track_step(s, V, refs)
    assert st.status == "UNRESOLVED"
    assert [rt.status for rt in st.roots].count("CANDIDATE_DEFICIT") == 1
    acc = [rt.p for rt in st.roots if rt.accepted]
    assert len(acc) == 2 and abs(acc[0] - acc[1]) > 0.5                   # one-to-one: never the same eigenvalue twice


@pytest.mark.parametrize("pair", [(1 + 2j, 1 + 2j * (1 + 1e-9)), (-3.0 + 0j, -3.0 * (1 + 1e-9) + 0j)])
def test_duplicate_gate_rejects_coincident_accepted_roots_through_track_step(monkeypatch, pair):
    """5e through track_step (review r21 F4: the earlier test only restated the criterion). With a k-independent Q0
    the one-to-one assignment cannot produce two roots on one eigenvalue, so the corrector is replaced by a stub that
    returns two accepted roots within eps_dup (oscillatory and real cases); the step must be DUPLICATE (not accepted)
    and still return both roots for inspection. A pair just outside eps_dup is accepted."""
    s = system(np.eye(2), np.diag([0.2, 0.3]), np.diag([4.0, 25.0]), np.zeros((2, 2)))
    refs = [ref_from(2j, [1, 0], 3.0), ref_from(5j, [0, 1], 3.0)]

    def stub(p_list):
        def solve_root(system_, V, refs_, r, prm, budget):
            p = p_list[r]
            st_ = "CONVERGED" if p.imag else "NON_OSCILLATORY"
            return T.Root(st_, p, p.imag * B_REF / V, np.eye(2)[r].astype(complex), 0.0, 0.0, "stub", 1.0, 1.0)
        return solve_root
    monkeypatch.setattr(T, "solve_root", stub(list(pair)))
    st = T.track_step(s, 3.0, refs)
    assert st.status == "DUPLICATE" and len(st.roots) == 2 and "same eigenvalue" in st.notes[0]
    far = [pair[0], pair[0] * (1 + 1e-5)]
    monkeypatch.setattr(T, "solve_root", stub(far))
    assert T.track_step(s, 3.0, refs).status == "OK"


def test_census_reports_only_gated_roots_and_never_raises(monkeypatch):
    """Review r21 F1 / F7 / F10: a bracketed census point that fails the consistency gate, or whose pair has merged
    onto the axis, makes the census INCOMPLETE and is not reported; an exhausted budget gives an INCOMPLETE census,
    never an exception."""
    s = system(np.eye(2), np.diag([0.2, 0.3]), np.diag([4.0, 25.0]), np.zeros((2, 2)))
    V, kg = 3.0, np.linspace(1e-4, 4.0, 60)
    clean = T.consistent_roots(s, V, kg)
    assert clean.complete and len(clean.oscillatory) == 2
    for p in clean.oscillatory:                                          # every reported root is consistent
        assert any(abs(p - e) <= 1e-9 * abs(e) for e in exact(s, V))
    tight = T.consistent_roots(s, V, kg, {"res_max": -1.0})            # no point can pass the residual gate
    assert not tight.complete and tight.oscillatory == [] and any("gate" in r for r in tight.reasons)
    poor = T.consistent_roots(s, V, kg, {"max_evals": 5})
    assert not poor.complete and "budget exceeded" in poor.reasons[0]


def _coupled():
    M = np.array([[2.0, 0.3], [0.3, 1.0]])
    B = np.array([[0.2, 0.05], [-0.02, 0.1]])                            # non-symmetric damping
    K = np.array([[8.0, 1.0], [1.0, 20.0]])
    Q0 = np.array([[0.0, 1.5], [-0.8, 0.5]])                             # non-symmetric (circulatory) aero
    return M, B, K, Q0


def test_order_phase_and_coordinate_invariance():
    M, B, K, Q0 = _coupled()
    s = system(M, B, K, Q0)
    V = 1.7
    ex = sorted((p for p in exact(s, V) if p.imag > 0), key=lambda p: p.imag)
    base = T.consistent_roots(s, V, np.linspace(0.01, 3.0, 120))
    assert base.complete
    assert len(base.oscillatory) == 2
    for pe in ex:
        assert min(abs(pe - p) for p in base.oscillatory) < 1e-9
    # tracked step with references taken from the exact eigenvectors
    w, X = np.linalg.eig(np.block([[np.zeros((2, 2)), np.eye(2)], [-np.linalg.solve(M, K - V * V * Q0), -np.linalg.solve(M, B)]]))
    pick = [int(np.argmin(abs(w - pe))) for pe in ex]
    refs = [ref_from(w[j] * (1 + 0.003j), X[:2, j], V) for j in pick]
    st = T.track_step(s, V, refs)
    assert st.status == "OK"
    P = np.array([[0, 1], [1, 0]])                                       # DOF permutation
    sp = system(P @ M @ P.T, P @ B @ P.T, P @ K @ P.T, P @ Q0 @ P.T)
    stp = T.track_step(sp, V, [T.Ref(r.k, P @ r.x, r.p) for r in refs])
    Tm = np.array([[1.0, 0.4], [-0.2, 3.0]])                             # non-orthogonal coordinate change x = Tm z
    st_ = system(Tm.T @ M @ Tm, Tm.T @ B @ Tm, Tm.T @ K @ Tm, Tm.T @ Q0 @ Tm)
    stc = T.track_step(st_, V, [T.Ref(r.k, np.linalg.solve(Tm, r.x) * np.exp(0.7j), r.p) for r in refs])   # + phase
    for other in (stp, stc):
        assert other.status == "OK"
        for a, b in zip(st.roots, other.roots):
            assert abs(a.p - b.p) <= 1e-9 * abs(a.p)


def test_coalescence_flutter_label_free_count_matches_the_exact_flutter_speed():
    """M = I, B = 0, K = diag(4, 9), Q0 = [[0, 1], [-1, 0]] * c: Keff eigenvalues 6.5 +- sqrt(6.25 - q^2 c^2);
    complex (one root with Re p > 0) for q c > 2.5. With c = 1 and q = V^2: V_F = sqrt(2.5)."""
    s = system(np.eye(2), np.zeros((2, 2)), np.diag([4.0, 9.0]), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    VF = np.sqrt(2.5)
    below = T.consistent_roots(s, 0.97 * VF, np.linspace(0.01, 3.0, 150))
    above = T.consistent_roots(s, 1.03 * VF, np.linspace(0.01, 3.0, 150))
    assert below.complete and above.complete
    assert below.n_flutter == 0 and below.n_neutral == 2                 # undamped: Re p ~ 1e-18 is NEUTRAL, not flutter
    assert above.n_flutter == 1 and above.n_neutral == 0
    assert below.static_unstable == 0 and above.static_unstable == 0      # flutter, not divergence


def test_near_defective_eigenvalue_is_flagged_ambiguous_by_the_condition_number():
    s = system(np.eye(2), np.zeros((2, 2)), np.diag([4.0, 9.0]), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    V = np.sqrt(2.5) * (1 - 1e-13)                                       # 1e-13 below coalescence
    c = T.candidates(s, V, 0.5, T.DEFAULTS)
    assert max(cd.kappa for cd in c) > T.DEFAULTS["kappa_max"]
    far = T.candidates(s, 0.5, 0.5, T.DEFAULTS)
    assert max(cd.kappa for cd in far) < 1e3


def test_divergence_root_on_a_grid_node_is_found_by_the_closed_interval_scan():
    """Q0 = diag(1, 0): det(K - q Q0) = (4 - V^2) * 9 vanishes at V_D = 2, which is EXACTLY a node of the scan
    (V_max = 4, n = 400: node 199 is 2.0). The frozen strict sign test misses such a node (OI-57, strict xfail kept)."""
    s = system(np.eye(2), np.diag([0.1, 0.1]), np.diag([4.0, 9.0]), np.diag([1.0, 0.0]))
    Vs = np.linspace(4.0 / 400, 4.0, 400)
    assert Vs[199] == 2.0                                                # the premise of the test
    v = T.divergence_speeds_closed(s, 4.0, 400)
    assert len(v) == 1 and abs(v[0] - 2.0) <= 1e-12
    above = T.consistent_roots(s, 2.5, np.linspace(0.01, 3.0, 60))
    assert above.static_unstable == 1 and above.n_real_unstable == 1 and above.n_flutter == 0   # divergence, not flutter


def test_classify_point_from_the_eigenvalue_itself():
    assert T.classify_point(-3.0 + 0j, 0.4, 10.0, 0.5) == "NON_OSCILLATORY"            # OI-58: never a damping value
    assert T.classify_point(-1 + 8j, 0.4, 10.0, 0.5) == "OSCILLATORY_CONSISTENT"        # 8 * 0.5 / 10 = 0.4
    assert T.classify_point(-1 + 8j, 0.41, 10.0, 0.5) == "OSCILLATORY_INCONSISTENT"


def test_budget_bounds_the_work():
    M, B, K, Q0 = _coupled()
    s = system(M, B, K, Q0)
    refs = [T.Ref(0.3, np.array([1, 0], complex), 0.1 + 2j)]
    st = T.track_step(s, 1.7, refs, {"max_evals": 1})     # the fixed point needs 2 evaluations
    assert st.status == "UNRESOLVED" and st.roots[0].status == "BUDGET_EXCEEDED" and st.evals > 1
    cen = T.consistent_roots(s, 1.7, np.linspace(0.01, 3, 50), {"max_evals": 10})   # INCOMPLETE, never raises (r21 F10)
    assert not cen.complete and "budget exceeded" in cen.reasons[0]


def _splitting_branch():
    """n = 1, M = 1, B = 0, K = 100, Q(k) = -20 i k^2, b = 0.5, rho = 2, V = 2 (q = 4): B_eff = q b/(V k) * 20 k^2 = 20 k,
    so p^2 + 20 k p + 100 = 0: the complex pair splits onto the real axis at k = 1. Exact consistent root:
    Im p b/V = 2.5 sqrt(1 - k^2) = k  ->  k* = 2.5 / sqrt(7.25), p* = -10 k* + i 10 sqrt(1 - k*^2)."""
    s = AeroelasticSystem(M=np.eye(1), B=np.zeros((1, 1)), K=np.array([[100.0]]), K_hyst=np.array([[100.0 + 0j]]),
                          Q=lambda k: np.array([[-20j * k * k]]), b_ref=B_REF, rho=RHO)
    ks = 2.5 / np.sqrt(7.25)
    return s, 2.0, ks, complex(-10 * ks, 10 * np.sqrt(1 - ks * ks))


def test_census_branch_ending_on_the_real_axis_inside_the_grid():
    s, V, ks, ps = _splitting_branch()
    c = T.consistent_roots(s, V, np.linspace(0.01, 2.0, 41))
    assert c.complete, c.reasons                                       # count conserved; phi < 0 at the branch end
    assert len(c.oscillatory) == 1 and abs(c.oscillatory[0] - ps) < 1e-9 * abs(ps)
    coarse = T.consistent_roots(s, V, [0.01, 0.5, 1.5])                # the branch ends after 0.5 with phi > 0
    assert not coarse.complete and coarse.oscillatory == []
    assert any("branch ends" in r for r in coarse.reasons)


def test_tracker_on_the_splitting_branch_converges_to_the_exact_root():
    s, V, ks, ps = _splitting_branch()
    st = T.track_step(s, V, [T.Ref(0.9, np.array([1], complex), complex(-9.0, 4.0))])
    assert st.status == "OK" and abs(st.roots[0].p - ps) < 1e-9 * abs(ps) and abs(st.roots[0].k - ks) < 1e-10


def test_real_qz_gives_real_roots_by_block_structure():
    """M11.2 (replaces the M11.1 'no conjugate partner => real' test): for a real QEP the real QZ algorithm returns a
    real eigenvalue from a 1 x 1 Schur block, Im exactly 0, with a real eigenvector whose backward error is at round-off
    level. Oracle: p = -1, -4 (overdamped DOF) and +-3i."""
    s = system(np.eye(2), np.diag([5.0, 0.0]), np.diag([4.0, 9.0]), np.zeros((2, 2)))
    cs = T.candidates(s, 2.0, 0.5, dict(T.DEFAULTS))
    real = sorted(c.p.real for c in cs if c.real)
    osc = [c.p for c in cs if not c.real]
    assert len(real) == 2 and abs(real[0] + 4) < 1e-12 and abs(real[1] + 1) < 1e-12
    assert len(osc) == 1 and abs(osc[0] - 3j) < 1e-12
    assert all(c.residual < 1e-14 for c in cs)
    assert all(np.all(c.x.imag == 0) for c in cs if c.real)


def test_lone_eigenvalue_without_partner_is_not_silently_real(monkeypatch):
    """M11.2 brief section 4: 'Do not assume that absence of a detected conjugate partner alone proves that a root is
    real.' An injected lone non-real eigenvalue (Im = +-1e-8 |p| on p = -1, no partner) makes the candidate set
    incomplete: candidates() raises, track_step reports UNRESOLVED, the census is INCOMPLETE - never a stability count."""
    s = system(np.eye(2), np.diag([5.0, 0.0]), np.diag([4.0, 9.0]), np.zeros((2, 2)))
    clean = T.eig
    for sign in (+1.0, -1.0):
        def noisy(A, E, left=True, right=True, sign=sign):
            mu, vl, vr = clean(A, E, left=left, right=right)
            mu = mu.astype(complex)
            j = int(np.argmin(np.abs(mu - (-1.0) / np.sqrt(9.0))))           # gam = sqrt(||K|| / ||M||) = 3
            mu[j] = mu[j] + sign * 1e-8j * abs(mu[j])
            return mu, vl, vr
        monkeypatch.setattr(T, "eig", noisy)
        with pytest.raises(T.CandidateSetError):
            T.candidates(s, 2.0, 0.5, dict(T.DEFAULTS))
        st = T.track_step(s, 2.0, [T.Ref(k=3.0 * B_REF / 2.0, x=np.array([0, 1], complex), p=3j)])
        assert st.status == "UNRESOLVED" and st.roots[0].status == "CANDIDATE_SET_INCOMPLETE"
        cen = T.consistent_roots(s, 2.0, np.linspace(0.05, 2.0, 20))
        assert not cen.complete and "candidate set incomplete" in cen.reasons[0]
    monkeypatch.setattr(T, "eig", clean)
    near = [c for c in T.candidates(s, 2.0, 0.5, dict(T.DEFAULTS)) if not c.real]   # a genuine pair keeps its partner
    assert len(near) == 1 and abs(near[0].p - 3j) < 1e-12


def test_real_candidate_failing_the_realified_residual_gate_is_rejected():
    """A real candidate is accepted only with backward error <= res_max of its realified eigenpair; with res_max < 0
    (gate forced to fail) the set is reported incomplete instead of silently real."""
    s = system(np.eye(2), np.diag([5.0, 0.0]), np.diag([4.0, 9.0]), np.zeros((2, 2)))
    with pytest.raises(T.CandidateSetError, match="realified backward-error"):
        T.candidates(s, 2.0, 0.5, dict(T.DEFAULTS, res_max=-1.0))


def test_critically_damped_double_root_keeps_the_eigenvalue_count():
    """Defective double real eigenvalue (critical damping, p = -2 twice): QZ returns two reals or a pair split by
    round-off; in both cases the candidate set has 2n eigenvalues and no non-real candidate with |Im| <= osc_tol |p|."""
    s = system(np.eye(2), np.diag([4.0, 0.0]), np.diag([4.0, 9.0]), np.zeros((2, 2)))
    cs = T.candidates(s, 2.0, 0.5, dict(T.DEFAULTS))
    n_real = sum(c.real for c in cs)
    n_osc = sum(not c.real for c in cs)
    assert 2 * n_osc + n_real == 4
    assert all(abs(c.p.imag) > T.DEFAULTS["osc_tol"] * abs(c.p) for c in cs if not c.real)
