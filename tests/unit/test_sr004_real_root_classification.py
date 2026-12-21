"""SR-004 (M11.4, OI-67) acceptance tests A1-A5 (pre-registered in docs/change_proposals/SR-004_*.md section 5).

The reference is the EXACT oracle of tests/unit/_exact_poly.py (Fraction determinant + Sturm), never the project
classifier. Synthetic QEPs: F(p) = M p^2 + B p + K (q = 0), coupled by deterministic random real congruences.
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _exact_poly import QEPSystem, congruence, count_real, det_qep  # noqa: E402

from agard_flutter import pk_continuation as pc  # noqa: E402
from agard_flutter.quadratic_eigenvalue import solve_qep  # noqa: E402

FROZEN_OSC_TOL = 1e-9


def census(M, B, K):
    return pc.axis_census(QEPSystem(M, B, K), 1.0, 1.0)


def frozen_is_real(z):
    return abs(z.imag) <= FROZEN_OSC_TOL * max(abs(z), 1e-300)


def oracle_check(M, B, K, C, decided=False):
    """Assertions of A2 / A3(i): REAL => exactly one exact real root in its disc interval; #OSC <= 2n - #real;
    no OSC disc (upper member) is centred within its radius of an exact real root-only region (implied by counts);
    decided => the classification is complete and equals the exact structure. Returns (n_exact_real, classes)."""
    d = det_qep(M, B, K)
    n_real = count_real(d)
    N = len(C.p)
    for j in np.flatnonzero(C.cls == pc.REAL):
        x, r = C.center[j].real, C.radius[j]
        assert C.p[j].imag == 0 and C.center[j].imag == 0 and abs(C.p[j] - C.center[j]) < r
        got = count_real(d, Fraction(x - r), Fraction(x + r))
        assert got == 1, f"REAL {C.p[j]} r={r}: exact real roots in disc interval = {got}"
    n_osc = int(np.sum(C.cls == pc.OSC))
    assert n_osc <= N - n_real, f"{n_osc} OSC but only {N - n_real} non-real exact roots"
    assert int(np.sum(C.cls == pc.REAL)) <= n_real
    if decided:
        assert not np.any(C.cls == pc.UNRESOLVED), C
        assert int(np.sum(C.cls == pc.REAL)) == n_real and n_osc == N - n_real
    return n_real


def rnd_T(rng, n):
    return rng.standard_normal((n, n)) + 2.0 * np.eye(n)


# ------------------------------------------------------------------------------------------------- A2 oracle families
@pytest.mark.parametrize("seed", range(6))
def test_A2_exactly_real_roots(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 2
    # each uncoupled mode: p^2 + b p + k with b^2 > 4k clearly (two distinct real roots)
    r1 = -rng.uniform(1, 50, n)
    r2 = r1 - rng.uniform(5, 50, n)
    M, B, K = congruence(np.eye(n), np.diag(-(r1 + r2)), np.diag(r1 * r2), rnd_T(rng, n))
    C = census(M, B, K)
    assert oracle_check(M, B, K, C, decided=True) == 2 * n


@pytest.mark.parametrize("seed", range(6))
def test_A2_real_roots_with_floating_point_imaginary_parts_badly_scaled(seed):
    """OI-67 type: damping ~1e8 (the 1/K_FLOOR factor), one slow positive (divergent) root per mode set."""
    rng = np.random.default_rng(100 + seed)
    n = 2 + seed % 2
    b = 10 ** rng.uniform(7.5, 8.5, n)
    slow = rng.uniform(50, 300, n) * np.where(np.arange(n) == 0, 1.0, -1.0)
    # p^2 + b p + k with slow root s: k = -s (b + s)  (other root -(b + s))
    M, B, K = congruence(np.eye(n), np.diag(b), np.diag(-slow * (b + slow)), rnd_T(rng, n))
    C = census(M, B, K)
    assert oracle_check(M, B, K, C, decided=True) == 2 * n
    assert np.sum((C.cls == pc.REAL) & (C.p.real > 0)) == 1


def test_A2_the_badly_scaled_family_exercises_the_frozen_defect():
    """At least one member of the family is misread as oscillatory by the frozen complex-QZ rule (the defect is real)."""
    bad = 0
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        n = 2 + seed % 2
        b = 10 ** rng.uniform(7.5, 8.5, n)
        slow = rng.uniform(50, 300, n) * np.where(np.arange(n) == 0, 1.0, -1.0)
        M, B, K = congruence(np.eye(n), np.diag(b), np.diag(-slow * (b + slow)), rnd_T(rng, n))
        p, _ = solve_qep(M, B, K)
        bad += sum(not frozen_is_real(z) for z in p)
    assert bad > 0


@pytest.mark.parametrize("seed", range(6))
def test_A2_clearly_oscillatory(seed):
    rng = np.random.default_rng(200 + seed)
    n = 2 + seed % 2
    w = rng.uniform(5, 100, n)
    z = rng.uniform(0.01, 0.3, n) * np.where(np.arange(n) == 0, -1.0, 1.0)   # one unstable (flutter-like) pair
    M, B, K = congruence(np.eye(n), np.diag(2 * z * w), np.diag(w * w), rnd_T(rng, n))
    C = census(M, B, K)
    assert oracle_check(M, B, K, C, decided=True) == 0
    assert np.all(C.cls == pc.OSC)


@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("seed", range(4))
def test_A2_A3_near_axis_and_near_defective_sweep(kind, seed):
    """p = -a +- i eps (complex) or -a +- eps (real), eps/a = 1e-14 ... 1e-2. Never wrong against the exact oracle;
    decided wherever the exact structure is well separated; a non-real root is never REAL (A3 i); a frozen-oscillatory
    non-real root is OSC or UNRESOLVED (A3 ii)."""
    rng = np.random.default_rng(300 + seed)
    T = rnd_T(rng, 2)
    a = 10 ** rng.uniform(-1, 3)
    for le in np.arange(-14.0, -1.5, 0.5):
        eps = a * 10 ** le
        k1 = a * a + (eps * eps if kind == "complex" else -eps * eps)
        M, B, K = congruence(np.eye(2), np.diag([2 * a, 0.3 * a]), np.diag([k1, 25 * a * a]), T)
        C = census(M, B, K)
        # decided threshold: pre-registered 1e-6; DEVIATION (M11.4, recorded in the SR-004 proposal section 5): seed 301
        # at 1e-6 has kappa = 1.7e8 and a rigorous enclosure radius 3.1 |Im mu| -> UNRESOLVED (conservative, oracle-true);
        # all seeds are decided from 10^-5.5. Correctness assertions are unchanged.
        n_real = oracle_check(M, B, K, C, decided=le >= -5.5)
        if n_real == 0:          # exact data have no real root: nothing may be REAL (A3 i)
            assert not np.any(C.cls == pc.REAL)
        p, _ = solve_qep(M, B, K)
        if n_real == 0:          # A3 ii
            assert all(c != pc.REAL for c in C.cls) and sum(not frozen_is_real(z) for z in p) <= 4


@pytest.mark.parametrize("seed", range(3))
def test_A2_real_to_complex_transition(seed):
    """p^2 + 2 a p + k across k = a^2 (discriminant zero): classes follow the exact structure, never contradict it."""
    rng = np.random.default_rng(400 + seed)
    T = rnd_T(rng, 2)
    a = 10 ** rng.uniform(0, 2)
    seen = set()
    for t in np.linspace(-1e-3, 1e-3, 41):
        M, B, K = congruence(np.eye(2), np.diag([2 * a, 0.5 * a]), np.diag([a * a * (1 + t), 30 * a * a]), T)
        C = census(M, B, K)
        n_real = oracle_check(M, B, K, C, decided=abs(t) >= 1e-5)
        seen.add(n_real)
    assert seen >= {0, 2}


def test_A2_repeated_semisimple_real_roots_are_unresolved_but_certainly_stable():
    n = 2
    M, B, K = np.eye(n), 30.0 * np.eye(n), 200.0 * np.eye(n)       # p = -10, -20, each double (semisimple)
    C = census(M, B, K)
    oracle_check(M, B, K, C)
    assert np.all(C.cls == pc.UNRESOLVED)          # a real perturbation can split a semisimple double root into a pair
    assert np.all(C.stable)                        # either way Re p < 0 (cluster disc certified in the left half-plane)


def test_A2_repeated_unstable_real_roots_are_unresolved_and_not_certainly_stable():
    M, B, K = np.eye(2), -30.0 * np.eye(2), 200.0 * np.eye(2)      # p = +10, +20 double
    C = census(M, B, K)
    oracle_check(M, B, K, C)
    assert np.all(C.cls == pc.UNRESOLVED) and not np.any(C.stable)


@pytest.mark.parametrize("seed", range(4))
def test_A2_ordering_and_scaling_invariance(seed):
    rng = np.random.default_rng(500 + seed)
    n = 3
    w = rng.uniform(5, 100, n)
    B0 = np.diag([2 * 0.05 * w[0], 1e3, -0.02 * w[2]])
    K0 = np.diag([w[0] ** 2, -5e3, w[2] ** 2])
    M, B, K = congruence(np.eye(n), B0, K0, rnd_T(rng, n))
    ref = census(M, B, K)
    key = sorted(zip(np.round(ref.p, 6).tolist(), ref.cls.tolist()), key=lambda t: (t[0].real, t[0].imag))
    P = np.eye(n)[rng.permutation(n)]
    for alpha, beta, Pm in ((1.0, 1.0, P), (1e6, 1.0, np.eye(n)), (1e-6, 1.0, P), (1.0, 1e3, np.eye(n)), (1.0, 1e-3, P)):
        C = census(alpha * Pm.T @ M @ Pm, alpha * beta * Pm.T @ B @ Pm, alpha * beta ** 2 * Pm.T @ K @ Pm)
        got = sorted(zip(np.round(C.p / beta, 6).tolist(), C.cls.tolist()), key=lambda t: (t[0].real, t[0].imag))
        assert [c for _, c in got] == [c for _, c in key]


# ------------------------------------------------------------------------------------- A4 incomplete conjugate-pair set
# DEVIATION (M11.4): the pre-registered A4 ("an unpaired non-real eigenvalue is never REAL or OSC") was refuted by a
# CORRECT certified statement: after a small corruption (+1e-3 i) the residual-based disc grows and still contains
# exactly the true eigenvalue, off the axis, so OSC is true. A4 is split: (a) a corrupted list yields only oracle-true
# statements and every certified disc contains the true eigenvalue; (b) a grossly inconsistent list is UNRESOLVED.
def test_A4a_corrupted_eigenvalue_list_gives_only_true_certified_statements():
    M, B, K = np.eye(2), np.diag([0.2, 0.3]), np.diag([100.0, 400.0])
    S = pc.spectrum(QEPSystem(M, B, K), 1.0, 1.0)
    true = S.p.copy()
    j = int(np.argmax(S.p.imag))
    S.p[j] = S.p[j] + 1e-3j                      # breaks the conjugate pairing of one member
    C = pc.axis_census(QEPSystem(M, B, K), 1.0, 1.0, S=S)
    oracle_check(M, B, K, C)
    for i in np.flatnonzero(C.cls != pc.UNRESOLVED):
        assert np.min(np.abs(true - C.center[i])) <= C.radius[i]


def test_A4b_grossly_inconsistent_pair_set_is_unresolved():
    M, B, K = np.eye(2), np.diag([0.2, 0.3]), np.diag([100.0, 400.0])
    S = pc.spectrum(QEPSystem(M, B, K), 1.0, 1.0)
    j = int(np.argmax(S.p.imag))
    jj = int(np.argmin(np.abs(S.p - np.conj(S.p[j]))))
    other = [i for i in range(4) if i not in (j, jj)][0]
    S.p[jj] = S.p[other]                         # the conjugate partner of p_j is missing from the list
    C = pc.axis_census(QEPSystem(M, B, K), 1.0, 1.0, S=S)
    oracle_check(M, B, K, C)
    assert C.cls[jj] == pc.UNRESOLVED and C.cls[other] == pc.UNRESOLVED


# ---------------------------------------------------------------------------------------- A5 spectrum refactor identity
def test_A5_spectrum_is_bitwise_unchanged_by_the_pencil_refactor():
    """Pinned values of spectrum() on a fixed coupled QEP (computed with the SR-003 code before SR-004)."""
    rng = np.random.default_rng(7)
    M, B, K = congruence(np.eye(3), np.diag([0.4, 1e3, -0.3]), np.diag([50.0, -5e3, 900.0]), rnd_T(rng, 3))
    S = pc.spectrum(QEPSystem(M, B, K), 1.0, 1.0)
    pinned = np.load(Path(__file__).with_name("data") / "sr004_spectrum_pin.npz")
    for name in ("p", "eta", "kappa", "delta", "residual"):
        assert np.array_equal(getattr(S, name), pinned[name]), name


# ----------------------------------------------------------------------------------------------- A1 OI-67 reproduction
T8_CASES = [(45, 333.4486, 140.9), (45, 333.4582431659034, 140.9), (54, 401.40, 170.17), (54, 404.32, 171.31)]


@pytest.fixture(scope="module")
def t8():
    root = Path(__file__).resolve().parents[2]
    for p in (root / "tools", root / "tools" / "m9_5"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import hump_search as hs
    from hump_point_diag import combo_of
    from aerocase.flutterrun import modal_system
    from agard_flutter.coupling.gaf_interp import GAFInterpolator
    from agard_flutter.reference_cases import load_tp2015_standard_case
    c = load_tp2015_standard_case()

    def system(pt):
        tab, f, _ = hs.sweep_of(hs.section(c, *combo_of(pt)), c.rho)
        Qk = GAFInterpolator(tab, hs.SETTINGS["interpolation"], hs.SETTINGS["low_k"], tuple(tab.mode_ids))
        return modal_system(f, Qk, c.rho, 0.0, None, tab.mode_ids)
    return {45: system(45), 54: system(54)}


@pytest.mark.parametrize("pt,V,root", T8_CASES)
def test_A1_OI67_positive_real_root_is_certified_and_the_record_is_consistent(t8, pt, V, root):
    from agard_flutter.pk_solver import K_FLOOR, pk_eigensystem
    from agard_flutter.stability import pk_real_roots, real_root_census, static_unstable_count
    s = t8[pt]
    p_frozen, _, (M, B, K) = pk_eigensystem(s, V, K_FLOOR)
    j = int(np.argmin(np.abs(p_frozen - root)))
    assert not frozen_is_real(p_frozen[j])                      # the documented defect (frozen rule)
    rr = pk_real_roots(s, V)
    assert np.sum(np.abs(rr - root) < 1.0) == 1 and np.sum(rr > 0) == 1
    assert static_unstable_count(s, V) == 1
    R = real_root_census(s, V)
    assert not R.unresolved
    # exact oracle on the same k -> 0 matrices: one real root within the certified disc
    C = pc.axis_census(s, V, K_FLOOR)
    oracle_check(M, B, K, C, decided=True)


def test_A1_stability_record_consistent_where_frozen_was_not(t8):
    from agard_flutter.stability import StabilityRecord
    from agard_flutter import stability as st
    s = t8[45]
    V = 333.4582431659034
    rr = st.pk_real_roots(s, V)
    rc = [st.classify(complex(r, 0.0)) for r in rr]
    assert sum(c.unstable for c in rc) == st.static_unstable_count(s, V)
    assert "real_unresolved" in StabilityRecord.__dataclass_fields__
