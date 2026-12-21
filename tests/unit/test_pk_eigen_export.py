"""M8.5 unit tests: generic p-k eigensolution export (tools/pk_export/pk_eigen_export.py; docs/m8_5_preregistration.md §3).

Analytical systems (synthetic, no benchmark numbers), M = I, Q(k) = Q_R + i k C: the p-k damping term
-q b/(V k) Q_I = -(q b / V) C does not depend on k, so every converged p-k root is an exact eigenpair of one fixed QEP per V:
* 2-DOF, antisymmetric Q_R, non-proportional C (bending-torsion-like flutter): p, x against an independent companion-form
  eigensolution (scipy, built here), the flutter speed, stable / neutral / unstable classes, relative phases.
* 2-DOF with proportional C = c I (closed form p^2 + beta p + lambda = 0): pure coalescence through a defective exceptional
  point, where the two roots are genuinely indistinguishable: reported as uncertain, never relabelled.
* 3-DOF, diagonal Q_R: exact frequency CROSSING of modes 2 and 3; labels must follow the eigenvectors.
* 3-DOF, weak symmetric coupling, coarse sweep without bisection: VEERING step reported as uncertain, never relabelled.
* invalid points: a non-converged point and naturally non-oscillatory (overdamped) roots.
"""
import sys
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import eig
from scipy.optimize import brentq

from agard_flutter.aeroelastic_system import AeroelasticSystem
from agard_flutter.pk_solver import pk_flutter_points, pk_sweep
from agard_flutter.quadratic_eigenvalue import solve_qep
from agard_flutter.reference_cases import ROOT

sys.path.insert(0, str(ROOT / "tools" / "pk_export"))
import pk_eigen_export as px  # noqa: E402

RHO, B_REF, C_DAMP = 1.0, 1.0, -0.5


def system(w, QR, c=C_DAMP):
    w = np.asarray(w, float)
    n = len(w)
    QR = np.asarray(QR, float)

    def Q(k):
        return QR.astype(complex) + 1j * c * k * np.eye(n)

    return AeroelasticSystem(M=np.eye(n), B=np.zeros((n, n)), K=np.diag(w**2), K_hyst=np.diag(w**2).astype(complex), Q=Q,
                             b_ref=B_REF, rho=RHO, dof_names=tuple(f"q{i + 1}" for i in range(n)),
                             dof_units=tuple("m" for _ in range(n)))


def closed_form(s, V, c=C_DAMP):
    """All upper-half-plane closed-form roots (p, x) at V."""
    q = 0.5 * s.rho * V * V
    beta = -q * s.b_ref * c / V
    lam, X = np.linalg.eig(s.K - q * np.real(s.Q(1.0)))
    out = []
    for j, l in enumerate(lam):
        r = np.sqrt(complex(beta**2 / 4 - l))
        for p in (-beta / 2 + r, -beta / 2 - r):
            if p.imag > 0:
                out.append((p, X[:, j]))
    return out


TWO = dict(w=[10.0, 12.0], QR=[[0.0, 1.0], [-1.0, 0.0]])
C_NP = np.array([[-0.5, 0.2], [0.1, -0.3]])          # non-proportional aerodynamic damping (k-independent Q_I / k)


def system_np():
    w = np.array(TWO["w"])
    QR = np.array(TWO["QR"])
    return AeroelasticSystem(M=np.eye(2), B=np.zeros((2, 2)), K=np.diag(w**2), K_hyst=np.diag(w**2).astype(complex),
                             Q=lambda k: QR + 1j * k * C_NP, b_ref=B_REF, rho=RHO, dof_names=("h", "a"), dof_units=("m", "m"))


def reference_np(s, V):
    """Independent eigensolution of the fixed QEP at V: companion form [[0, I], [-K_eff, -B_eff]] with scipy.linalg.eig."""
    q = 0.5 * s.rho * V * V
    K = s.K - q * np.array(TWO["QR"])
    Bm = -q * s.b_ref / V * C_NP
    n = 2
    p, Z = eig(np.block([[np.zeros((n, n)), np.eye(n)], [-K, -Bm]]))
    return [(p[j], Z[:n, j]) for j in range(2 * n) if p[j].imag > 0]


@pytest.fixture(scope="module")
def two_dof():
    s = system_np()
    sw = pk_sweep(s, np.arange(1.0, 12.01, 0.25))
    cr = pk_flutter_points(s, sw)
    arrays, summary = px.export_sweep(s, sw, cr)
    return s, sw, cr, arrays, summary


def test_state_vector_convention():
    """solve_qep returns the displacement block of z = [x; p x]; the velocity block is p x (never exported)."""
    s = system_np()
    q = 0.5 * 64.0
    K = s.K - q * np.real(s.Q(1.0))
    Bm = -q * s.b_ref / 8.0 * C_NP
    n = 2
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-K, -Bm]])
    E = np.block([[np.eye(n), np.zeros((n, n))], [np.zeros((n, n)), np.eye(n)]])
    p, Z = eig(A, E)
    for j in range(2 * n):
        assert np.allclose(Z[n:, j], p[j] * Z[:n, j], atol=1e-12)
    p2, X2 = solve_qep(np.eye(n), Bm, K)
    for j in range(2 * n):
        i = int(np.argmin(np.abs(p - p2[j])))
        assert abs(abs(np.vdot(Z[:n, i] / np.linalg.norm(Z[:n, i]), X2[:, j])) - 1) < 1e-12
    assert np.allclose(np.linalg.norm(X2, axis=0), 1, atol=1e-14)


def test_two_dof_eigenpairs_match_independent_solution(two_dof):
    s, sw, cr, A, S = two_dof
    assert S["counts"] == {"valid": 2 * len(A["V"]), "uncertain": 0, "invalid": 0} and sw.refinements == 0
    for r in range(2):
        for i, V in enumerate(A["V"]):
            p, x = A["p"][r, i], A["x_raw"][r, i]
            ref = min(reference_np(s, V), key=lambda t: abs(t[0] - p))
            assert abs(ref[0] - p) <= 1e-10 * abs(p)
            assert px.mac(ref[1], x) >= 1 - 1e-10
    assert S["max"]["residual_solver_valid"] <= 1e-12 and S["max"]["pairing_valid"] <= 1e-12


def test_normalisation_and_relative_phase(two_dof):
    """N1, N2: unit 2-norm = unit generalised mass (M = I); the display factor is a pure phase; relative phases kept."""
    s, sw, cr, A, S = two_dof
    X, c, j = A["x_raw"], A["phase_ref_factor"], A["phase_ref_index"]
    assert np.max(np.abs(np.linalg.norm(X, axis=2) - 1)) <= 1e-12
    assert np.allclose(A["generalised_mass"], 1, atol=1e-12)
    assert np.max(np.abs(np.abs(c) - 1)) <= 1e-12
    D = px.display_vector(X, c[..., None])
    ref = np.take_along_axis(D, j[..., None], axis=2)[..., 0]
    assert np.all(ref.real > 0) and np.max(np.abs(ref.imag)) <= 1e-12
    ratio_raw = X[..., 1] / X[..., 0]
    ratio_disp = D[..., 1] / D[..., 0]
    assert np.max(np.abs(ratio_raw - ratio_disp) / np.abs(ratio_raw)) <= 1e-12   # relative modal phase and amplitude unchanged
    # the dominant coordinate (largest |x_i|^2 M_ii) is the phase reference
    assert np.array_equal(j, np.argmax(np.abs(X) ** 2, axis=2))


def test_two_dof_flutter_point_and_stability_classes(two_dof):
    """The g = 0 crossing equals the closed-form flutter speed; stable / neutral / unstable from the exported p."""
    s, sw, cr, A, S = two_dof

    def growth(V):
        return max(p.real for p, _ in reference_np(s, V))

    Vf = brentq(growth, 3.0, 12.0, xtol=1e-13)
    onset = [c for c in S["crossings"] if c["direction"] == "onset"]
    assert len(onset) == 1 and onset[0]["V"] == pytest.approx(Vf, rel=1e-9)
    i = int(np.flatnonzero(A["crit_direction"] == "onset")[0])
    p_f = A["crit_p"][i]
    assert abs(p_f.real) <= 1e-9 * abs(p_f) and A["crit_residual_recomputed"][i] <= 1e-9
    ref = min(reference_np(s, A["crit_V"][i]), key=lambda t: abs(t[0] - p_f))
    assert px.mac(ref[1], A["crit_x_raw"][i]) >= 1 - 1e-10
    g = A["g"]
    r_unst = int(A["crit_root"][i])
    assert np.all(g[r_unst][A["V"] > Vf + 1e-9] > 0) and np.all(g[:, A["V"] < Vf - 1e-9] < 0)
    assert np.all(g[1 - r_unst] < 0)
    # relative modal phase of the exported vector equals the reference (non-trivial bending-torsion phase)
    for i in (5, 20, 40):
        x = A["x_raw"][r_unst, i]
        ref = min(reference_np(s, A["V"][i]), key=lambda t: abs(t[0] - A["p"][r_unst, i]))[1]
        assert np.angle(x[1] / x[0]) == pytest.approx(np.angle(ref[1] / ref[0]), abs=1e-9)
        assert abs(np.angle(x[1] / x[0])) > 1e-3
    # envelope permission follows |g| <= 0.10 only
    osc = A["oscillatory"]
    assert np.array_equal(A["envelope_ok"], (A["status"] < 2) & osc & (np.abs(np.nan_to_num(g, nan=9)) <= 0.10))


def test_exceptional_point_is_reported_not_relabelled():
    """Proportional damping (closed form): the two roots coalesce through a defective exceptional point at
    q a = (w2^2 - w1^2)/2 (V_c = sqrt(44)). Before it every point is valid and equals the closed form; at and beyond it the
    roots are genuinely indistinguishable for the tracker: reported as uncertain, vectors and labels kept as solved."""
    s = system(**TWO)
    sw = pk_sweep(s, np.arange(1.0, 12.01, 0.25), max_refine=2)
    A, S = px.export_sweep(s, sw)
    Vc = np.sqrt(2 * (TWO["w"][1] ** 2 - TWO["w"][0] ** 2) / 2 / RHO)
    before = A["V"] < Vc - 0.5
    assert np.all(A["status"][:, before] == 0)
    for r in range(2):
        for i in np.flatnonzero(before):
            ref = min(closed_form(s, A["V"][i]), key=lambda t: abs(t[0] - A["p"][r, i]))
            assert abs(ref[0] - A["p"][r, i]) <= 1e-10 * abs(ref[0]) and px.mac(ref[1], A["x_raw"][r, i]) >= 1 - 1e-10
    assert sw.warnings and np.any(A["status"][:, A["V"] > Vc] == 1)
    for r in range(2):
        for i in range(len(A["V"])):
            assert np.array_equal(A["x_raw"][r, i], sw.points[r][i].x) and A["p"][r, i] == sw.points[r][i].p


def test_three_dof_exact_crossing_follows_eigenvectors():
    """Uncoupled modes 2 and 3 cross in frequency at q s = (w3^2 - w2^2)/2: branch labels follow the eigenvectors."""
    s = system([5.0, 10.0, 14.0], np.diag([0.0, -1.0, 1.0]))
    V = np.arange(1.0, 15.01, 0.5)                       # crossing at V = sqrt(96) = 9.798 is not a grid point
    sw = pk_sweep(s, V)
    A, S = px.export_sweep(s, sw)
    assert S["counts"]["invalid"] == 0 and S["counts"]["uncertain"] == 0
    e = np.eye(3)
    for r in range(3):
        assert np.all(np.abs(np.abs(A["x_raw"][r] @ e[r]) - 1) < 1e-12)        # branch r stays mode r
    before, after = A["V"] < 9.7, A["V"] > 9.9
    f = A["f"]
    assert np.all(f[1, before] < f[2, before]) and np.all(f[1, after] > f[2, after])   # frequency order swapped
    assert S["flag_counts"]["CLOSE_MODES"] > 0                       # close modes near the crossing are noted
    assert np.all(A["mac_prev"][:, 1:] > 1 - 1e-12)


def test_three_dof_veering_reported_and_never_relabelled():
    """Weakly coupled modes veer; a coarse sweep without bisection jumps across the veering zone: the step is reported
    (status uncertain, low step MAC), the solver's labels and vectors are kept unchanged."""
    eps = 0.3
    QR = np.diag([0.0, -1.0, 1.0])
    QR[1, 2] = QR[2, 1] = -eps
    s = system([5.0, 10.0, 14.0], QR)
    V = np.array([8.0, 9.5, 10.1, 11.5])
    sw = pk_sweep(s, V, max_refine=0)
    A, S = px.export_sweep(s, sw)
    unc = A["status"] == 1
    assert unc.any() and S["counts"]["uncertain"] == int(unc.sum())
    bad = A["flags"] & (px.FLAGS["LOW_STEP_MAC_PREV"] | px.FLAGS["LOW_STEP_MAC_NEXT"] | px.FLAGS["ASSIGN_AMBIGUOUS_PREV"]
                        | px.FLAGS["ASSIGN_AMBIGUOUS_NEXT"] | px.FLAGS["ASSIGN_SWAP_PREV"] | px.FLAGS["ASSIGN_SWAP_NEXT"])
    assert np.array_equal(bad > 0, unc)
    for r in range(3):
        for i in range(len(V)):
            assert np.array_equal(A["x_raw"][r, i], sw.points[r][i].x)
    assert S["assign_rule_consistent"]
    # the same system with the solver's bisection resolves the veering: no uncertain point
    A2, S2 = px.export_sweep(s, pk_sweep(s, V))
    assert S2["counts"]["uncertain"] == 0 and S2["counts"]["invalid"] == 0


def test_invalid_points_are_classified_and_kept():
    """A non-converged point and overdamped (non-oscillatory) roots are invalid: data kept, no envelope, reason bits."""
    s = system([1.0, 10.0], np.zeros((2, 2)), c=-1.0)      # beta = V/2: mode 1 overdamped for V > 4
    sw = pk_sweep(s, np.arange(1.0, 8.01, 0.5))
    pt = sw.points[1][3]
    sw.points[1][3] = replace(pt, converged=False, method="failed")
    A, S = px.export_sweep(s, sw)
    assert A["status"][1, 3] == 2 and A["flags"][1, 3] & px.FLAGS["NOT_CONVERGED"]
    assert np.array_equal(A["x_raw"][1, 3], pt.x)
    non = ~A["oscillatory"][0]
    assert non.any() and np.all(A["status"][0, non] == 2)
    assert np.all(A["flags"][0, non] & px.FLAGS["NON_OSCILLATORY"]) and not A["envelope_ok"][0, non].any()
    assert np.all(np.isnan(A["g"][0, non])) and np.all(A["status"][0, ~non] < 2)
    assert {d["root"] for d in S["invalid_points"]} == {0, 1}


def test_npz_is_deterministic_and_pickle_free(two_dof, tmp_path):
    s, sw, cr, A, S = two_dof
    b1 = px.npz_bytes(A, {"case": "x", "summary": S})
    b2 = px.npz_bytes(dict(A), {"summary": S, "case": "x"})
    assert b1 == b2
    p = tmp_path / "a.npz"
    p.write_bytes(b1)
    arrays, meta = px.load_npz(p)
    assert meta["case"] == "x" and set(arrays) == set(A)
    for k in A:
        assert np.array_equal(arrays[k], A[k], equal_nan=A[k].dtype.kind in "fc"), k
    with pytest.raises(TypeError):
        px.npz_bytes({"o": np.array([object()], dtype=object)}, {})


def test_exporter_has_no_benchmark_constants():
    """The generic exporter takes b_ref, M and DOF names from the system: no AGARD constant in the module."""
    src = (ROOT / "tools" / "pk_export" / "pk_eigen_export.py").read_text(encoding="utf-8")
    for bad in ("0.279349", "AGARD", "445.6", "0.499", "0.678", "0.901"):
        assert bad not in src, bad
