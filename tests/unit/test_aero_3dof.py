"""3-DOF Theodorsen aerodynamics (NACA 496 Eqs. XVIII-XX) and T-constants (NACA 496 p. 5)."""
import numpy as np
import pytest

from agard_flutter import aero_2d
from agard_flutter.aero_3dof import Theodorsen3DOF
from agard_flutter.t_functions import t_constants
from agard_flutter.theodorsen import theodorsen_C
from agard_flutter.typical_section_3dof import TypicalSection3, system_3dof

B, A, C = 0.3048, -0.4, 0.5


def _perry_T(c):
    """T constants exactly as coded in TP-2015-218765 App. B (PDF p. 59), independent transcription."""
    c2 = c * c
    t1, t2, t3, t4 = 1 + c2, 1 - c2, np.sqrt(1 - c2), np.arccos(c)
    t5, t6 = 1 / 8 + c2, 7 + 2 * c2
    return {"T1": -(1 / 3) * t3 * (2 + c2) + c * t4, "T2": c * t2 - t3 * t1 * t4 + c * t4 * t4,
            "T3": -t5 * t4 * t4 + 0.25 * c * t3 * np.arccos(c) * t6 - 0.125 * t2 * (5 * c2 + 4),
            "T4": -t4 + c * t3, "T5": -t2 - t4 * t4 + 2 * c * t3 * t4, "T7": -t5 * t4 + 0.125 * c * t3 * t6,
            "T8": -(1 / 3) * t3 * (2 * c2 + 1) + c * t4, "T10": t3 + t4, "T11": t4 * (1 - 2 * c) + t3 * (2 - c),
            "T12": t3 * (2 + c) - np.arccos(c) * (2 * c + 1), "p": -(1 / 3) * (1 - c2) ** 1.5}


@pytest.mark.parametrize("c", [-0.5, 0.0, 0.5, 0.6, 0.9])
def test_t_constants_match_published_code(c):
    T, P = t_constants(c, A), _perry_T(c)
    for key, val in P.items():
        assert T[key] == pytest.approx(val, rel=1e-13, abs=1e-14), key
    assert T["T6"] == T["T2"]
    assert T["T9"] == pytest.approx(0.5 * (-P["p"] + A * P["T4"]))
    assert T["T13"] == pytest.approx(0.5 * (-P["T7"] - (c - A) * P["T1"]))


def test_no_aileron_limit_c_equals_one():
    """c = 1: the aileron has zero chord, so it carries no aerodynamic load and induces none."""
    T = t_constants(1.0, A)
    for key in ("T1", "T3", "T4", "T5", "T7", "T8", "T10", "T11", "T12"):
        assert abs(T[key]) < 1e-14, key
    Q = Theodorsen3DOF(B, A, 1.0, 1.225).q_matrix(0.5)
    assert np.allclose(Q[:, 2], 0, atol=1e-13) and np.allclose(Q[2, :], 0, atol=1e-13)


@pytest.mark.parametrize("k", [0.0, 1e-6, 0.1, 0.4355, 1.0, 8.0])
def test_h_alpha_subset_equals_independent_2dof_implementation(k):
    Q3 = Theodorsen3DOF(B, A, C, 1.225).q_matrix(k)[:2, :2]
    Q2 = aero_2d.theodorsen_q_matrix(k, B, A, "theodorsen")
    assert np.allclose(Q3, Q2, rtol=1e-12, atol=1e-12 * np.abs(Q2).max())


@pytest.mark.parametrize("k", [0.2, 0.4476, 2.5])
def test_q_matrix_independent_of_V_and_rho_and_scales_with_b(k):
    Q = Theodorsen3DOF(B, A, C, 1.225).q_matrix(k, V=1.0)
    assert np.allclose(Theodorsen3DOF(B, A, C, 0.5).q_matrix(k, V=77.0), Q, rtol=1e-12)
    s = 2.3
    D = np.diag([1.0, s, s])
    assert np.allclose(Theodorsen3DOF(s * B, A, C, 1.225).q_matrix(k), D @ Q @ D, rtol=1e-12)


def test_split_operator_matches_harmonic_matrix():
    op = Theodorsen3DOF(B, A, C, 1.225)
    V, k = 40.0, 0.7
    w = k * V / B
    F = -w**2 * op.A() + 1j * w * op.B(V) + op.K(V) + theodorsen_C(k) * np.outer(op.d(V), op.w0(V) + 1j * w * op.w1())
    assert np.allclose(F / (0.5 * 1.225 * V**2), op.q_matrix(k, V=V), rtol=1e-14)
    # apparent-mass matrix symmetric for (h, alpha); 3x3 apparent mass is not required to be symmetric
    Am = -op.A()
    assert np.allclose(Am[:2, :2], Am[:2, :2].T)


def _perry_N(k, kappa, a, c, xa, ra2, xb, rb2, Oa_X, Ob_X, Oh_X):
    """Full 3x3 NACA 496 matrix (rows alpha, beta, h; cols alpha, beta, h/b) from TP-2015 App. B."""
    T = _perry_T(c)
    Cc = theodorsen_C(k)
    F, G = Cc.real, Cc.imag
    ki = 1.0 / k
    p = T["p"]
    R1 = a + 0.5
    R2 = (0.5 - a) * G - ki * F
    R3 = T["T11"] * G - 2 * ki * T["T10"] * F
    R4 = (0.5 - a) * F + ki * G
    R5 = T["T11"] * F + 2 * ki * T["T10"] * G
    Raap = -ra2 / kappa - (1 / 8 + a * a)
    Rabp = -rb2 / kappa - (c - a) * xb / kappa + T["T7"] / np.pi + (c - a) * T["T1"] / np.pi
    Rahp = -xa / kappa + a
    Rbbp = -rb2 / kappa + T["T3"] / np.pi**2
    Rbhp = -xb / kappa + T["T1"] / np.pi
    Rchp = -1 / kappa - 1
    Raa = Raap + ki * 2 * R1 * R2
    Rab = Rabp + ki / np.pi * ((T["T4"] + T["T10"]) * ki + R1 * R3)
    Rah = Rahp + ki * 2 * R1 * G
    Rba = Rabp - ki * T["T12"] / np.pi * R2
    Rbb = Rbbp - ki / np.pi**2 * (T["T12"] / 2 * R3 - ki * (T["T5"] - T["T4"] * T["T10"]))
    Rbh = Rbhp - ki * T["T12"] / np.pi * G
    Rca = Rahp - ki * 2 * R2
    Rcb = Rbhp - ki / np.pi * R3
    Rch = Rchp - ki * 2 * G
    Iaa = -2 * R1 * R4 + (0.5 - a)
    Iab = -(1 / np.pi) * (R1 * R5 + 2 * p + (0.5 - a) * T["T4"])
    Iah = -2 * R1 * F
    Iba = T["T12"] / np.pi * R4 + (1 / np.pi) * (p - T["T1"] - 0.5 * T["T4"])
    Ibb = 0.5 / np.pi**2 * (T["T12"] * R5 - T["T4"] * T["T11"])
    Ibh = T["T12"] / np.pi * F
    Ica = 2 * R4 + 1
    Icb = (1 / np.pi) * (R5 - T["T4"])
    Ich = 2 * F
    return np.array([[Raa + 1j * ki * Iaa + Oa_X, Rab + 1j * ki * Iab, Rah + 1j * ki * Iah],
                     [Rba + 1j * ki * Iba, Rbb + 1j * ki * Ibb + Ob_X, Rbh + 1j * ki * Ibh],
                     [Rca + 1j * ki * Ica, Rcb + 1j * ki * Icb, Rch + 1j * ki * Ich + Oh_X]])


@pytest.mark.parametrize("k,V", [(0.1, 30.0), (0.4476, 54.7), (0.9, 20.0), (2.587, 6.0), (8.0, 4.5)])
@pytest.mark.parametrize("c", [0.5, 0.6])
def test_matches_published_naca496_3dof_coefficients(k, V, c):
    """N = diag(1/(kappa w^2 M b^2), same, 1/(kappa w^2 M b)) P D_T P^T diag(1, 1, b); D_T is our
    dimensional flutter matrix (Theodorsen convention), P: (h, alpha, beta) -> (alpha, beta, h)."""
    kappa, rho = 0.1, 1.225
    sec = TypicalSection3.from_kappa(kappa=kappa, rho=rho, b=B, a=A, c=c, x_alpha=0.2, r_alpha_sq=0.25,
                                     x_beta=1 / 80, r_beta_sq=1 / 160, omega_h=50, omega_alpha=100, omega_beta=125)
    s = system_3dof(sec, rho, "theodorsen")
    w = k * V / B
    D = s.flutter_matrix(w, V)
    P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    Ns = np.diag([1 / (kappa * w**2 * sec.m * B**2)] * 2 + [1 / (kappa * w**2 * sec.m * B)])
    N_ours = Ns @ (P @ D @ P.T) @ np.diag([1.0, 1.0, B])
    N_ref = _perry_N(k, kappa, A, c, 0.2, 0.25, 1 / 80, 1 / 160,
                     0.25 * 100**2 / (kappa * w**2), (1 / 160) * 125**2 / (kappa * w**2), 50**2 / (kappa * w**2))
    assert np.allclose(N_ours, N_ref, rtol=1e-11, atol=1e-11 * np.abs(N_ref).max())
