"""V1-5: signs, units and limits of the Theodorsen aerodynamic matrix (formulation Eqs. 2.2-2.3).

Includes an element-by-element comparison with the nondimensional NACA 496 coefficients as
implemented in the published Matlab code of NASA TP-2015-218765 App. B (PDF pp. 59-61),
which is an independent statement of the same equations in a different form.
"""
import numpy as np
import pytest

from agard_flutter import aero_2d, typical_section as ts
from agard_flutter.aeroelastic_system import typical_section_system
from agard_flutter.theodorsen import theodorsen_C

B, A = 0.3048, -0.4
KS = [1e-6, 0.05, 0.2, 0.4355, 1.0, 3.0]


def test_quasi_steady_limit_lift_slope_and_quarter_chord():
    Q = aero_2d.theodorsen_q_matrix(0.0, B, A, "project")        # q = [h_up, alpha], f = [L, M_EA]
    assert np.allclose(Q[:, 0], 0.0)                              # steady plunge: no load
    assert Q[0, 1].real == pytest.approx(2 * np.pi * 2 * B, rel=1e-15)   # dL/dalpha = q c 2 pi
    assert Q[1, 1].real == pytest.approx(4 * np.pi * B**2 * (A + 0.5), rel=1e-15)
    assert Q[1, 1].real / Q[0, 1].real == pytest.approx(B * (A + 0.5), rel=1e-15)  # lift at 1/4 chord
    assert np.allclose(Q.imag, 0.0)


@pytest.mark.parametrize("k", KS)
def test_pure_plunge_aerodynamic_damping_is_positive(k):
    """Mean power of the aero force on harmonic plunge = 1/2 q omega Im(Q_hh) |h|^2 must be < 0."""
    for conv in ("project", "theodorsen"):
        Q = aero_2d.theodorsen_q_matrix(k, B, A, conv)
        assert Q[0, 0].imag < 0


@pytest.mark.parametrize("k", KS)
def test_convention_transform(k):
    T = ts.convention_transform("project")
    Qt = aero_2d.theodorsen_q_matrix(k, B, A, "theodorsen")
    assert np.allclose(aero_2d.theodorsen_q_matrix(k, B, A, "project"), T @ Qt @ T, rtol=1e-15, atol=0)


@pytest.mark.parametrize("k", KS)
def test_dimensional_scaling(k):
    """Q = [[-, m], [m, m^2]]: Q(k, s b) = D Q(k, b) D with D = diag(1, s)."""
    s = 3.1
    D = np.diag([1.0, s])
    assert np.allclose(aero_2d.theodorsen_q_matrix(k, s * B, A), D @ aero_2d.theodorsen_q_matrix(k, B, A) @ D,
                       rtol=1e-13, atol=0)


def test_noncirculatory_apparent_mass():
    rho, V, k = 1.225, 40.0, 0.7
    omega = k * V / B
    q = 0.5 * rho * V**2
    for conv in ("project", "theodorsen"):
        Mnc = aero_2d.apparent_mass_matrix(rho, B, A, conv)
        assert np.allclose(q * aero_2d.q_noncirculatory(k, B, A, conv).real, omega**2 * Mnc, rtol=1e-13)
        assert np.allclose(Mnc, Mnc.T) and np.all(np.linalg.eigvalsh(Mnc) > 0)


def test_split_and_C_override():
    k = 0.3
    Q = aero_2d.theodorsen_q_matrix(k, B, A)
    assert np.allclose(Q, aero_2d.q_noncirculatory(k, B, A) + aero_2d.q_circulatory(k, B, A, C=theodorsen_C(k)))
    # circulatory part is linear in C
    c1, c2 = 0.3 - 0.1j, 0.8 + 0.05j
    lin = aero_2d.q_circulatory(k, B, A, C=c1 + c2)
    assert np.allclose(lin, aero_2d.q_circulatory(k, B, A, C=c1) + aero_2d.q_circulatory(k, B, A, C=c2))


def test_divergence_closed_form():
    """det(K - q_D Q(0)) = 0 at the closed-form q_D (corrected formula, 4 pi)."""
    sec = ts.TypicalSection(b=B, a=A, x_alpha=0.2, r_alpha_sq=0.25, omega_h=50, omega_alpha=100, m=3.0)
    qD = aero_2d.divergence_dynamic_pressure(sec.K_alpha, B, A)
    K = ts.stiffness_matrix(sec)
    Q0 = aero_2d.theodorsen_q_matrix(0.0, B, A).real
    # det(K - q Q(0)) / det(K) = 1 - q/q_D exactly (Q(0) has a zero plunge column)
    for frac in (0.25, 0.5, 1.0, 2.0):
        ratio = np.linalg.det(K - frac * qD * Q0) / np.linalg.det(K)
        assert ratio == pytest.approx(1.0 - frac, abs=1e-12)
    # hence the 2 pi formula of formulation §2.3 (twice q_D) is not a divergence point (ratio -1)
    with pytest.raises(ValueError):
        aero_2d.divergence_dynamic_pressure(1.0, B, -0.5)


def test_rejects_invalid_input():
    with pytest.raises(ValueError):
        aero_2d.theodorsen_q_matrix(-0.1, B, A)
    with pytest.raises(ValueError):
        aero_2d.theodorsen_q_matrix(0.1, 0.0, A)


def _perry_matrix(k, kappa, a, x_a, r_a2, Om_a, Om_h, X):
    """NACA 496 subcase-1 matrix N(X) from TP-2015-218765 App. B (R', R'', I terms, a and c independent)."""
    C = theodorsen_C(k)
    F, G = C.real, C.imag
    kinv = 1.0 / k
    RI1 = a + 0.5
    RI2 = (0.5 - a) * G - kinv * F
    RI4 = (0.5 - a) * F + kinv * G
    R1 = (-r_a2 / kappa - (1 / 8 + a * a)) + kinv * 2 * RI1 * RI2
    R3 = (-x_a / kappa + a) + kinv * 2 * RI1 * G
    R7 = (-x_a / kappa + a) - kinv * 2 * RI2
    R9 = (-1 / kappa - 1) - kinv * 2 * G
    I11 = -2 * RI1 * RI4 + (0.5 - a)
    I13 = -2 * RI1 * F
    I17 = 2 * RI4 + 1
    I19 = 2 * F
    return np.array([[R1 + 1j * kinv * I11 + Om_a * X, R3 + 1j * kinv * I13],
                     [R7 + 1j * kinv * I17, R9 + 1j * kinv * I19 + Om_h * X]])


@pytest.mark.parametrize("k,V", [(0.1, 30.0), (0.4355, 52.8), (0.9, 20.0), (2.5, 7.0)])
def test_matches_published_naca496_coefficients(k, V):
    """N_perry = diag(1/(kappa w^2 m b^2), 1/(kappa w^2 m b)) P D_T P^T diag(1, b), where D_T is
    our dimensional flutter matrix (Theodorsen convention), P reorders (h, alpha) -> (alpha, h)
    and the column scaling expresses h as h/b. Reference quantities: omega_r = omega_alpha,
    r_r = r_alpha (TP-2015 Eq. C2-C4)."""
    rho, kappa = 1.225, 0.1
    sec = ts.TypicalSection.from_kappa(b=B, a=A, x_alpha=0.2, r_alpha_sq=0.25, omega_h=50, omega_alpha=100,
                                       kappa=kappa, rho=rho)
    sysT = typical_section_system(sec, rho, "theodorsen")
    omega = k * V / B
    D = sysT.flutter_matrix(omega, V)
    P = np.array([[0, 1], [1, 0]])
    N_ours = np.diag([1 / (kappa * omega**2 * sec.m * B**2), 1 / (kappa * omega**2 * sec.m * B)]) @ (P @ D @ P.T) \
        @ np.diag([1.0, B])
    r_a = np.sqrt(sec.r_alpha_sq)
    Om_a = 1.0
    Om_h = (sec.omega_h / (sec.omega_alpha * r_a)) ** 2
    X = (1 / kappa) * (B * r_a * sec.omega_alpha / (V * k)) ** 2
    N_ref = _perry_matrix(k, kappa, A, sec.x_alpha, sec.r_alpha_sq, Om_a, Om_h, X)
    assert np.allclose(N_ours, N_ref, rtol=1e-12, atol=1e-12 * np.abs(N_ref).max())
