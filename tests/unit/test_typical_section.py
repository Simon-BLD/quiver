"""V1-1: structural matrices of the typical section (formulation Eq. 2.1)."""
import numpy as np
import pytest
from scipy.linalg import eigh

from agard_flutter import typical_section as ts

SEC = ts.TypicalSection(b=0.3048, a=-0.4, x_alpha=0.2, r_alpha_sq=0.25, omega_h=50.0, omega_alpha=100.0, m=3.5)


@pytest.mark.parametrize("conv", ["project", "theodorsen"])
def test_symmetry_and_positive_definiteness(conv):
    M, K = ts.mass_matrix(SEC, conv), ts.stiffness_matrix(SEC, conv)
    for A in (M, K):
        assert np.allclose(A, A.T, rtol=0, atol=0)
        assert np.all(np.linalg.eigvalsh(A) > 0)


def test_convention_transform_is_the_only_sign_change():
    Mt, Mp = ts.mass_matrix(SEC, "theodorsen"), ts.mass_matrix(SEC, "project")
    assert Mt[0, 1] == pytest.approx(SEC.m * SEC.x_alpha * SEC.b)     # c.g. aft, h down: +S_alpha
    assert Mp[0, 1] == pytest.approx(-SEC.m * SEC.x_alpha * SEC.b)    # h up: -S_alpha
    assert np.array_equal(np.diag(Mt), np.diag(Mp))
    T = ts.convention_transform("project")
    assert np.array_equal(T @ T, np.eye(2))
    with pytest.raises(ValueError):
        ts.convention_transform("z-down")


@pytest.mark.parametrize("conv,sgn", [("theodorsen", +1.0), ("project", -1.0)])
def test_kinetic_energy_matches_point_mass_integral(conv, sgn):
    """M_s reproduces T = 1/2 sum m_i (w_dot_i)^2 for an arbitrary chordwise point-mass distribution.
    Theodorsen: point x_p aft of EA moves down by h + x_p alpha; project: up by h_up - x_p alpha."""
    rng = np.random.default_rng(1)
    b, a = 0.3, -0.2
    xs = rng.uniform(-1, 1, 25) * b - a * b       # positions aft of EA [m] (chord from -b to b about midchord)
    ms = rng.uniform(0.1, 1.0, 25)
    m, S, I = ms.sum(), (ms * xs).sum(), (ms * xs**2).sum()
    sec = ts.TypicalSection(b=b, a=a, x_alpha=S / (m * b), r_alpha_sq=I / (m * b * b), omega_h=10, omega_alpha=20, m=m)
    M = ts.mass_matrix(sec, conv)
    for _ in range(5):
        qd = rng.normal(size=2)
        T_matrix = 0.5 * qd @ M @ qd
        T_points = 0.5 * np.sum(ms * (qd[0] + sgn * xs * qd[1]) ** 2)
        assert T_matrix == pytest.approx(T_points, rel=1e-12)


def test_potential_energy_and_uncoupled_frequencies():
    K = ts.stiffness_matrix(SEC)
    assert K[0, 0] == pytest.approx(SEC.m * SEC.omega_h**2)
    assert K[1, 1] == pytest.approx(SEC.m * SEC.r_alpha_sq * SEC.b**2 * SEC.omega_alpha**2)
    assert K[0, 1] == 0.0 and K[1, 0] == 0.0


def test_in_vacuo_closed_form_against_generalized_eigensolver():
    for conv in ("project", "theodorsen"):
        w2 = eigh(ts.stiffness_matrix(SEC, conv), ts.mass_matrix(SEC, conv), eigvals_only=True)
        assert np.allclose(np.sqrt(w2), ts.in_vacuo_frequencies(SEC), rtol=1e-13)
    # x_alpha = 0 decouples: exactly omega_h and omega_alpha
    s0 = ts.TypicalSection(b=1, a=0, x_alpha=0, r_alpha_sq=0.25, omega_h=50, omega_alpha=100, m=2)
    assert np.allclose(ts.in_vacuo_frequencies(s0), [50, 100], rtol=1e-14)


def test_inertial_coupling_spreads_frequencies():
    w = ts.in_vacuo_frequencies(SEC)
    assert w[0] < SEC.omega_h and w[1] > SEC.omega_alpha


def test_dimensional_scaling_with_semichord():
    """M_hh [kg/m] ~ b^0, M_ha [kg] ~ b^1, M_aa [kg m] ~ b^2 at fixed m and nondimensional data."""
    s = 2.7
    s2 = ts.TypicalSection(**{**SEC.__dict__, "b": SEC.b * s})
    D = np.diag([1.0, s])
    assert np.allclose(ts.mass_matrix(s2), D @ ts.mass_matrix(SEC) @ D, rtol=1e-14)
    assert np.allclose(ts.stiffness_matrix(s2), D @ ts.stiffness_matrix(SEC) @ D, rtol=1e-14)


def test_damping_forms():
    assert np.all(ts.viscous_damping_matrix(SEC) == 0)
    assert np.allclose(ts.hysteretic_stiffness(SEC), ts.stiffness_matrix(SEC))
    sd = ts.TypicalSection(**{**SEC.__dict__, "g_h": 0.02, "g_alpha": 0.03})
    B = ts.viscous_damping_matrix(sd)
    assert B[0, 0] == pytest.approx(0.02 * sd.m * sd.omega_h)
    assert B[1, 1] == pytest.approx(0.03 * sd.I_alpha * sd.omega_alpha)
    assert ts.hysteretic_stiffness(sd)[1, 1].imag == pytest.approx(0.03 * sd.K_alpha)


def test_from_kappa_roundtrip_and_validation():
    s = ts.TypicalSection.from_kappa(b=0.3048, a=-0.4, x_alpha=0.2, r_alpha_sq=0.25, omega_h=50, omega_alpha=100,
                                     kappa=0.1, rho=1.225)
    assert s.mass_ratio_kappa(1.225) == pytest.approx(0.1, rel=1e-15)
    with pytest.raises(ValueError):
        ts.TypicalSection(b=1, a=0, x_alpha=0.6, r_alpha_sq=0.25, omega_h=1, omega_alpha=2, m=1)  # I_cg < 0
    with pytest.raises(ValueError):
        ts.TypicalSection(b=-1, a=0, x_alpha=0, r_alpha_sq=0.25, omega_h=1, omega_alpha=2, m=1)
