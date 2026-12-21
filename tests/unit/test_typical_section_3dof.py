"""3-DOF structural model (NACA 496 p. 9; NACA 741 B6-B7 additions)."""
import numpy as np
import pytest

from agard_flutter import typical_section as ts2
from agard_flutter import typical_section_3dof as t3
from agard_flutter.k_method import k_point

SEC = t3.TypicalSection3(b=0.3048, a=-0.4, c=0.5, x_alpha=0.2, r_alpha_sq=0.25, x_beta=1 / 80,
                         r_beta_sq=1 / 160, omega_h=50, omega_alpha=100, omega_beta=125, m=3.5)


@pytest.mark.parametrize("conv", ["project", "theodorsen"])
def test_symmetric_positive_definite(conv):
    for A in (t3.mass_matrix(SEC, conv), t3.stiffness_matrix(SEC, conv)):
        assert np.array_equal(A, A.T) and np.all(np.linalg.eigvalsh(A) > 0)


def test_h_alpha_block_equals_verified_2dof_model():
    s2 = ts2.TypicalSection(b=SEC.b, a=SEC.a, x_alpha=SEC.x_alpha, r_alpha_sq=SEC.r_alpha_sq, omega_h=SEC.omega_h,
                            omega_alpha=SEC.omega_alpha, m=SEC.m)
    for conv in ("project", "theodorsen"):
        assert np.allclose(t3.mass_matrix(SEC, conv)[:2, :2], ts2.mass_matrix(s2, conv), rtol=1e-15)
        assert np.allclose(t3.stiffness_matrix(SEC, conv)[:2, :2], ts2.stiffness_matrix(s2, conv), rtol=1e-15)


def test_kinetic_energy_with_aileron_point_masses():
    """Wing points x_p aft of EA move down by h + x_p alpha; aileron points x_q aft of the hinge by
    h + (b(c-a) + x_q) alpha + x_q beta. M_s must reproduce T = 1/2 sum m (w_dot)^2."""
    rng = np.random.default_rng(3)
    b, a, c = 0.4, -0.3, 0.5
    xw = rng.uniform(-1, c, 20) * b - a * b             # wing points, aft of EA [m]
    mw = rng.uniform(0.2, 1.0, 20)
    xq = rng.uniform(0, 1 - c, 8) * b                   # aileron points, aft of hinge [m]
    mq = rng.uniform(0.05, 0.2, 8)
    xq_ea = b * (c - a) + xq
    M = mw.sum() + mq.sum()
    S_a = (mw * xw).sum() + (mq * xq_ea).sum()
    I_a = (mw * xw**2).sum() + (mq * xq_ea**2).sum()
    S_b, I_b = (mq * xq).sum(), (mq * xq**2).sum()
    sec = t3.TypicalSection3(b=b, a=a, c=c, x_alpha=S_a / (M * b), r_alpha_sq=I_a / (M * b * b), x_beta=S_b / (M * b),
                             r_beta_sq=I_b / (M * b * b), omega_h=1, omega_alpha=2, omega_beta=3, m=M)
    Mt = t3.mass_matrix(sec, "theodorsen")
    for _ in range(5):
        qd = rng.normal(size=3)
        Tm = 0.5 * qd @ Mt @ qd
        Tp = 0.5 * (np.sum(mw * (qd[0] + xw * qd[1]) ** 2) + np.sum(mq * (qd[0] + xq_ea * qd[1] + xq * qd[2]) ** 2))
        assert Tm == pytest.approx(Tp, rel=1e-12)


def test_in_vacuo_and_aileron_decoupling():
    w = t3.in_vacuo_frequencies(SEC)
    from scipy.linalg import eigh
    assert np.allclose(w**2, eigh(t3.stiffness_matrix(SEC), t3.mass_matrix(SEC), eigvals_only=True))
    # very stiff aileron: lowest two frequencies tend to the 2-DOF (h, alpha) frequencies
    import dataclasses
    stiff = dataclasses.replace(SEC, omega_beta=1e6)
    assert np.allclose(t3.in_vacuo_frequencies(stiff)[:2], t3.in_vacuo_frequencies(SEC, ("h", "alpha")), rtol=1e-6)


def test_xi_scales_only_alpha_beta_and_h_beta_entries():
    import dataclasses
    s0 = dataclasses.replace(SEC, xi=0.0)
    sys1, sys0 = t3.system_3dof(SEC, 1.225), t3.system_3dof(s0, 1.225)
    for A1, A0 in ((sys1.M, sys0.M), (sys1.Q(0.4), sys0.Q(0.4))):
        assert A0[1, 2] == 0 and A0[0, 2] == 0
        mask = np.ones((3, 3), bool)
        mask[1, 2] = mask[0, 2] = False
        assert np.allclose(A1[mask], A0[mask])
    assert np.allclose(sys0.W, sys1.W)                       # tracking weight stays symmetric


def test_hysteretic_damping_enters_stiffness_only():
    import dataclasses
    sd = dataclasses.replace(SEC, g_alpha=0.05, g_beta=0.02, g_h=0.01)
    s = t3.system_3dof(sd, 1.225)
    assert np.allclose(np.diag(s.K_hyst).imag, np.array([0.01, 0.05, 0.02]) * np.diag(s.K))
    # with rho -> 0 the k-method returns the structural damping as required g of each mode (uncoupled)
    unc = dataclasses.replace(sd, x_alpha=0.0, x_beta=0.0, g_alpha=0.03, g_beta=0.03, g_h=0.03)
    pt = k_point(t3.system_3dof(unc, 1e-12), 1.0)
    assert np.allclose(pt.g, -0.03, atol=1e-9)    # required additional damping = -g_structural


def test_dof_subsets_and_validation():
    s = t3.system_3dof(SEC, 1.225, dofs=("alpha", "beta"))
    assert s.M.shape == (2, 2) and s.dof_names == ("alpha", "beta")
    with pytest.raises(ValueError):
        t3.TypicalSection3(**{**SEC.__dict__, "c": -0.5})          # hinge ahead of EA
