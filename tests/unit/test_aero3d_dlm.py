"""M4-C: DLM kernel, spanwise integration, AIC properties (roadmap V4)."""
import warnings

import numpy as np
import pytest

from agard_flutter.aero3d.aic import assemble_aic, k_dimensional, k_from_nastran
from agard_flutter.aero3d.dlm import dlm_increment
from agard_flutter.aero3d.dlm_kernel import integrals_I1_I2, integrals_quadrature, kernel_K1_K2, kernel_P1_P2
from agard_flutter.aero3d.loads import rigid_motion, solve_motion
from agard_flutter.aero3d.mesh import AeroMesh
from agard_flutter.aero3d.planforms import agard_mesh, rectangular_wing

pytestmark = pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
B_REF = 0.279349


# ------------------------------------------------------------------ kernel integrals
U1 = [-20.0, -5.0, -1.5, 0.0, 1.0, 3.0, 10.0, 40.0]
K1 = [0.0, 0.1, 1.0, 3.0, 10.0]


@pytest.fixture(scope="module")
def quad_table():
    return {(u, k): integrals_quadrature(u, k) for u in U1 for k in K1}


@pytest.mark.parametrize("method,tol1,tol2", [("desmarais", 2e-4, 5e-4), ("laschka", 5e-3, 8e-2)])
def test_integral_approximations_against_quadrature(quad_table, method, tol1, tol2):
    """I1, I2 approximations vs adaptive quadrature of their definitions (absolute errors).
    Laschka's I2 error reaches ~4e-2 only where |I2| << 1 (large u1 k1); I2 enters only the
    non-planar kernel part (zero for planar wings)."""
    for (u, k), (r1, r2) in quad_table.items():
        a1, a2 = integrals_I1_I2(np.array([u]), np.array([k]), method)
        assert abs(a1[0] - r1) < tol1, (u, k)
        assert abs(a2[0] - r2) < tol2, (u, k)
        if k == 0.0:                                                  # steady values exact
            assert abs(a1[0] - r1) < 1e-11 and abs(a2[0] - r2) < 1e-11


def test_kernel_steady_limit_matches_closed_form():
    """K1(k -> 0) = K10 and K2(k -> 0) = K20 (Rodden 1971 Eqs. 15-16, DLR 2.63-2.64)."""
    rng = np.random.default_rng(4)
    x, y, z = rng.normal(size=(3, 50))
    for M in (0.0, 0.5, 0.678):
        K1, K2, K10, K20, _ = kernel_K1_K2(x, y, z, 0.1, 0.3, 0.0, M)
        assert np.allclose(K1, K10, atol=1e-12) and np.allclose(K2, K20, atol=1e-12)
        P1, P2 = kernel_P1_P2(x, y, z, 0.0, 0.1, 0.3, 1e-9, M)          # steady part subtracted
        assert np.max(np.abs(P1)) < 1e-6 and np.max(np.abs(P2)) < 1e-6


# ------------------------------------------------------------------ spanwise integration
E, CH, TL = 0.15, 0.2, np.tan(np.radians(30))


@pytest.fixture(scope="module")
def panel():
    c1 = np.array([0, -E, 0.0])
    c4 = np.array([2 * E * TL, E, 0.0])
    return AeroMesh(corners=np.array([[c1, c1 + [CH, 0, 0], c4 + [CH, 0, 0], c4]]), strip=np.array([0]),
                    row=np.array([0]))


def _brute(panel, P, M, kd, n=600):
    x, yb, zb = P - panel.point_l[0]
    g, w = np.polynomial.legendre.leggauss(n)
    eta, w = E * g, E * w
    P1, P2 = kernel_P1_P2(np.full(n, x), np.full(n, yb), np.full(n, zb), np.zeros(n), eta, np.full(n, TL), kd, M,
                          "desmarais")
    r2 = (yb - eta) ** 2 + zb**2
    return CH / (8 * np.pi) * np.sum(w * (P1 / r2 + P2 / r2**2))


POINTS = {"planar downstream": [0.8, 0.45, 0.0], "planar upstream": [-0.5, -0.6, 0.0],
          "nonplanar near": [0.4, 0.1, 0.12], "nonplanar far": [1.0, 0.5, 0.4]}


@pytest.mark.parametrize("M,kd", [(0.0, 2.0), (0.678, 2.0), (0.5, 8.0)])
@pytest.mark.parametrize("name", list(POINTS))
def test_parabolic_and_quartic_against_brute_force_quadrature(panel, M, kd, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = np.array([POINTS[name]])
        ref = _brute(panel, P[0], M, kd)
        q = dlm_increment(panel, panel, M, kd, "quartic", recv_points=P)[0, 0]
        p = dlm_increment(panel, panel, M, kd, "parabolic", recv_points=P)[0, 0]
    assert abs(q - ref) / abs(ref) < 1e-3
    assert abs(p - ref) / abs(ref) < 3e-2


def test_same_strip_finite_part_and_panel_subdivision():
    """Receiving point at the centre of its own strip (3/4 chord; planar Hadamard finite part).
    Reference: the sending doublet line subdivided into N = 243 narrow panels (same chord, same line);
    with the SAME kernel approximation (Desmarais) both integrations converge monotonically to it.
    Odd N keeps the receiving point at the centre of a sub-strip, as in real meshes."""
    E_, CH_, TL_ = 0.15, 0.2, np.tan(np.radians(30))
    P = np.array([[E_ * TL_ + 0.75 * CH_, 0.0, 0.0]])

    def sub(N, method):
        tot = 0.0
        ys = np.linspace(-E_, E_, N + 1)
        for a_, b_ in zip(ys[:-1], ys[1:]):
            c1 = np.array([(a_ + E_) * TL_, a_, 0.0])
            c4 = np.array([(b_ + E_) * TL_, b_, 0.0])
            s_ = AeroMesh(corners=np.array([[c1, c1 + [CH_, 0, 0], c4 + [CH_, 0, 0], c4]]), strip=np.array([0]),
                          row=np.array([0]))
            tot += dlm_increment(s_, s_, 0.5, 3.0, method, recv_points=P, integral_approx="desmarais")[0, 0]
        return tot
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sub(243, "quartic")
        for method, final in (("parabolic", 5e-3), ("quartic", 2e-3)):
            errs = [abs(sub(N, method) - ref) / abs(ref) for N in (1, 3, 9, 27, 81)]
            assert all(errs[i + 1] < errs[i] for i in range(4)), (method, errs)
            assert errs[-1] < final


# ------------------------------------------------------------------ AIC properties
def test_low_frequency_limit_is_continuous_and_linear_in_k():
    m = agard_mesh(6, 12)
    for M in (0.0, 0.499, 0.678):
        v = assemble_aic(m, M, 0.0, B_REF, symmetry="symmetric").A
        d = [np.abs(assemble_aic(m, M, k, B_REF, symmetry="symmetric").A - v).max() / np.abs(v).max()
             for k in (1e-7, 1e-5, 1e-3)]
        assert d[0] < 1e-6                                                 # V4 (1): k -> 0 equals VLM
        assert d[1] / d[0] == pytest.approx(100, rel=0.05) and d[2] / d[1] == pytest.approx(100, rel=0.1)


@pytest.mark.parametrize("M", [0.0, 0.499, 0.678])
def test_steady_kernel_equals_vlm_mach_dependence(M):
    """Independent Mach check: the DLM's own steady kernel (beta in R, u1) vs the VLM with
    Prandtl-Glauert stretching. Quartic: lift within 0.3 %; parabolic within 1.5 %."""
    m = agard_mesh(12, 24)
    mot = rigid_motion(m, pitch=1.0, x_axis=0.3)
    v = solve_motion(assemble_aic(m, M, 0.0, B_REF, symmetry="symmetric"), mot, m)["dcp"]
    for meth, tol in (("quartic", 3e-3), ("parabolic", 1.5e-2)):
        r = assemble_aic(m, M, 1e-9, B_REF, meth, steady="kernel", symmetry="symmetric")
        d = solve_motion(r, mot, m)["dcp"]
        assert abs((m.area * d).sum() - (m.area * v).sum()) / abs((m.area * v).sum()) < tol


def test_reduced_frequency_adapter_and_dimensional_scaling():
    """Only k/b_ref enters the kernel; scaling geometry and b_ref together leaves the
    dimensionless AIC unchanged (physical similarity)."""
    assert k_dimensional(0.2, B_REF) == pytest.approx(0.2 / B_REF)
    assert k_from_nastran(0.1, 2 * B_REF, B_REF) == pytest.approx(0.1)
    m = agard_mesh(4, 8)
    A0 = assemble_aic(m, 0.5, 0.3, B_REF, symmetry="symmetric").A
    A1 = assemble_aic(m.scaled(2.5), 0.5, 0.3, 2.5 * B_REF, symmetry="symmetric").A
    assert np.allclose(A0, A1, rtol=1e-11, atol=1e-13)
    A2 = assemble_aic(m, 0.5, 0.6, 2 * B_REF, symmetry="symmetric").A            # same k/b
    assert np.allclose(A0, A2, rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError):
        k_dimensional(-0.1, B_REF)


def test_invariance_under_translation_and_roll():
    """Rigid translation, and a rigid roll of the whole planar wing about the x-axis (the flow
    problem is identical; exercises the dihedral / non-zero gamma code paths)."""
    m = rectangular_wing(2.0, 1.0, 4, 8)
    A0 = assemble_aic(m, 0.5, 0.4, 0.5, "quartic").A
    At = assemble_aic(m.transformed(np.eye(3), np.array([3.0, -1.0, 0.7])), 0.5, 0.4, 0.5, "quartic").A
    assert np.allclose(At, A0, rtol=1e-10, atol=1e-13)
    ph = np.radians(30)
    R = np.array([[1, 0, 0], [0, np.cos(ph), -np.sin(ph)], [0, np.sin(ph), np.cos(ph)]])
    for meth in ("parabolic", "quartic"):
        A0 = assemble_aic(m, 0.5, 0.4, 0.5, meth).A
        Ar = assemble_aic(m.transformed(R, np.zeros(3)), 0.5, 0.4, 0.5, meth).A
        assert np.allclose(Ar, A0, rtol=1e-9, atol=1e-12)


def test_harmonic_convention_and_aerodynamic_damping_of_plunge():
    """e^{+i omega t}: plunge lift lags; mean work done by the air on a plunging wing is
    negative (positive aerodynamic damping), for every k and M."""
    m = agard_mesh(8, 16)
    for M in (0.0, 0.678):
        for k in (0.05, 0.2, 1.0):
            r = assemble_aic(m, M, k, B_REF, symmetry="symmetric")
            F = (m.area * solve_motion(r, rigid_motion(m, plunge=1.0), m)["dcp"]).sum()     # Fz/q per unit h
            assert F.imag < 0                       # force in phase with -velocity (i omega h)


def test_conditioning_reported_and_reasonable():
    for nc, ns in ((8, 16), (16, 32)):
        r = assemble_aic(agard_mesh(nc, ns), 0.678, 0.5, B_REF, symmetry="symmetric")
        assert 1.0 < r.condition_number < 1e4
