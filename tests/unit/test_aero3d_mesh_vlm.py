"""M4-A/B: aerodynamic mesh and steady VLM (roadmap V3, tests T1-T5)."""
import numpy as np
import pytest

from agard_flutter.aero3d.aic import assemble_aic
from agard_flutter.aero3d.lifting_line import lifting_line_CLalpha
from agard_flutter.aero3d.loads import rigid_motion, solve_motion
from agard_flutter.aero3d.mesh import AeroMesh, full_span, trapezoidal_wing
from agard_flutter.aero3d.planforms import agard_mesh, load_agard_planform, rectangular_wing
from agard_flutter.aero3d.vlm import horseshoe_velocities, vlm_influence


def CLalpha(mesh, mach=0.0, symmetry="symmetric", a=1e-3):
    r = assemble_aic(mesh, mach, 0.0, 1.0, symmetry=symmetry)
    dcp = solve_motion(r, rigid_motion(mesh, pitch=a), mesh)["dcp"].real
    return float((mesh.area * dcp).sum() / mesh.area.sum() / a)


def datcom(A, sweep_half, mach=0.0):
    """USAF DATCOM wing lift-curve slope, Etkin & Reid (1996) p. 322, Fig. B.1,2 (kappa = 1)."""
    b = np.sqrt(1 - mach**2)
    return 2 * np.pi * A / (2 + np.sqrt(A**2 * b**2 * (1 + np.tan(sweep_half) ** 2 / b**2) + 4))


# ------------------------------------------------------------------ mesh
def test_reference_points_normals_areas():
    m = trapezoidal_wing(root_le=(0, 0, 0), root_chord=2.0, tip_le=(1.0, 3.0, 0), tip_chord=1.0, n_chord=4, n_span=3)
    rep = m.check()
    assert rep["total_area_m2"] == pytest.approx(0.5 * (2 + 1) * 3, rel=1e-14)
    assert np.allclose(m.normal, [0, 0, 1])
    # 1/4, 1/2, 3/4 points lie on the mean chord at the right fractions
    assert np.allclose(m.point_k - m.point_l, 0.25 * m.mean_chord_vector)
    assert np.allclose(m.point_j - m.point_l, 0.50 * m.mean_chord_vector)
    assert np.allclose(m.P3[:, 1] - m.P1[:, 1], m.span_width)
    ax = m.local_axes
    assert np.allclose(np.einsum("nij,nkj->nik", ax, ax), np.eye(3)[None])           # orthonormal frames
    assert set(m.row) == {0, 1, 2, 3} and set(m.strip) == {0, 1, 2}


def test_checks_reject_bad_panels():
    m = rectangular_wing(1.0, 1.0, 2, 2)
    with pytest.raises(ValueError):                                         # flipped (right to left)
        AeroMesh(corners=m.corners[:, [3, 2, 1, 0]], strip=m.strip, row=m.row).check()
    c = m.corners.copy()
    c[0, 1, 1] += 0.01                                                      # non-streamwise side edge
    with pytest.raises(ValueError):
        AeroMesh(corners=c, strip=m.strip, row=m.row).check()
    c = m.corners.copy()
    c[0, 2, 2] += 0.01                                                      # warped
    with pytest.raises(ValueError):
        AeroMesh(corners=c, strip=m.strip, row=m.row).check()
    with pytest.raises(ValueError):
        trapezoidal_wing(root_le=(0, 1, 0), root_chord=1, tip_le=(0, 0, 0), tip_chord=1, n_chord=1, n_span=1)


def test_mirror_keeps_left_to_right_orientation():
    m = agard_mesh(4, 6)
    mm = m.mirror_xz()
    mm.check()
    assert np.allclose(mm.normal, [0, 0, 1]) and np.all(mm.P1[:, 1] < mm.P3[:, 1])
    assert np.allclose(np.sort(mm.area), np.sort(m.area))


def test_agard_planform_from_register():
    p = load_agard_planform()
    assert p["sweep_c4_deg_computed"] == pytest.approx(p["sweep_c4_deg_register"], abs=1e-4)
    assert p["half_area_m2"] == pytest.approx(p["register_area_m2"], rel=1e-5)
    for nc, ns in ((8, 16), (16, 32), (24, 48)):
        m = agard_mesh(nc, ns)
        rep = m.check()
        assert rep["total_area_m2"] == pytest.approx(p["half_area_m2"], rel=1e-12)
        assert rep["planar_z"] and rep["aspect_ratio_ok"]
        assert m.n == nc * ns and np.min(m.corners[:, :, 1]) == 0.0


# ------------------------------------------------------------------ VLM
def test_biot_savart_infinite_line_limit():
    """A very long bound segment approaches an infinite line: |v| = 1/(2 pi d)."""
    A, B = np.array([[0, -1e4, 0.0]]), np.array([[0, 1e4, 0.0]])
    v = horseshoe_velocities(np.array([[0.0, 0.0, 0.5]]), A, B, trailing=False)[0, 0]
    assert np.linalg.norm(v) == pytest.approx(1 / (2 * np.pi * 0.5), rel=1e-8)


def test_T1_T4_positive_incidence_gives_positive_lift_everywhere():
    m = agard_mesh(8, 16)
    r = assemble_aic(m, 0.0, 0.0, 1.0, symmetry="symmetric")
    mot = rigid_motion(m, pitch=np.radians(1.0), x_axis=0.2)
    out = solve_motion(r, mot, m)
    assert np.allclose(out["w"], np.radians(1.0))                           # downwash = +alpha (V3-T4)
    assert np.all(out["dcp"].real > 0)                                      # V3-T1: every box lifts up
    assert np.all(out["force_over_q"][..., 2].real > 0)


def test_T5_symmetry_plane_equals_full_span():
    m = rectangular_wing(3.0, 1.0, 6, 18)
    assert CLalpha(m) == pytest.approx(CLalpha(full_span(m), symmetry="none"), rel=1e-13)
    r_a = assemble_aic(m, 0.3, 0.0, 1.0, symmetry="antisymmetric")
    roll = solve_motion(r_a, rigid_motion(m, pitch=1e-3), m)["dcp"].real            # antisymmetric incidence
    fs = full_span(m)
    r_f = assemble_aic(fs, 0.3, 0.0, 1.0)
    sgn = np.where(fs.point_j[:, 1] > 0, 1.0, -1.0)
    roll_f = solve_motion(r_f, rigid_motion(fs, pitch=1e-3).__class__(h=0 * sgn, theta=-1e-3 * sgn), fs)["dcp"].real
    assert np.allclose(roll, roll_f[fs.point_j[:, 1] > 0], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("AR", [8, 16, 32])
def test_converges_to_lifting_line_as_1_over_AR(AR):
    """Lifting-line (independent Glauert solver) is an O(1/AR) theory: AR * relative difference
    to the VLM stays bounded (observed 0.36-0.38) and both tend to 2 pi."""
    vlm = CLalpha(rectangular_wing(AR / 2, 1.0, 6, int(6 * AR)))
    ll = lifting_line_CLalpha(AR, lambda y: np.ones_like(y))["CLalpha"]
    assert 0.25 < AR * (ll - vlm) / ll < 0.45


def test_lifting_line_reference_itself():
    """Elliptic wing: C_L alpha = 2 pi AR / (AR + 2), span efficiency 1 (textbook closed form)."""
    span, c0 = 8.0, 1.0
    r = lifting_line_CLalpha(span, lambda y: c0 * np.sqrt(np.clip(1 - (2 * y / span) ** 2, 0, None)), n_terms=80)
    assert r["CLalpha"] == pytest.approx(2 * np.pi * r["AR"] / (r["AR"] + 2), rel=2e-4)
    assert r["e_span"] == pytest.approx(1.0, abs=1e-6)


def test_T2_mesh_convergence_agard_richardson():
    """Uniform 8x16 -> 16x32 (historical baseline) -> 32x64: observed order ~1 (tip and swept-root
    singularities); the finest mesh is within 0.5 % of the Richardson extrapolation (V3-T2)."""
    vals = [CLalpha(agard_mesh(nc, ns)) for nc, ns in ((8, 16), (16, 32), (32, 64))]
    d1, d2 = vals[0] - vals[1], vals[1] - vals[2]
    p = np.log2(d1 / d2)                                                 # observed order
    assert 0.8 < p < 1.3
    ext = vals[2] - d2 / (2**p - 1)
    assert abs(vals[2] - ext) / ext < 0.005                              # V3-T2: Richardson error < 0.5 %
    pf = load_agard_planform()
    sweep_half = np.arctan((pf["tip_le_x_m"] + 0.5 * pf["tip_chord_m"] - 0.5 * pf["root_chord_m"]) / pf["semispan_m"])
    assert ext == pytest.approx(datcom(pf["aspect_ratio_full_wing"], sweep_half), rel=0.03)    # DATCOM trend


@pytest.mark.parametrize("mach", [0.3, 0.5, 0.678])
def test_T3_prandtl_glauert_high_AR(mach):
    m = rectangular_wing(20.0, 1.0, 4, 80)
    ratio = CLalpha(m, mach) / CLalpha(m, 0.0)
    assert ratio == pytest.approx(datcom(40, 0, mach) / datcom(40, 0), rel=0.01)    # trend within 1 %
    assert ratio < 1 / np.sqrt(1 - mach**2)                                         # finite AR: below 2D 1/beta


@pytest.mark.parametrize("A,sweep_le,taper,mach", [(6, 0.0, 0.5, 0.0), (4, 30.0, 0.5, 0.0), (6, 45.0, 0.3, 0.5)])
def test_swept_tapered_against_datcom(A, sweep_le, taper, mach):
    """Published semi-empirical DATCOM formula (lifting-surface based): trend reference, tolerance 4 %."""
    semispan = 1.0                                        # full span 2, half area 2/A
    S_half = semispan ** 2 * 2 / A
    cr = 2 * S_half / (semispan * (1 + taper))
    ct = taper * cr
    tle = semispan * np.tan(np.radians(sweep_le))
    m = trapezoidal_wing(root_le=(0, 0, 0), root_chord=cr, tip_le=(tle, semispan, 0), tip_chord=ct, n_chord=10,
                         n_span=30)
    sweep_half = np.arctan((tle + 0.5 * ct - 0.5 * cr) / semispan)
    assert CLalpha(m, mach) == pytest.approx(datcom(A, sweep_half, mach), rel=0.04)


def test_vlm_matrix_dimensionless_scaling_and_translation():
    m = agard_mesh(6, 12)
    A0 = vlm_influence(m, m, 0.5)
    assert np.allclose(vlm_influence(m.scaled(3.7), m.scaled(3.7), 0.5), A0, rtol=1e-12, atol=1e-14)
    t = m.transformed(np.eye(3), np.array([5.0, -2.0, 1.0]))
    assert np.allclose(vlm_influence(t, t, 0.5), A0, rtol=1e-12, atol=1e-14)
