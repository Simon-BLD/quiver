"""M5: modal import, interpolation operators, normalwash, GAF identities."""
import hashlib

import numpy as np
import pytest

from agard_flutter.aero3d.aic import assemble_aic
from agard_flutter.aero3d.loads import PanelMotion, solve_motion
from agard_flutter.aero3d.planforms import agard_mesh, load_agard_planform
from agard_flutter.coupling.gaf import AICCache, gaf_at, modal_normalwash
from agard_flutter.coupling.grid_spline import GridSpline
from agard_flutter.coupling.ips import InfinitePlateSpline
from agard_flutter.coupling.modal import DATASET, load_weakened3, mode_metrics
from agard_flutter.coupling.operators import build_operators
from agard_flutter.reference_cases import ROOT


@pytest.fixture(scope="module")
def pf():
    return load_agard_planform()


@pytest.fixture(scope="module")
def ms():
    return load_weakened3((1, 2, 3, 4, 5, 6))


@pytest.fixture(scope="module")
def mesh():
    return agard_mesh(8, 16)


def inside_points(pf, n=60, seed=1):
    """Random points strictly inside the planform (no extrapolation)."""
    rng = np.random.default_rng(seed)
    eta, f = rng.uniform(0.02, 0.98, n), rng.uniform(0.02, 0.98, n)
    c = pf["root_chord_m"] + eta * (pf["tip_chord_m"] - pf["root_chord_m"])
    return np.column_stack([eta * pf["tip_le_x_m"] + f * c, eta * pf["semispan_m"]])


# ------------------------------------------------------------------ modal data
def test_frozen_dataset_unchanged():
    lines = (DATASET / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for ln in lines:
        h, name = ln.split(maxsplit=1)
        assert hashlib.sha256((ROOT / name.lstrip("*")).read_bytes()).hexdigest() == h, name


def test_modal_import_conventions_and_frequency_sets(ms):
    assert ms.w.shape == (121, 6) and np.all(np.diff(ms.freq_hz) > 0)              # ascending FE order
    assert np.all(ms.w[ms.constrained] == 0) and set(np.where(ms.constrained)[0] + 1) == set(range(3, 10))
    hy = load_weakened3((1, 2, 3, 4, 5), "hybrid_measured_1to4")
    assert "HYBRID" in hy.freq_label and hy.freq_class[0].startswith("EXP") and hy.freq_class[4].startswith("CAL")
    assert hy.freq_hz[4] == ms.freq_hz[4] and hy.freq_hz[0] != ms.freq_hz[0]
    assert np.array_equal(hy.w, ms.w[:, :5])                                         # same shapes
    with pytest.raises(ValueError):
        load_weakened3(frequency_set="measured")                                     # no unlabelled mix


def test_mode_identification_independent_of_frequency(ms):
    m = {r["mode"]: r for r in mode_metrics(ms)}
    assert m[1]["span_sign_changes"] == 0 and m[1]["tip_chordwise_sign_changes"] == 0         # 1st bending
    assert m[2]["tip_chordwise_sign_changes"] == 1 and m[4]["tip_chordwise_sign_changes"] == 1  # torsion
    assert m[3]["span_sign_changes"] == 1 and m[3]["tip_chordwise_sign_changes"] == 0           # 2nd bending
    assert m[6]["inplane_over_outofplane_rms"] > 100 and all(m[i]["inplane_over_outofplane_rms"] < 1e-3 for i in range(1, 6))


def test_mass_normalisation_evidence_from_m1():
    import csv
    rows = list(csv.DictReader(open(ROOT / "data" / "processed" / "modal_normalisation_check.csv", encoding="utf-8")))
    g = [float(r["generalized_mass_lbs2in"]) for r in rows if r["table"] == "4" and r["hypothesis"] == "H1"
         and r["scheme"] == "L" and int(r["mode"]) <= 4]
    assert len(g) == 4 and all(0.94 <= x <= 1.06 for x in g)


# ------------------------------------------------------------------ interpolation
def test_ips_interpolates_data_and_reproduces_linear_fields(ms, pf):
    xs = np.column_stack([ms.x, ms.y])
    sp = InfinitePlateSpline(xs)
    assert np.allclose(sp.operator(xs), np.eye(121), atol=1e-9)
    P = inside_points(pf)
    for a, b, c in ((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0), (0.3, -1.7, 0.9)):           # translation, pitch, roll
        w = a + b * ms.x + c * ms.y
        assert np.allclose(sp.operator(P) @ w, a + b * P[:, 0] + c * P[:, 1], atol=1e-11)
        assert np.allclose(sp.operator_dx(P) @ w, b, atol=1e-10)
        assert np.allclose(sp.operator_dy(P) @ w, c, atol=1e-10)
    assert np.allclose(sp.operator(P), InfinitePlateSpline(xs, scale=False).operator(P), atol=1e-8)   # scaling invariance


def test_ips_quadratic_convergence_with_structural_grid():
    """Non-polynomial-space field: interpolation error decreases ~O(h^2) as the structural grid is refined."""
    errs = []
    X, Y = np.meshgrid(np.linspace(0.113, 0.887, 9), np.linspace(0.137, 0.861, 9))     # off-grid
    P = np.column_stack([X.ravel(), Y.ravel()])
    def fld(p):
        return np.sin(2 * p[:, 0]) * np.cosh(p[:, 1])
    for n in (6, 11, 21):
        X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
        g = np.column_stack([X.ravel(), Y.ravel()])
        errs.append(np.abs(InfinitePlateSpline(g).operator(P) @ fld(g) - fld(P)).max())
    assert errs[0] > errs[1] > errs[2] and np.log2(errs[1] / errs[2]) > 1.5


def test_grid_spline_exact_for_separable_cubics(ms, pf):
    gs = GridSpline(ms.x, ms.y, pf)
    P = inside_points(pf)
    s = pf["semispan_m"]
    for fld, dfx in ((lambda x, y: 1 + 2 * x - 3 * y, lambda x, y: 2 + 0 * x), (lambda x, y: (y / s) ** 2, lambda x, y: 0 * x)):
        assert np.allclose(gs.operator(P) @ fld(ms.x, ms.y), fld(P[:, 0], P[:, 1]), atol=1e-10)
        assert np.allclose(gs.operator_dx(P) @ fld(ms.x, ms.y), dfx(P[:, 0], P[:, 1]), atol=1e-9)


def test_slope_reconstruction_against_independent_fe_rotations(ms, pf):
    """The FE rotations (tabulated dw/dx) are NOT used by the plain IPS: they are independent data.
    The slope-augmented IPS (baseline) uses them only at the free edges."""
    xs = np.column_stack([ms.x, ms.y])
    sel = ~ms.constrained

    def err(Gx, data):
        rec = Gx @ data
        return np.array([np.linalg.norm(rec[sel, i] - ms.dwdx[sel, i]) / np.linalg.norm(ms.dwdx[sel, i]) for i in range(4)])
    e_ips = err(InfinitePlateSpline(xs).operator_dx(xs), ms.w)
    from agard_flutter.coupling.operators import edge_augmentation
    pv, R = edge_augmentation(ms.x, ms.y, ms.constrained, pf)
    sp = InfinitePlateSpline(np.vstack([xs, pv]))
    e_rot = err(sp.operator_dx(xs) @ R, np.vstack([ms.w, ms.dwdx, ms.dwdy]))
    assert np.all(e_ips < 0.25) and np.all(e_rot < 0.12)
    assert np.all(e_rot[2:] < e_ips[2:])                                   # improvement where it matters


# ------------------------------------------------------------------ operators, virtual work
@pytest.mark.parametrize("method", ["ips", "ips_rot", "grid"])
def test_virtual_work_identity_and_rigid_fields(mesh, ms, pf, method):
    ops = build_operators(mesh, ms.x, ms.y, method, pf, constrained=ms.constrained)
    rng = np.random.default_rng(5)
    F_l = rng.normal(size=(mesh.n, 3)) + 1j * rng.normal(size=(mesh.n, 3))
    dws = rng.normal(size=(ops.H_l.shape[1], 3))
    assert np.allclose((ops.H_l @ dws).T @ F_l, dws.T @ ops.structural_forces(F_l), rtol=1e-12, atol=1e-12)
    # rigid plunge + pitch about x = 0.4 + roll: exact h and theta at the panels
    a, b, c = 0.01, -0.3, 0.2
    w = a + b * (ms.x - 0.4) + c * ms.y
    data = np.concatenate([w, b * np.ones(121), c * np.ones(121)]) if ops.extended else w
    mot = ops.motion(data)
    assert np.allclose(mot.h, a + b * (mesh.point_j[:, 0] - 0.4) + c * mesh.point_j[:, 1], atol=1e-11)
    assert np.allclose(mot.theta, b, atol=1e-10)


# ------------------------------------------------------------------ normalwash
def test_normalwash_of_analytic_fields(mesh, ms, pf):
    """Analytic bending (y/s)^2, pitch about the 43.15 deg EA line, and their sum, given at the joints
    (with exact slopes for the extended operator) vs the analytic normalwash at the 3/4-chord points."""
    s, b = pf["semispan_m"], pf["b_ref_m"]
    tan_ea = np.tan(np.radians(43.15))

    def fields(x, y):
        bend = (y / s) ** 2
        pitch = -(x - 0.25 - y * tan_ea)
        return bend, pitch, np.zeros_like(x), -np.ones_like(x), 2 * y / s**2, tan_ea * np.ones_like(x)
    ops = build_operators(mesh, ms.x, ms.y, "ips_rot", pf, constrained=ms.constrained)
    bj, pj, *_ = fields(mesh.point_j[:, 0], mesh.point_j[:, 1])
    bs, ps, bdx, pdx, bdy, pdy = fields(ms.x, ms.y)
    for k in (0.0, 0.2, 1.0):
        for data, h_ex, th_ex in ((np.concatenate([bs, bdx, bdy]), bj, np.zeros_like(bj)),
                                  (np.concatenate([ps, pdx, pdy]), pj, -np.ones_like(pj)),
                                  (np.concatenate([bs + ps, bdx + pdx, bdy + pdy]), bj + pj, -np.ones_like(pj))):
            W = modal_normalwash(ops, data[:, None], k, b)[:, 0]
            W_ex = -(th_ex + 1j * k / b * h_ex)
            scale = 1.0 + k / b * np.abs(h_ex).max()          # unit pitch slope (1 rad/m per unit) + plunge term
            assert np.abs(W - W_ex).max() / scale < 3e-2
    # pitch alone is linear: exact
    W = modal_normalwash(ops, np.concatenate([ps, pdx, pdy])[:, None], 0.5, b)[:, 0]
    assert np.allclose(W, -(-1 + 0.5j / b * pj), atol=1e-10)


# ------------------------------------------------------------------ GAF identities
def test_gaf_equals_direct_discrete_virtual_work(mesh, ms, pf):
    ops = build_operators(mesh, ms.x, ms.y, "ips_rot", pf, constrained=ms.constrained)
    Phi = ops.structural_vector(ms)[:, :4]
    Q, d = gaf_at(mesh, ops, Phi, 0.678, 0.2, pf["b_ref_m"], details=True)
    Qloop = np.zeros((4, 4), complex)
    for i in range(4):
        hl = ops.H_l @ Phi[:, i]
        for j in range(4):
            Qloop[i, j] = sum(hl[p] * mesh.area[p] * d["DCP"][p, j] for p in range(mesh.n))
    assert np.allclose(Q, Qloop, rtol=1e-12, atol=1e-14)
    Fs = ops.structural_forces(d["F_l"])                                       # structural-side work
    assert np.allclose(Phi.T @ Fs, Q, rtol=1e-12, atol=1e-14)


def test_rigid_modes_reproduce_direct_aerodynamics(mesh, ms, pf):
    """Rigid plunge/pitch 'modes' through the coupling chain equal the direct M4 solution exactly."""
    ops = build_operators(mesh, ms.x, ms.y, "ips_rot", pf, constrained=ms.constrained)
    plunge = np.concatenate([np.ones(121), np.zeros(242)])
    pitch = np.concatenate([-(ms.x - 0.3), -np.ones(121), np.zeros(121)])
    Phi = np.column_stack([plunge, pitch])
    r = assemble_aic(mesh, 0.499, 0.3, pf["b_ref_m"], "quartic", symmetry="symmetric")
    Q = gaf_at(mesh, ops, Phi, 0.499, 0.3, pf["b_ref_m"])
    h = np.column_stack([np.ones(mesh.n), -(mesh.point_j[:, 0] - 0.3)])
    dcp = solve_motion(r, PanelMotion(h=h, theta=np.column_stack([np.zeros(mesh.n), -np.ones(mesh.n)])), mesh)["dcp"]
    hl = np.column_stack([np.ones(mesh.n), -(mesh.point_l[:, 0] - 0.3)])
    assert np.allclose(Q, hl.T @ (mesh.area[:, None] * dcp), rtol=1e-10, atol=1e-12)


def test_mode_scaling_invariance(mesh, ms, pf):
    """Phi -> Phi S gives Q -> S Q S; with M -> S^2 and K -> S^2 K the generalized eigenvalues of
    the flutter matrix (a physical quantity) are unchanged."""
    s = np.array([2.0, -0.5, 3.0, 0.7])
    ops = build_operators(mesh, ms.x, ms.y, "ips_rot", pf, constrained=ms.constrained)
    Q = gaf_at(mesh, ops, ops.structural_vector(ms)[:, :4], 0.678, 0.2, pf["b_ref_m"])
    msS = load_weakened3((1, 2, 3, 4)).scaled(s)
    QS = gaf_at(mesh, ops, ops.structural_vector(msS), 0.678, 0.2, pf["b_ref_m"])
    S = np.diag(s)
    assert np.allclose(QS, S @ Q @ S, rtol=1e-12, atol=1e-12)
    from scipy.linalg import eigvals
    K = np.diag((2 * np.pi * ms.freq_hz[:4]) ** 2)
    q = 4000.0
    e1 = np.sort_complex(eigvals(K - q * Q, np.eye(4)))
    e2 = np.sort_complex(eigvals(S @ K @ S - q * QS, S @ S))
    assert np.allclose(e1, e2, rtol=1e-10)


def test_low_frequency_limit(mesh, ms, pf):
    ops = build_operators(mesh, ms.x, ms.y, "ips_rot", pf, constrained=ms.constrained)
    Phi = ops.structural_vector(ms)[:, :4]
    cache = AICCache()
    Q0 = gaf_at(mesh, ops, Phi, 0.678, 0.0, pf["b_ref_m"], cache=cache)
    assert np.abs(Q0.imag).max() < 1e-14 * np.abs(Q0).max() + 1e-300
    d = [np.abs(gaf_at(mesh, ops, Phi, 0.678, k, pf["b_ref_m"], cache=cache) - Q0).max() for k in (1e-6, 1e-4)]
    assert d[0] / np.abs(Q0).max() < 1e-5 and d[1] / d[0] == pytest.approx(100, rel=0.05)    # linear in k
