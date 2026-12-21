"""M12.1 / OI-70 Model B: analytical fixtures for the two C3D20R slope algorithms and the basis / work algebra.

Algorithms under test (existing code, unchanged):
  historical  structure.fe_mass.nodal_slopes: gradient of (w_bottom + w_top)/2 on the planform 8-node quads (M3 export,
              the basis the Delta c_p table was built with)
  generic     aerocase.femesh.surface_gradient on the hex20 faces in z = 0 (M9.2 importer, the run basis)
Facts pinned here (docs/m12_1_oi70_B_preregistration.md section 2):
  * both reproduce a quadratic planform field exactly (8-node serendipity faces, mid-side nodes used);
  * they agree when w is odd in z (pinch-free) and differ by exactly the gradient of the pinch
    p = (w_b + w_t)/2 - w_mid otherwise (w even in z);
  * negative controls: wrong node order, missing mid-side nodes (4-node face), reversed face orientation, wrong frame
    (sweep rotation), wrong slope factor, wrong modal sign, wrong normalisation, invalid modal mixing, wrong coupling.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aerocase import femesh  # noqa: E402
from agard_flutter.postproc import pressure as PR  # noqa: E402
from agard_flutter.postproc import work as WK  # noqa: E402
from agard_flutter.structure.fe_mass import H20_NAT, Q8_NAT, h20, nodal_slopes, q8  # noqa: E402
from agard_flutter.structure.geometry import Planform, solid_mesh  # noqa: E402

TOL = 1e-10


def f_xy(x, y):
    return 0.3 + 1.7 * x - 0.9 * y + 2.1 * x * x - 1.3 * x * y + 0.8 * y * y


def grad_f(x, y):
    return np.stack([1.7 + 4.2 * x - 1.3 * y, -0.9 - 1.3 * x + 1.6 * y])


@pytest.fixture(scope="module")
def solid():
    """Small C3D20R AGARD mesh (10 x 10 x 2 elements), CalculiX node order, mid-plane z = 0."""
    m = solid_mesh(Planform(), 1, 2)
    z0 = m.node_ids[m.nodes[:, 2] == 0.0]
    faces = femesh.faces_on_node_set("hex20", m.elements, z0)
    pos = {int(n): k for k, n in enumerate(m.node_ids)}
    J = m.joint_nodes
    xy = m.nodes[[pos[int(n)] for n in J]][:, :2]
    return m, faces, J, xy


def historical(m, w):
    return np.stack(nodal_slopes(m, w, m.meta["joint_bottom"]))


def generic(m, faces, J, w, coords=None):
    X = m.nodes if coords is None else coords
    G, nrm = femesh.surface_gradient(m.node_ids, X, faces, w[:, None], J)
    return G[:, :2, 0].T, nrm


# ----------------------------------------------------------------------------------------------- element layout
def test_c3d20r_node_order_and_midside_positions(solid):
    m, faces, _, _ = solid
    pos = {int(n): k for k, n in enumerate(m.node_ids)}
    X = m.nodes[np.vectorize(pos.get)(m.elements)]
    assert np.all(X[:, 0:4, 2].max(1) < X[:, 4:8, 2].min(1))                      # 1-4 bottom, 5-8 top
    for a, b, c in [(0, 1, 8), (1, 2, 9), (2, 3, 10), (3, 0, 11), (4, 5, 12), (5, 6, 13), (6, 7, 14), (7, 4, 15)]:
        assert np.abs(X[:, c, :2] - 0.5 * (X[:, a, :2] + X[:, b, :2])).max() < 1e-12
    for a, c in [(0, 16), (1, 17), (2, 18), (3, 19)]:
        assert np.array_equal(X[:, c, :2], X[:, a, :2])                             # vertical mid-side nodes
    for g in ([-0.77, -0.77, -0.77], [0.0, 0.0, 0.0], [0.77, -0.77, 0.77]):
        _, dN = h20(*g)
        assert np.all(np.linalg.det(np.einsum("na,enb->eab", dN, X)) > 0)          # positive Jacobian
    assert len(faces) == 100                                                          # one z = 0 face per column
    assert list(femesh.HEX20_FACES[0]) == [0, 1, 2, 3, 8, 9, 10, 11]


def test_serendipity_shape_functions_partition_and_interpolate():
    for xi, eta in [(0.1, -0.3), (-0.7, 0.5)]:
        N, dN = q8(xi, eta)
        assert abs(N.sum() - 1) < 1e-14 and np.abs(dN.sum(0)).max() < 1e-14
        assert abs(N @ Q8_NAT[:, 0] ** 2 - xi * xi) < 1e-14                         # quadratic reproduction
    N, _ = h20(0.2, -0.4, 0.6)
    assert abs(N.sum() - 1) < 1e-14 and abs(N @ (H20_NAT[:, 0] * H20_NAT[:, 2]) - 0.2 * 0.6) < 1e-14


# ----------------------------------------------------------------------------------------------- reproduction
def test_both_algorithms_reproduce_a_quadratic_planform_field(solid):
    m, faces, J, xy = solid
    w = f_xy(m.nodes[:, 0], m.nodes[:, 1])                                           # independent of z
    exact = grad_f(xy[:, 0], xy[:, 1])
    h = historical(m, w)
    g, nrm = generic(m, faces, J, w)
    sc = np.abs(exact).max()
    assert np.abs(h - exact).max() / sc < TOL
    assert np.abs(g - exact).max() / sc < TOL
    assert np.allclose(np.abs(nrm[:, 2]), 1.0)


def test_algorithms_agree_when_w_is_odd_in_z(solid):
    """w = f(x, y) + c(x, y) z: (w_b + w_t)/2 = w_mid, so no pinch and no difference."""
    m, faces, J, xy = solid
    x, y, z = m.nodes.T
    w = f_xy(x, y) + (0.4 + 3.0 * x) * z
    h, (g, _) = historical(m, w), generic(m, faces, J, w)
    assert np.abs(h - g).max() / np.abs(g).max() < TOL


def test_difference_is_exactly_the_gradient_of_the_pinch(solid):
    """w = f(x, y) + q(x, y) z^2: historical - generic = grad of p = (w_b + w_t)/2 - w_mid (= q (t/2)^2 here)."""
    m, faces, J, xy = solid
    x, y, z = m.nodes.T
    q = 50.0 + 120.0 * x
    w = f_xy(x, y) + q * z * z
    h, (g, _) = historical(m, w), generic(m, faces, J, w)
    p = np.zeros_like(w)
    mid = np.flatnonzero(z == 0.0)
    cols = {}
    for k, key in enumerate(map(tuple, np.round(m.nodes[:, :2], 12))):
        cols.setdefault(key, []).append(k)
    for k in mid:
        c = cols[tuple(np.round(m.nodes[k, :2], 12))]
        p[k] = 0.5 * (w[c[int(np.argmin(z[c]))]] + w[c[int(np.argmax(z[c]))]]) - w[k]
    gp, _ = generic(m, faces, J, p)
    assert np.abs(h - g).max() > 1e-6 * np.abs(g).max()                               # a real difference
    assert np.abs((h - g) - gp).max() / np.abs(g).max() < TOL                          # ... and exactly the pinch


# ----------------------------------------------------------------------------------------------- negative controls
def _single_face():
    """Swept parallelogram 8-node face (affine map, mid-side nodes at the edge midpoints): the serendipity
    interpolation reproduces any quadratic field in x, y exactly there."""
    P = np.array([[0, 0, 0], [1.2, 0.1, 0], [1.9, 1.0, 0], [0.7, 0.9, 0]], float)
    mids = 0.5 * (P + np.roll(P, -1, axis=0))
    X = np.vstack([P, mids])
    ids = np.arange(1, 9)
    return ids, X


def test_wrong_node_order_breaks_the_gradient():
    ids, X = _single_face()
    w = f_xy(X[:, 0], X[:, 1])[:, None]
    good, _ = femesh.surface_gradient(ids, X, ids[None, :], w, ids)
    assert np.abs(good[:, :2, 0] - grad_f(X[:, 0], X[:, 1]).T).max() < 1e-10
    bad_face = ids[[0, 1, 2, 3, 5, 4, 6, 7]][None, :]                                  # two mid-side nodes swapped
    bad, _ = femesh.surface_gradient(ids, X, bad_face, w, ids)
    assert np.abs(bad[:, :2, 0] - grad_f(X[:, 0], X[:, 1]).T).max() > 1e-2


def test_missing_midside_nodes_linear_face_is_not_exact():
    """Treating the quadratic face as a 4-node bilinear face (mid-side nodes dropped) misses the quadratic field."""
    ids, X = _single_face()
    w = f_xy(X[:, 0], X[:, 1])
    P = X[:4, :2]
    nat = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    errs = []
    for a in range(4):
        xi, eta = nat[a]
        dN = 0.25 * np.array([[-(1 - eta), -(1 - xi)], [(1 - eta), -(1 + xi)], [(1 + eta), (1 + xi)], [-(1 + eta), (1 - xi)]])
        Jm = dN.T @ P
        g = np.linalg.solve(Jm, dN.T @ w[:4])
        errs.append(np.abs(g - grad_f(*P[a])).max())
    assert max(errs) > 1e-1


def test_reversed_face_orientation_flips_the_normal_not_the_gradient():
    ids, X = _single_face()
    w = f_xy(X[:, 0], X[:, 1])[:, None]
    rev = ids[[0, 3, 2, 1, 7, 6, 5, 4]][None, :]
    g1, n1 = femesh.surface_gradient(ids, X, ids[None, :], w, ids)
    g2, n2 = femesh.surface_gradient(ids, X, rev, w, ids)
    assert np.abs(g1 - g2).max() < 1e-12
    assert np.all(n1[:, 2] > 0) and np.all(n2[:, 2] < 0)                               # detectable by the normal sign


def test_wrong_frame_sweep_rotation_must_rotate_the_gradient():
    ids, X = _single_face()
    lam = np.deg2rad(45.0)
    Rz = np.array([[np.cos(lam), -np.sin(lam), 0], [np.sin(lam), np.cos(lam), 0], [0, 0, 1]])
    Xr = X @ Rz.T                                                                     # coordinates in a swept frame
    w = f_xy(X[:, 0], X[:, 1])[:, None]                                               # field defined in the base frame
    gr, _ = femesh.surface_gradient(ids, Xr, ids[None, :], w, ids)
    exact = grad_f(X[:, 0], X[:, 1]).T
    assert np.abs(gr[:, :2, 0] - exact).max() > 1e-1                                  # frame mix-up detected
    back = gr[:, :, 0] @ Rz                                                           # grad_base = Rz^T grad_swept
    assert np.abs(back[:, :2] - exact).max() < 1e-10


def _basis(n=20, m=4, seed=3):
    r = np.random.default_rng(seed)
    return r.normal(size=(3 * n, m))


def test_g2_rejects_wrong_slope_factor_and_accepts_only_sign_changes():
    Phi = _basis()
    n = Phi.shape[0] // 3
    S = np.array([1, -1, 1, -1])
    ok = PR.basis_sign_map(Phi * S, Phi)
    assert ok["ok"] and ok["signs"] == S.tolist()
    for fac in (1 + 1e-3, np.pi / 180, 2.0):
        bad = Phi.copy()
        bad[n:] *= fac
        assert not PR.basis_sign_map(bad, Phi)["ok"]
    sw = Phi.copy()
    sw[n:2 * n], sw[2 * n:] = Phi[2 * n:], Phi[n:2 * n]                               # dw/dx <-> dw/dy
    assert not PR.basis_sign_map(sw, Phi)["ok"]
    assert not PR.basis_sign_map(Phi[:, [1, 0, 2, 3]], Phi)["ok"]                      # mode order


def test_modal_mass_normalisation_and_invalid_mixing_are_detected():
    r = np.random.default_rng(5)
    A = r.normal(size=(6, 6))
    M = A @ A.T + 6 * np.eye(6)
    Kd = np.diag([1.0, 4.0, 9.0])
    L = np.linalg.cholesky(M)
    Phi = np.linalg.solve(L.T, np.linalg.qr(r.normal(size=(6, 3)))[0])               # Phi^T M Phi = I
    K = M @ Phi @ Kd @ Phi.T @ M                                                      # Phi^T K Phi = Kd
    assert np.allclose(Phi.T @ M @ Phi, np.eye(3)) and np.allclose(Phi.T @ K @ Phi, Kd)
    assert not np.allclose((2 * Phi).T @ M @ (2 * Phi), np.eye(3))                    # wrong normalisation
    c, s = np.cos(0.3), np.sin(0.3)
    T = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])                                  # orthonormal mixing of modes 1, 2
    P2 = Phi @ T
    assert np.allclose(P2.T @ M @ P2, np.eye(3))                                      # mass alone cannot reject it
    assert np.abs(P2.T @ K @ P2 - np.diag(np.diag(P2.T @ K @ P2))).max() > 1e-2       # distinct omega: K not diagonal
    Kdeg = M @ Phi @ np.diag([4.0, 4.0, 9.0]) @ Phi.T @ M                             # degenerate pair: mixing is legal
    assert np.allclose(P2.T @ Kdeg @ P2, np.diag([4.0, 4.0, 9.0]))


def test_weak_inplane_mode_needs_own_scale_and_absolute_measures():
    """A mode with w ~ 1e-11 m (in-plane): per-mode relative residuals are noise-dominated, absolute ones are tiny."""
    r = np.random.default_rng(7)
    Phi = r.normal(size=(30, 3))
    Phi[:, 2] *= 1e-11
    noisy = Phi.copy()
    noisy[:, 2] = 1e-11 * r.normal(size=30)                                           # independent noise, same size
    g2 = PR.basis_sign_map(noisy, Phi)
    assert not g2["ok"] and g2["residual_rel"][2] > 0.1                                # own scale: O(1)
    assert np.abs(noisy[:, 2] - Phi[:, 2]).max() / np.abs(Phi[:, :2]).max() < 1e-9      # global scale: negligible


def test_normalwash_is_linear_in_the_slopes_and_blind_to_zero_columns():
    r = np.random.default_rng(11)
    n, npan, kb = 10, 25, 0.37
    Hj, Hx = r.normal(size=(npan, 3 * n)), r.normal(size=(npan, 3 * n))
    con = np.zeros(n, bool)
    con[2:5] = True
    for blk in (1, 2):                                                                # slope columns of constrained joints
        Hj[:, blk * n:(blk + 1) * n][:, con] = 0
        Hx[:, blk * n:(blk + 1) * n][:, con] = 0
    Phi = r.normal(size=(3 * n, 2))
    W = lambda P: -(Hx + 1j * kb * Hj) @ P                                           # noqa: E731
    d = np.zeros_like(Phi)
    d[n:2 * n][con] = 0.03                                                            # root-joint slope change only
    assert np.abs(W(Phi + d) - W(Phi)).max() == 0.0
    d2 = np.zeros_like(Phi)
    d2[n:2 * n][~con] = 1e-3
    assert np.allclose(W(Phi + d2) - W(Phi), W(d2))                                   # linear
    assert np.abs(W(d2)).max() > 0


def test_work_is_invariant_under_a_consistent_basis_change_and_detects_wrong_coupling():
    r = np.random.default_rng(13)
    npan, n = 40, 3
    H = r.normal(size=(npan, n))
    an = r.uniform(0.5, 1.5, npan)
    D = r.normal(size=(npan, n)) + 1j * r.normal(size=(npan, n))
    xi = r.normal(size=n) + 1j * r.normal(size=n)
    q = 1234.0
    Q = WK.table_gaf(H, an, D, np.ones(n))
    W0 = WK.generalised_work(q, Q, xi)
    assert abs(W0 - WK.panel_work(q, an, H @ xi, D @ xi).sum()) < 1e-9 * abs(W0)
    S = np.array([1.0, -1.0, -1.0])                                                   # Phi' = Phi S, xi' = S xi
    QS = WK.table_gaf(H * S, an, D * S, np.ones(n))
    assert np.allclose(QS, S[:, None] * Q * S[None, :])
    assert abs(WK.generalised_work(q, QS, S * xi) - W0) < 1e-12 * abs(W0)
    Qbad = Q.copy()
    Qbad[0, 1] *= 1.01                                                                # corrupted coupling term
    assert abs(WK.generalised_work(q, Qbad, xi) - WK.panel_work(q, an, H @ xi, D @ xi).sum()) > 1e-6 * abs(W0)
    Qwrong = WK.table_gaf(H, an, D, S)                                                # sign map applied to D only
    assert abs(WK.generalised_work(q, Qwrong, xi) - W0) > 1e-6 * abs(W0)
