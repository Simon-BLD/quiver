"""Independent (non-CalculiX) consistent-mass integration and shape-function slopes for the M3 meshes.

Purpose: check CalculiX's mass and its unit-modal-mass normalisation without using CalculiX matrices.

* Shell (S8R geometry): translational mass of the mid-surface, M_ab = int rho t N_a N_b dA, t = sum N_c t_c (nodal
  thickness), 8-node serendipity N, 3 x 3 Gauss. Rotary inertia rho t^3/12 is neglected (t/c <= 4 %), so
  phi^T M phi computed here is expected slightly BELOW CalculiX's exact 1 kg (documented tolerance 1 %).
* Solid (C3D20R geometry): M_ab = int rho N_a N_b dV, 20-node serendipity N. quadrature='reduced' (2 x 2 x 2) is the
  rule CalculiX uses for the C3D20R mass (verified in M3: phi^T M phi = 1 to 1e-6 at every mesh level) and is the
  normalisation check; quadrature='full' (3 x 3 x 3) is the 'exact' mass of the quadratic element, whose difference
  (<= 0.42 % at the coarsest AGARD mesh, <= 0.012 % at r >= 2) is a discretisation property of reduced integration.
* Slopes: dw/dx, dw/dy at a node = average over adjacent 8-node quads of sum_a dN_a/dx w_a (shells: mid-surface w;
  solids: (top + bottom)/2, which carries the full 8-node pattern). No finite differences.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

G3 = (np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]), np.array([5 / 9, 8 / 9, 5 / 9]))
Q8_NAT = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]], float)
H20_NAT = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                    [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1], [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
                    [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)


def q8(xi, eta):
    """8-node serendipity shape functions and derivatives d/dxi, d/deta (CalculiX S8R node order)."""
    N = np.zeros(8)
    dN = np.zeros((8, 2))
    for a, (xa, ya) in enumerate(Q8_NAT):
        if xa != 0 and ya != 0:
            N[a] = 0.25 * (1 + xa * xi) * (1 + ya * eta) * (xa * xi + ya * eta - 1)
            dN[a, 0] = 0.25 * xa * (1 + ya * eta) * (2 * xa * xi + ya * eta)
            dN[a, 1] = 0.25 * ya * (1 + xa * xi) * (xa * xi + 2 * ya * eta)
        elif xa == 0:
            N[a] = 0.5 * (1 - xi * xi) * (1 + ya * eta)
            dN[a, 0] = -xi * (1 + ya * eta)
            dN[a, 1] = 0.5 * ya * (1 - xi * xi)
        else:
            N[a] = 0.5 * (1 + xa * xi) * (1 - eta * eta)
            dN[a, 0] = 0.5 * xa * (1 - eta * eta)
            dN[a, 1] = -eta * (1 + xa * xi)
    return N, dN


def h20(xi, eta, ze):
    """20-node serendipity shape functions (CalculiX C3D20 node order) and natural derivatives."""
    N = np.zeros(20)
    dN = np.zeros((20, 3))
    for a, (xa, ya, za) in enumerate(H20_NAT):
        if xa != 0 and ya != 0 and za != 0:
            f = (1 + xa * xi) * (1 + ya * eta) * (1 + za * ze)
            g = xa * xi + ya * eta + za * ze - 2
            N[a] = 0.125 * f * g
            dN[a, 0] = 0.125 * xa * (1 + ya * eta) * (1 + za * ze) * (g + (1 + xa * xi))
            dN[a, 1] = 0.125 * ya * (1 + xa * xi) * (1 + za * ze) * (g + (1 + ya * eta))
            dN[a, 2] = 0.125 * za * (1 + xa * xi) * (1 + ya * eta) * (g + (1 + za * ze))
        else:
            p = [(xi, xa), (eta, ya), (ze, za)]
            zero = [k for k in range(3) if p[k][1] == 0][0]
            o = [k for k in range(3) if k != zero]
            q = 1 - p[zero][0] ** 2
            l1 = 1 + p[o[0]][1] * p[o[0]][0]
            l2 = 1 + p[o[1]][1] * p[o[1]][0]
            N[a] = 0.25 * q * l1 * l2
            dN[a, zero] = 0.25 * (-2 * p[zero][0]) * l1 * l2
            dN[a, o[0]] = 0.25 * q * p[o[0]][1] * l2
            dN[a, o[1]] = 0.25 * q * l1 * p[o[1]][1]
    return N, dN


def mass_matrix(mesh, rho, quadrature: str = "full"):
    """Scalar consistent mass matrix (n_nodes x n_nodes, sparse) such that the translational mass of a field u is
    u_x^T M u_x + u_y^T M u_y + u_z^T M u_z. Node indexing = position in mesh.node_ids."""
    idx = {int(n): k for k, n in enumerate(mesh.node_ids)}
    rows, cols, vals = [], [], []
    g, w = G3
    rho_e = np.broadcast_to(np.asarray(rho, float), (len(mesh.elements),))   # scalar or per-element density (M3b)
    for ie, e in enumerate(mesh.elements):
        rho = rho_e[ie]
        ii = np.array([idx[int(v)] for v in e])
        P = mesh.nodes[ii]
        Me = np.zeros((len(ii), len(ii)))
        if mesh.kind == "S8R":
            t = mesh.thickness[ii]
            for a, wa in zip(g, w):
                for b, wb in zip(g, w):
                    N, dN = q8(a, b)
                    J = dN.T @ P[:, :2]
                    Me += rho * (N @ t) * np.outer(N, N) * abs(np.linalg.det(J)) * wa * wb
        else:
            gs, ws = (g, w) if quadrature == "full" else (np.array([-1, 1]) / np.sqrt(3), np.array([1.0, 1.0]))
            for a, wa in zip(gs, ws):
                for b, wb in zip(gs, ws):
                    for c, wc in zip(gs, ws):
                        N, dN = h20(a, b, c)
                        J = dN.T @ P
                        Me += rho * np.outer(N, N) * abs(np.linalg.det(J)) * wa * wb * wc
        rows.append(np.repeat(ii, len(ii)))
        cols.append(np.tile(ii, len(ii)))
        vals.append(Me.ravel())
    n = len(mesh.node_ids)
    return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()


def modal_masses(M, U: np.ndarray) -> np.ndarray:
    """phi^T M phi per mode; U (n_modes, n_nodes, 3) in mesh node order."""
    return np.array([sum(U[m, :, c] @ (M @ U[m, :, c]) for c in range(3)) for m in range(U.shape[0])])


def cross_orthogonality(M, U: np.ndarray) -> np.ndarray:
    nm = U.shape[0]
    return np.array([[sum(U[i, :, c] @ (M @ U[j, :, c]) for c in range(3)) for j in range(nm)] for i in range(nm)])


def quad_layer_elements(mesh):
    """8-node planform quads: shells -> their elements; solids -> bottom-face quads of the bottom element layer,
    with matching top-face quads (returned as (bottom, top) node-id arrays)."""
    if mesh.kind == "S8R":
        return mesh.elements, None
    E = mesh.elements
    nz = mesh.meta["nz"]
    ne_layer = len(E) // nz
    bot = E[:ne_layer][:, [0, 1, 2, 3, 8, 9, 10, 11]]
    top = E[-ne_layer:][:, [4, 5, 6, 7, 12, 13, 14, 15]]
    return bot, top


def nodal_slopes(mesh, w_nodes: np.ndarray, at_nodes: np.ndarray):
    """(dw/dx, dw/dy) at node ids ``at_nodes`` for a nodal field w (indexed by mesh node position); for solids
    w is evaluated as (w_bottom + w_top)/2 on the planform quads."""
    idx = {int(n): k for k, n in enumerate(mesh.node_ids)}
    bot, top = quad_layer_elements(mesh)
    acc = {int(n): [] for n in at_nodes}
    for q, e in enumerate(bot):
        ii = np.array([idx[int(v)] for v in e])
        wv = w_nodes[ii] if top is None else 0.5 * (w_nodes[ii] + w_nodes[np.array([idx[int(v)] for v in top[q]])])
        P = mesh.nodes[ii][:, :2]
        for a, nid in enumerate(e):
            if int(nid) not in acc:
                continue
            N, dN = q8(*Q8_NAT[a])
            J = dN.T @ P
            dxy = np.linalg.solve(J, dN.T)          # (2, 8): dN/dx, dN/dy
            acc[int(nid)].append(dxy @ wv)
    out = np.array([np.mean(acc[int(n)], axis=0) for n in at_nodes])
    return out[:, 0], out[:, 1]
