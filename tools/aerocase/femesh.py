"""Generic element utilities for modal import (M9.2; docs/modal_import.md §5): consistent mass and surface gradients.

Supported element families (node order = CalculiX/Abaqus deck order):
  quad8  8-node serendipity surface element (S8, S8R, M3D8, CPS8): translational consistent mass
         M_ab = int rho t N_a N_b dA (t = sum N_c t_c with nodal thickness, or the section thickness), 3 x 3 Gauss,
         dA = |x_xi x x_eta| dxi deta (curved surfaces allowed). Rotary inertia rho t^3/12 is NOT included: for shells
         the result is a check (phi^T M phi slightly below the solver's 1 kg), never a normalisation source.
  hex20  20-node serendipity solid (C3D20, C3D20R): M_ab = int rho N_a N_b dV, 'full' 3 x 3 x 3 or 'reduced' 2 x 2 x 2
         Gauss (the rule CalculiX uses for the C3D20R mass, M3). Solids carry translational DOFs only: complete mass.
Other families are reported as unsupported (no guess).

Surface gradient of a nodal scalar f on a set of 8-node faces (shell elements, or hex20 faces whose 8 nodes all lie in
a selected node set): at face node a (natural coordinates s_a),
    T = dN(s_a)^T X   (2 x 3 covariant tangent vectors),   grad_s f = T^T (T T^T)^-1 dN(s_a)^T f   (3-vector),
averaged over the faces sharing the node (the M3 'nodal_slopes' rule, generalised to non-planar faces and arbitrary
frames). Exact for fields that are quadratic on the face. Unit normals n = T1 x T2 / |T1 x T2| are returned with it.
The shape functions are those of the verified M3 module (agard_flutter.structure.fe_mass.q8 / h20; generic, read-only use).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from agard_flutter.structure.fe_mass import H20_NAT, Q8_NAT, h20, q8  # noqa: E402

G3 = (np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]), np.array([5 / 9, 8 / 9, 5 / 9]))
G2 = (np.array([-1.0, 1.0]) / np.sqrt(3.0), np.array([1.0, 1.0]))
#: hex20 faces as 8-node quads in q8 order (deck positions, 0-based)
HEX20_FACES = ([0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15], [0, 1, 5, 4, 8, 17, 12, 16],
               [1, 2, 6, 5, 9, 18, 13, 17], [2, 3, 7, 6, 10, 19, 14, 18], [3, 0, 4, 7, 11, 16, 15, 19])
SUPPORTED = ("quad8", "hex20")


class MeshError(ValueError):
    pass


def _index(node_ids):
    return {int(n): k for k, n in enumerate(np.asarray(node_ids).tolist())}


def mass_matrix(node_ids, coords, family, conn, rho_e, thickness_nodal=None, thickness_e=None, quadrature="reduced"):
    """Scalar consistent mass (n x n, sparse; index = position in node_ids): the translational mass of a field u is
    sum_c u_c^T M u_c. rho_e: (ne,) density [kg/m^3]; shells need thickness_nodal (n,) or thickness_e (ne,) [m]."""
    if family not in SUPPORTED:
        raise MeshError(f"consistent mass not implemented for element family {family!r} (supported: {SUPPORTED})")
    idx = _index(node_ids)
    ii = np.vectorize(idx.__getitem__)(conn)                     # (ne, k)
    P = np.asarray(coords, float)[ii]                            # (ne, k, 3)
    ne, k = ii.shape
    Me = np.zeros((ne, k, k))
    rho_e = np.broadcast_to(np.asarray(rho_e, float), (ne,))
    if family == "quad8":
        if thickness_nodal is None and thickness_e is None:
            raise MeshError("shell mass needs a nodal or section thickness")
        tn = None if thickness_nodal is None else np.asarray(thickness_nodal, float)[ii]
        g, w = G3
        for a, wa in zip(g, w):
            for b, wb in zip(g, w):
                N, dN = q8(a, b)
                T = np.einsum("kd,ekx->edx", dN, P)
                dA = np.linalg.norm(np.cross(T[:, 0], T[:, 1]), axis=1)
                t = tn @ N if tn is not None else np.broadcast_to(np.asarray(thickness_e, float), (ne,))
                Me += (rho_e * t * dA * wa * wb)[:, None, None] * np.outer(N, N)[None]
    else:
        g, w = G3 if quadrature == "full" else G2
        for a, wa in zip(g, w):
            for b, wb in zip(g, w):
                for c, wc in zip(g, w):
                    N, dN = h20(a, b, c)
                    J = np.einsum("kd,ekx->edx", dN, P)
                    dV = np.abs(np.linalg.det(J))
                    Me += (rho_e * dV * wa * wb * wc)[:, None, None] * np.outer(N, N)[None]
    n = len(node_ids)
    return coo_matrix((Me.ravel(), (np.repeat(ii, k, axis=1).ravel(), np.tile(ii, (1, k)).ravel())), shape=(n, n)).tocsr()


def modal_mass_matrix(M, U) -> np.ndarray:
    """Phi^T M Phi for U (n, 3, m) in node_ids order (translational)."""
    return sum(U[:, c, :].T @ (M @ U[:, c, :]) for c in range(3))


def faces_on_node_set(family, conn, node_set) -> np.ndarray:
    """8-node faces (deck order -> q8 order) whose nodes all belong to node_set: shells -> the elements themselves;
    hex20 -> element faces (shared faces once)."""
    s = set(int(v) for v in np.asarray(node_set).tolist())
    if family == "quad8":
        F = np.asarray(conn)
    elif family == "hex20":
        F = np.concatenate([np.asarray(conn)[:, f] for f in HEX20_FACES])
    else:
        raise MeshError(f"surface faces not implemented for element family {family!r}")
    keep = np.array([all(int(v) in s for v in row) for row in F])
    F = F[keep] if len(F) else F
    _, first = np.unique(np.sort(F, axis=1), axis=0, return_index=True)
    return F[np.sort(first)]


def surface_gradient(node_ids, coords, faces, field, at_nodes):
    """Tangential gradient (n_at, 3, n_fields) of nodal scalar fields (n, n_fields) and unit normals (n_at, 3), averaged
    over the faces sharing each requested node. Raises MeshError for a node on no face."""
    idx = _index(node_ids)
    X = np.asarray(coords, float)
    F = np.atleast_2d(np.asarray(field, float).T).T                # (n, nf)
    acc = {int(n): [] for n in np.asarray(at_nodes).tolist()}
    nrm = {int(n): [] for n in acc}
    dNs = [q8(*Q8_NAT[a])[1] for a in range(8)]
    for face in np.asarray(faces):
        ii = np.array([idx[int(v)] for v in face])
        P = X[ii]
        for a, nid in enumerate(face.tolist()):
            if nid not in acc:
                continue
            T = dNs[a].T @ P                                       # (2, 3)
            G = T.T @ np.linalg.solve(T @ T.T, dNs[a].T @ F[ii])   # (3, nf)
            acc[nid].append(G)
            nv = np.cross(T[0], T[1])
            nrm[nid].append(nv / np.linalg.norm(nv))
    missing = [n for n, v in acc.items() if not v]
    if missing:
        raise MeshError(f"{len(missing)} requested nodes lie on no selected face (e.g. {missing[:5]}): the surface "
                        "gradient cannot be reconstructed there")
    grad = np.array([np.mean(acc[n], axis=0) for n in acc])
    normals = []
    for n in acc:
        v = np.array(nrm[n])
        v = v * np.sign(v @ v[0])[:, None]                          # consistent orientation before averaging
        m = v.mean(axis=0)
        normals.append(m / np.linalg.norm(m))
    return grad, np.array(normals)


__all__ = ["mass_matrix", "modal_mass_matrix", "faces_on_node_set", "surface_gradient", "HEX20_FACES", "H20_NAT",
           "MeshError", "SUPPORTED"]
