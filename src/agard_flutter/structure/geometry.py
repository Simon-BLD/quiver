"""AGARD 445.6 planform, NACA 65A004 thickness and structured FE meshes for CalculiX (M3).

Coordinates: x streamwise aft, y spanwise outboard, z up, origin at the root LE (project convention) [m].

Reference geometry: the 121 TM-100492 joints (`data/processed/agard4456_reference_fem_joints.csv`), an 11 x 11 grid
(joint id = 11 j + i + 1, i chordwise 0..10, j spanwise 0..10) whose chordwise lines are equispaced in local chord except
the 6th, which is skewed towards the elastic axis (TM-100492 p. 2). Refined meshes subdivide every joint cell
bilinearly into r x r cells, so all 121 joints are mesh nodes at every refinement level (MAC at identical points).

Thickness: t(x, y) = 2 z(x/c) c(y), z(x/c) the NACA 65A004 half-thickness (TM-100492 Table 1, monotone PCHIP through
the tabulated ordinates), x/c from the streamwise LE/TE lines through joints 1-111 and 11-121; t >= t_min (ASM: plate
and solid elements need a non-zero thickness at the LE/TE; default t_min = t at x/c = 0.005, the first tabulated station).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[3]
JOINTS = ROOT / "data" / "processed" / "agard4456_reference_fem_joints.csv"
AIRFOIL = ROOT / "data" / "raw" / "tm100492_table1_naca65a004.csv"


def load_joints() -> dict:
    with open(JOINTS, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    jid = np.array([int(r["joint"]) for r in rows])
    order = np.argsort(jid)
    x = np.array([float(r["x_m"]) for r in rows])[order]
    y = np.array([float(r["y_m"]) for r in rows])[order]
    con = np.array([r["root_constrained_in_ref_FEM"] == "yes" for r in rows])[order]
    return {"id": jid[order], "x": x.reshape(11, 11), "y": y.reshape(11, 11), "constrained": con.reshape(11, 11)}


class Airfoil:
    """NACA 65A004 half-thickness z(x/c) (fraction of chord)."""

    def __init__(self):
        a = np.loadtxt(AIRFOIL, delimiter=",", comments="#", skiprows=3)
        self.xc, self.zc = a[:, 0], a[:, 1]
        self._f = PchipInterpolator(self.xc, self.zc)

    def half_thickness(self, xc):
        return self._f(np.clip(xc, 0.0, 1.0))


@dataclass
class Planform:
    joints: dict = field(default_factory=load_joints)

    def __post_init__(self):
        J = self.joints
        self.s = float(J["y"][-1, 0])                       # semispan [m]
        self.le = (J["x"][0, 0], J["x"][-1, 0])             # x_LE at root, tip
        self.te = (J["x"][0, -1], J["x"][-1, -1])
        self.airfoil = Airfoil()

    def x_le(self, y):
        return self.le[0] + (self.le[1] - self.le[0]) * np.asarray(y) / self.s

    def chord(self, y):
        return (self.te[0] - self.le[0]) + ((self.te[1] - self.le[1]) - (self.te[0] - self.le[0])) * np.asarray(y) / self.s

    def xc(self, x, y):
        return (np.asarray(x) - self.x_le(y)) / self.chord(y)

    def thickness(self, x, y, t_min_xc: float = 0.005):
        """Full thickness t [m] with the cut-off t >= 2 z(t_min_xc) c(y)."""
        c = self.chord(y)
        t = 2 * self.airfoil.half_thickness(self.xc(x, y)) * c
        tmin = 2 * self.airfoil.half_thickness(t_min_xc) * c
        return np.maximum(t, tmin)


def planar_grid(pf: Planform, r: int, quadratic: bool = True):
    """Node coordinates of the (10 r q + 1)^2 parametric grid (q = 2 if quadratic) by bilinear interpolation inside
    each joint cell. Returns X, Y arrays (nI x nJ) indexed [I chordwise, J spanwise]."""
    q = 2 if quadratic else 1
    n = 10 * r * q
    X = np.zeros((n + 1, n + 1))
    Y = np.zeros((n + 1, n + 1))
    Jx, Jy = pf.joints["x"], pf.joints["y"]            # [j span, i chord]
    for I in range(n + 1):
        i, s = divmod(I, r * q)
        if i == 10:
            i, s = 9, r * q
        a = s / (r * q)
        for Jn in range(n + 1):
            j, t = divmod(Jn, r * q)
            if j == 10:
                j, t = 9, r * q
            b = t / (r * q)
            w = ((1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b)
            cx = (Jx[j, i], Jx[j, i + 1], Jx[j + 1, i + 1], Jx[j + 1, i])
            cy = (Jy[j, i], Jy[j, i + 1], Jy[j + 1, i + 1], Jy[j + 1, i])
            X[I, Jn] = sum(wk * v for wk, v in zip(w, cx))
            Y[I, Jn] = sum(wk * v for wk, v in zip(w, cy))
    return X, Y


@dataclass
class Mesh:
    """Quadratic FE mesh. nodes: (n, 3) [m]; node_ids 1-based; elements: (ne, 8) S8R or (ne, 20) C3D20R (node ids)."""

    kind: str                       # "S8R" or "C3D20R"
    node_ids: np.ndarray
    nodes: np.ndarray
    elements: np.ndarray
    thickness: np.ndarray | None    # nodal thickness (S8R) [m]
    joint_nodes: np.ndarray         # node id of each TM joint (121, ordered by joint id); mid-plane node for solids
    root_nodes: dict                # name -> node ids
    meta: dict = field(default_factory=dict)


def shell_mesh(pf: Planform, r: int, t_min_xc: float = 0.005, root_x: tuple[float, float] | None = None) -> Mesh:
    """S8R mesh, 10 r x 10 r elements. Root node sets: 'partial' = root-edge nodes with x in [x_joint3, x_joint9]
    (historical constraint incl. mid-side nodes strictly between, M1 §8), 'full' = whole root edge."""
    X, Y = planar_grid(pf, r, True)
    n = X.shape[0]
    nid = -np.ones((n, n), int)
    pts, ids = [], []
    k = 0
    for J in range(n):
        for I in range(n):
            if I % 2 == 1 and J % 2 == 1:
                continue                   # no centre node (serendipity)
            k += 1
            nid[I, J] = k
            pts.append((X[I, J], Y[I, J], 0.0))
    pts = np.array(pts)
    els = []
    for J in range(0, n - 1, 2):
        for I in range(0, n - 1, 2):
            els.append([nid[I, J], nid[I + 2, J], nid[I + 2, J + 2], nid[I, J + 2],
                        nid[I + 1, J], nid[I + 2, J + 1], nid[I + 1, J + 2], nid[I, J + 1]])
    t = pf.thickness(pts[:, 0], pts[:, 1], t_min_xc)
    step = 2 * r
    joint_nodes = np.array([nid[i * step, j * step] for j in range(11) for i in range(11)])
    x3, x9 = (pf.joints["x"][0, 2], pf.joints["x"][0, 8]) if root_x is None else root_x
    edge = [nid[I, 0] for I in range(n)]
    xe = X[:, 0]
    tol = 1e-9
    partial = [nid[I, 0] for I in range(n) if x3 - tol <= xe[I] <= x9 + tol]
    return Mesh("S8R", np.arange(1, k + 1), pts, np.array(els), t, joint_nodes,
                {"partial": np.array(partial), "full": np.array(edge)},
                {"r": r, "n_elements": len(els), "t_min_xc": t_min_xc})


def shell_mesh_linear(pf: Planform, r: int, t_min_xc: float = 0.005) -> Mesh:
    """4-node shell mesh (CalculiX S4/S4R) on the same corner nodes as shell_mesh (element-formulation probe, M3)."""
    X, Y = planar_grid(pf, r, False)
    n = X.shape[0]
    nid = np.arange(1, n * n + 1).reshape(n, n, order="F")        # nid[I, J], J-major numbering
    pts = np.array([(X[I, J], Y[I, J], 0.0) for J in range(n) for I in range(n)])
    els = [[nid[I, J], nid[I + 1, J], nid[I + 1, J + 1], nid[I, J + 1]] for J in range(n - 1) for I in range(n - 1)]
    t = pf.thickness(pts[:, 0], pts[:, 1], t_min_xc)
    joint_nodes = np.array([nid[i * r, j * r] for j in range(11) for i in range(11)])
    x3, x9 = pf.joints["x"][0, 2], pf.joints["x"][0, 8]
    partial = [nid[I, 0] for I in range(n) if x3 - 1e-9 <= X[I, 0] <= x9 + 1e-9]
    return Mesh("S4", np.arange(1, n * n + 1), pts, np.array(els), t, joint_nodes,
                {"partial": np.array(partial), "full": np.array([nid[I, 0] for I in range(n)])},
                {"r": r, "n_elements": len(els), "t_min_xc": t_min_xc})


def element_thickness(mesh: Mesh, pf: Planform, mode: str, t_min_xc: float = 0.005) -> np.ndarray:
    """Element-constant thickness (EAL-style property per element): 'centroid' = t at the element centroid
    (corner average of coordinates), 'corner_mean' = mean of the corner-node thicknesses."""
    idx = {int(n): k for k, n in enumerate(mesh.node_ids)}
    out = []
    for e in mesh.elements:
        c = np.array([idx[int(v)] for v in e[:4]])
        if mode == "centroid":
            xy = mesh.nodes[c].mean(axis=0)
            out.append(float(pf.thickness(xy[0], xy[1], t_min_xc)))
        elif mode == "corner_mean":
            out.append(float(mesh.thickness[c].mean()))
        else:
            raise ValueError(mode)
    return np.array(out)


def solid_mesh(pf: Planform, r: int, nz: int = 1, t_min_xc: float = 0.005) -> Mesh:
    """C3D20R mesh, 10 r x 10 r x nz elements; z = zeta t(x, y)/2, zeta in [-1, 1] (symmetric section).
    joint_nodes are the mid-plane nodes (zeta = 0); nz must be even for them to be element corner nodes, otherwise
    they are mid-edge nodes (still nodes). Root sets contain every node through the thickness."""
    X, Y = planar_grid(pf, r, True)
    n = X.shape[0]
    nk = 2 * nz + 1
    t = pf.thickness(X, Y, t_min_xc)
    nid = -np.ones((n, n, nk), int)
    pts = []
    k = 0
    for K in range(nk):
        for J in range(n):
            for I in range(n):
                odd = (I % 2) + (J % 2) + (K % 2)
                if odd >= 2:
                    continue                # serendipity hexahedron: no face/centre nodes
                k += 1
                nid[I, J, K] = k
                zeta = -1 + 2 * K / (nk - 1)
                pts.append((X[I, J], Y[I, J], 0.5 * zeta * t[I, J]))
    pts = np.array(pts)
    els = []
    for K in range(0, nk - 1, 2):
        for J in range(0, n - 1, 2):
            for I in range(0, n - 1, 2):
                c = lambda a, b, d: nid[I + a, J + b, K + d]  # noqa: E731
                els.append([c(0, 0, 0), c(2, 0, 0), c(2, 2, 0), c(0, 2, 0), c(0, 0, 2), c(2, 0, 2), c(2, 2, 2), c(0, 2, 2),
                            c(1, 0, 0), c(2, 1, 0), c(1, 2, 0), c(0, 1, 0), c(1, 0, 2), c(2, 1, 2), c(1, 2, 2), c(0, 1, 2),
                            c(0, 0, 1), c(2, 0, 1), c(2, 2, 1), c(0, 2, 1)])
    step = 2 * r
    kmid = nk // 2
    joint_nodes = np.array([nid[i * step, j * step, kmid] for j in range(11) for i in range(11)])
    x3, x9 = pf.joints["x"][0, 2], pf.joints["x"][0, 8]
    tol = 1e-9
    root_all = [nid[I, 0, K] for K in range(nk) for I in range(n) if nid[I, 0, K] > 0]
    partial = [nid[I, 0, K] for K in range(nk) for I in range(n) if nid[I, 0, K] > 0 and x3 - tol <= X[I, 0] <= x9 + tol]
    joint_bottom = np.array([nid[i * step, j * step, 0] for j in range(11) for i in range(11)])
    joint_top = np.array([nid[i * step, j * step, nk - 1] for j in range(11) for i in range(11)])
    return Mesh("C3D20R", np.arange(1, k + 1), pts, np.array(els), None, joint_nodes,
                {"partial": np.array(partial), "full": np.array(root_all)},
                {"r": r, "nz": nz, "n_elements": len(els), "t_min_xc": t_min_xc,
                 "joint_bottom": joint_bottom, "joint_top": joint_top})


def grain_vectors(angle_deg: float):
    """Material axis 1 (grain) at ``angle_deg`` from +y towards +x (sweep-back), axis 2 in-plane, axis 3 = +z."""
    a = np.radians(angle_deg)
    e1 = np.array([np.sin(a), np.cos(a), 0.0])
    e2 = np.array([np.cos(a), -np.sin(a), 0.0])
    if np.cross(e1, e2)[2] < 0:
        e2 = -e2
    return e1, e2
