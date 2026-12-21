"""Conforming DLM panel mesh of resolved lifting surfaces (M9.3; docs/aero_geometry.md §3).

Topology. Each surface is a structured grid of (n_span + 1) x (n_chord + 1) nodes. Station rows are shared by the two
adjacent segments: the row is computed once, so the corners of neighbouring panels are bitwise identical across segment
boundaries. Ordering: surfaces in declaration order; inside a surface, span (root -> tip) outer, chord (LE -> TE) inner.
This is the ordering of aero3d.mesh.trapezoidal_wing (panel index = j n_chord + i).

Node position in a segment at span fraction s (station a -> b), chord node i:
    le(s) = le_a + s (le_b - le_a),   c(s) = c_a + s (c_b - c_a)
    x_i(s) = le(s) + f_i c(s)                       if f_i is identical at both stations (AGARD arithmetic, bitwise)
    x_i(s) = le(s) + (1 - s) f_ia c_a + s f_ib c_b   otherwise (straight line between the station points)
End rows (s = 0, 1) are the station rows le + f c themselves.

Panel corners follow aero3d.mesh: 1 = inner LE, 2 = inner TE, 3 = outer TE, 4 = outer LE. All derived solver quantities
(P1, P3 of the 1/4-chord doublet line, 1/4- and 3/4-chord points, normal, area, chord, span width) are taken from the
frozen ``agard_flutter.aero3d.mesh.AeroMesh`` (no reimplementation).

Stable panel keys "<surface>/<segment>/j<strip in segment>/i<row>" identify panels independently of global indices.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .aerogeom import Geometry, Surface, spacing

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from agard_flutter.aero3d.mesh import AeroMesh  # noqa: E402

ADJ_ORDER = ("upstream", "downstream", "inboard", "outboard")


@dataclass
class PanelMesh:
    nodes: np.ndarray              # (N, 3) m, aerodynamic frame
    node_surface: np.ndarray       # (N,)
    node_j: np.ndarray             # (N,) spanwise node row within the surface
    node_i: np.ndarray             # (N,) chordwise node index
    panel_nodes: np.ndarray        # (n, 4) node indices, corner order 1-4
    surface_index: np.ndarray      # (n,)
    segment_index: np.ndarray      # (n,) index into segment_keys
    strip: np.ndarray              # (n,) spanwise strip within the surface
    row: np.ndarray                # (n,) chordwise row (0 = LE)
    region: np.ndarray             # (n,) -1 fixed, else index into control_keys
    panel_key: np.ndarray          # (n,) str
    adjacency: np.ndarray          # (n, 4) [upstream, downstream, inboard, outboard], -1 = boundary
    surface_ids: list
    segment_keys: list             # "<surface>/<segment>"
    control_keys: list             # "<surface>/<control>"
    surfaces: list = field(default_factory=list)       # resolved Surface objects (for metadata / hinge geometry)
    station_rows: dict = field(default_factory=dict)   # surface id -> list of node rows j of the stations
    hinges: dict = field(default_factory=dict)         # control key -> {"nodes": node idx along the hinge, ...}
    control_overlaps: list = field(default_factory=list)  # (control key kept, control key rejected, panel index)

    @property
    def n(self) -> int:
        return len(self.panel_nodes)

    @property
    def corners(self) -> np.ndarray:
        return self.nodes[self.panel_nodes]

    def to_aeromesh(self, label: str = "") -> AeroMesh:
        """Frozen-solver container (strips offset per surface; n_chord / n_span only for a single surface)."""
        off, strip = 0, self.strip.copy()
        for k in range(len(self.surface_ids)):
            m = self.surface_index == k
            strip[m] += off
            off += int(self.strip[m].max()) + 1 if m.any() else 0
        single = len(self.surface_ids) == 1
        nc = int(self.row.max()) + 1 if single else -1
        ns = int(self.strip.max()) + 1 if single else -1
        return AeroMesh(corners=self.corners, strip=strip, row=self.row.copy(), n_chord=nc, n_span=ns, label=label)

    def control_mask(self, key: str) -> np.ndarray:
        return self.region == self.control_keys.index(key)


def _row(le, cv, F):
    return le[None, :] + F[:, None] * cv[None, :]


def surface_grid(s: Surface) -> tuple[np.ndarray, list, list]:
    """Node grid (J+1, n_chord+1, 3), station rows, and per-strip (segment index, local strip)."""
    Fs = [s.chord_fractions(st) for st in s.stations]
    rows = [_row(s.stations[0].le, s.stations[0].chord_vec, Fs[0])]
    station_rows, strip_seg = [0], []
    for q, g in enumerate(s.segments):
        A, B = s.stations[g.i0], s.stations[g.i1]
        Fa, Fb = Fs[g.i0], Fs[g.i1]
        same = Fa == Fb
        t = spacing(g.n_span, g.span_spacing)
        for j in range(1, g.n_span + 1):
            if j == g.n_span:
                rows.append(_row(B.le, B.chord_vec, Fb))
            else:
                sj = t[j]
                le = A.le + sj * (B.le - A.le)
                cv = A.chord_vec + sj * (B.chord_vec - A.chord_vec)
                r = _row(le, cv, Fa)
                if not same.all():
                    alt = le[None, :] + ((1.0 - sj) * Fa)[:, None] * A.chord_vec[None, :] + (sj * Fb)[:, None] * B.chord_vec[None, :]
                    r = np.where(same[:, None], r, alt)
                rows.append(r)
        for j in range(g.n_span):
            strip_seg.append((q, j))
        station_rows.append(len(rows) - 1)
    return np.array(rows), station_rows, strip_seg


def build(geo: Geometry) -> PanelMesh:
    """Mesh every resolved surface of ``geo`` (fatal geometry diagnostics must have been handled by the caller)."""
    nodes, nsurf, nj, ni = [], [], [], []
    pn, sidx, gidx, strip, row, region, keys, adj = [], [], [], [], [], [], [], []
    seg_keys, ctl_keys, st_rows, hinges, overlaps = [], [], {}, {}, []
    n_off, p_off = 0, 0
    for k, s in enumerate(geo.surfaces):
        G, srows, strip_seg = surface_grid(s)
        J, I = G.shape[0] - 1, G.shape[1] - 1
        nodes.append(G.reshape(-1, 3))
        jj, ii = np.meshgrid(np.arange(J + 1), np.arange(I + 1), indexing="ij")
        nsurf.append(np.full(G.shape[0] * G.shape[1], k))
        nj.append(jj.ravel())
        ni.append(ii.ravel())
        st_rows[s.id] = srows
        g0 = len(seg_keys)
        seg_keys += [f"{s.id}/{g.id}" for g in s.segments]

        def nid(j, i, I=I, n_off=n_off):
            return n_off + j * (I + 1) + i

        reg = -np.ones(J * I, int)
        brow = s.break_rows()
        for c in s.control_surfaces:
            key = f"{s.id}/{c.id}"
            ci = len(ctl_keys)
            ctl_keys.append(key)
            j0, j1 = srows[c.st0], srows[c.st1]
            h = brow[c.hinge_break]
            for j in range(j0, j1):
                for i in range(h, I):
                    p = j * I + i
                    if reg[p] >= 0:
                        overlaps.append((ctl_keys[reg[p]], key, p_off + p))
                    else:
                        reg[p] = ci
            hinges[key] = {"nodes": [nid(j, h) for j in range(j0, j1 + 1)], "row": h, "surface": s.id, "control": c}
        for j in range(J):
            q, jl = strip_seg[j]
            for i in range(I):
                p = j * I + i
                pn.append([nid(j, i), nid(j, i + 1), nid(j + 1, i + 1), nid(j + 1, i)])
                sidx.append(k)
                gidx.append(g0 + q)
                strip.append(j)
                row.append(i)
                region.append(reg[p])
                keys.append(f"{s.id}/{s.segments[q].id}/j{jl}/i{i}")
                adj.append([p_off + p - 1 if i > 0 else -1, p_off + p + 1 if i < I - 1 else -1,
                            p_off + p - I if j > 0 else -1, p_off + p + I if j < J - 1 else -1])
        n_off += G.shape[0] * G.shape[1]
        p_off += J * I
    return PanelMesh(nodes=np.concatenate(nodes) if nodes else np.zeros((0, 3)),
                     node_surface=np.concatenate(nsurf) if nsurf else np.zeros(0, int),
                     node_j=np.concatenate(nj) if nj else np.zeros(0, int), node_i=np.concatenate(ni) if ni else np.zeros(0, int),
                     panel_nodes=np.array(pn, dtype=np.int64).reshape(-1, 4), surface_index=np.array(sidx, np.int64),
                     segment_index=np.array(gidx, np.int64), strip=np.array(strip, np.int64), row=np.array(row, np.int64),
                     region=np.array(region, np.int64), panel_key=np.array(keys, dtype=str),
                     adjacency=np.array(adj, dtype=np.int64).reshape(-1, 4), surface_ids=[s.id for s in geo.surfaces],
                     segment_keys=seg_keys, control_keys=ctl_keys, surfaces=list(geo.surfaces), station_rows=st_rows,
                     hinges=hinges, control_overlaps=overlaps)


def transformed(pm: PanelMesh, R, t) -> PanelMesh:
    """Rigidly moved copy x' = R x + t (invariance tests). Only PROPER rotations are accepted: a reflection (det R = -1)
    would invert the panel orientation and is never treated as a rotation (preregistration N4)."""
    R = np.asarray(R, float)
    if R.shape != (3, 3) or np.abs(R.T @ R - np.eye(3)).max() > 1e-12:
        raise ValueError("IMPROPER_ROTATION: R is not orthonormal")
    if np.linalg.det(R) < 0:
        raise ValueError("IMPROPER_ROTATION: det R = -1 (reflection); a reflection is not a rotation")
    import dataclasses
    return dataclasses.replace(pm, nodes=pm.nodes @ R.T + np.asarray(t, float))
