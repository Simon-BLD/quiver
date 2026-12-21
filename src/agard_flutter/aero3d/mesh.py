"""Aerodynamic panel mesh for VLM/DLM (formulation §3.2; DLR report Sect. 2.1, Table 2.1, Fig. 2.1).

Panel corner numbering (viewed from above, x aft, y outboard/left-to-right, z up):

          4 o---------o 3        1 = inner leading corner,  2 = inner trailing corner
            |         |          3 = outer trailing corner, 4 = outer leading corner
    V -->   | l  k  j |          l = 1/4-chord, k = 1/2-chord, j = 3/4-chord (all at mid-span)
            |         |          P1 = 1/4-chord point of the inner edge (1-2)
          1 o---------o 2        P3 = 1/4-chord point of the outer edge (4-3)

Panels are defined "left to right" (inner edge at smaller y), giving an upward normal for a
horizontal surface. Every chordwise strip shares its spanwise edges (streamwise side edges).

Units: metres throughout. The aerodynamic mesh is independent of any structural mesh.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AeroMesh:
    """Panel mesh. ``corners`` has shape (n, 4, 3) in the order 1, 2, 3, 4 (see module doc).

    ``strip`` and ``row`` are the spanwise strip index and chordwise row index of each panel
    (row 0 at the leading edge). ``n_chord`` / ``n_span`` give the logical grid size when the
    mesh is structured (else -1).
    """

    corners: NDArray[np.float64]
    strip: NDArray[np.int64]
    row: NDArray[np.int64]
    n_chord: int = -1
    n_span: int = -1
    label: str = ""
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- basic properties
    @property
    def n(self) -> int:
        return self.corners.shape[0]

    @property
    def c1(self):
        return self.corners[:, 0]

    @property
    def c2(self):
        return self.corners[:, 1]

    @property
    def c3(self):
        return self.corners[:, 2]

    @property
    def c4(self):
        return self.corners[:, 3]

    @property
    def edge_inner(self):      # 1 -> 2 (chord of the inner edge)
        return self.c2 - self.c1

    @property
    def edge_outer(self):      # 4 -> 3 (chord of the outer edge)
        return self.c3 - self.c4

    @property
    def mean_chord_vector(self):
        return 0.5 * (self.edge_inner + self.edge_outer)

    @property
    def mean_span_vector(self):
        return 0.5 * ((self.c4 - self.c1) + (self.c3 - self.c2))

    @property
    def P1(self) -> NDArray[np.float64]:
        """1/4-chord point of the inner edge (inner end of the bound vortex / doublet line) [m]."""
        return self.c1 + 0.25 * self.edge_inner

    @property
    def P3(self) -> NDArray[np.float64]:
        """1/4-chord point of the outer edge (outer end of the bound vortex / doublet line) [m]."""
        return self.c4 + 0.25 * self.edge_outer

    def _chord_point(self, frac: float) -> NDArray[np.float64]:
        mid_le = 0.5 * (self.c1 + self.c4)
        return mid_le + frac * self.mean_chord_vector

    @property
    def point_l(self):
        """1/4-chord mid-span point (sending / load point) [m]."""
        return self._chord_point(0.25)

    @property
    def point_k(self):
        """1/2-chord mid-span point [m]."""
        return self._chord_point(0.50)

    @property
    def point_j(self):
        """3/4-chord mid-span point (receiving / downwash collocation point) [m]."""
        return self._chord_point(0.75)

    @property
    def normal(self) -> NDArray[np.float64]:
        """Unit normal from the diagonals (exact for planar quads), pointing up for left-to-right panels."""
        d = np.cross(self.c3 - self.c1, self.c4 - self.c2)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    @property
    def area(self) -> NDArray[np.float64]:
        """Panel area [m^2] (half the norm of the diagonal cross product; exact for planar quads)."""
        return 0.5 * np.linalg.norm(np.cross(self.c3 - self.c1, self.c4 - self.c2), axis=1)

    @property
    def chord(self) -> NDArray[np.float64]:
        """Mean streamwise panel chord [m] (x-length of the mean chord vector)."""
        return self.mean_chord_vector[:, 0]

    @property
    def span_width(self) -> NDArray[np.float64]:
        """Width of the doublet/vortex line measured in the y-z plane, 2e [m] (DLR Eq. 2.14)."""
        d = self.P3 - self.P1
        return np.hypot(d[:, 1], d[:, 2])

    @property
    def local_axes(self) -> NDArray[np.float64]:
        """(n, 3, 3) local orthonormal frames [x_hat, y_hat, n_hat]: x_hat streamwise chord
        direction projected on the panel, n_hat normal, y_hat = n_hat x x_hat."""
        n_hat = self.normal
        xc = self.mean_chord_vector
        xc = xc - np.sum(xc * n_hat, axis=1, keepdims=True) * n_hat
        x_hat = xc / np.linalg.norm(xc, axis=1, keepdims=True)
        y_hat = np.cross(n_hat, x_hat)
        return np.stack([x_hat, y_hat, n_hat], axis=1)

    # ---------------------------------------------------------------- checks
    def check(self, max_aspect: float = 4.0) -> dict:
        """Geometry checks. Returns a dict of findings; raises ValueError on fatal defects:
        non-positive area, inverted (downward) normal for horizontal panels, non-streamwise side
        edges, non-planar panels, chord <= 0."""
        rep = {}
        A = self.area
        if np.any(A <= 0) or np.any(~np.isfinite(A)):
            raise ValueError("degenerate panel(s): non-positive or non-finite area")
        if np.any(self.chord <= 0):
            raise ValueError("panel chord must be positive (corners 1->2 must point downstream)")
        nz = self.normal[:, 2]
        horiz = np.abs(nz) > 0.5
        if np.any(nz[horiz] < 0):
            raise ValueError("flipped panel(s): define panels left to right (inner edge first)")
        warp = np.abs(np.sum((self.c2 - self.c1) * self.normal, axis=1)) + np.abs(
            np.sum((self.c4 - self.c1) * self.normal, axis=1))
        rep["max_warp_m"] = float(warp.max())
        if warp.max() > 1e-9 * np.max(np.abs(self.corners)):
            raise ValueError("non-planar (warped) panel(s)")
        side_y = np.concatenate([self.edge_inner[:, 1], self.edge_outer[:, 1]])
        side_z = np.concatenate([self.edge_inner[:, 2], self.edge_outer[:, 2]])
        if np.max(np.abs(side_y)) > 1e-12 or np.max(np.abs(side_z)) > 1e-12:
            raise ValueError("panel side edges must be streamwise (parallel to x)")
        ar = self.span_width / self.chord
        rep["aspect_ratio_min"], rep["aspect_ratio_max"] = float(ar.min()), float(ar.max())
        rep["aspect_ratio_ok"] = bool(ar.max() <= max_aspect)
        rep["n_panels"] = self.n
        rep["total_area_m2"] = float(A.sum())
        rep["planar_z"] = bool(np.ptp(self.corners[:, :, 2]) < 1e-12)
        return rep

    # ---------------------------------------------------------------- transformations
    def mirror_xz(self) -> "AeroMesh":
        """Mirror image in the plane y = 0, re-ordered so that the image panels are again defined
        left to right (upward normals, P1 = inner = smaller y). Used for symmetry-plane models."""
        c = self.corners.copy()
        c[:, :, 1] *= -1.0
        # after mirroring, the old inner edge (1-2) lies at larger y: swap edges 1-2 <-> 4-3
        c = c[:, [3, 2, 1, 0], :]
        return AeroMesh(corners=c, strip=self.strip.copy(), row=self.row.copy(), n_chord=self.n_chord,
                        n_span=self.n_span, label=self.label + " (mirror)", meta=dict(self.meta))

    def transformed(self, R: NDArray, t: NDArray) -> "AeroMesh":
        """Rigidly rotated and translated copy: x' = R x + t (for invariance tests)."""
        c = self.corners @ np.asarray(R).T + np.asarray(t)
        return AeroMesh(corners=c, strip=self.strip, row=self.row, n_chord=self.n_chord, n_span=self.n_span,
                        label=self.label, meta=dict(self.meta))

    def scaled(self, s: float) -> "AeroMesh":
        return AeroMesh(corners=self.corners * s, strip=self.strip, row=self.row, n_chord=self.n_chord,
                        n_span=self.n_span, label=self.label, meta=dict(self.meta))


def _spacing(n: int, kind: str) -> NDArray[np.float64]:
    """n+1 stations in [0, 1]: 'uniform' or 'cosine' (full cosine clustering at both ends)."""
    if kind == "uniform":
        return np.linspace(0.0, 1.0, n + 1)
    if kind == "cosine":
        return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n + 1)))
    raise ValueError(f"unknown spacing {kind!r}")


def trapezoidal_wing(*, root_le: tuple[float, float, float], root_chord: float, tip_le: tuple[float, float, float],
                     tip_chord: float, n_chord: int, n_span: int, chord_spacing: str = "uniform",
                     span_spacing: str = "uniform", label: str = "",
                     span_stations: NDArray | None = None) -> AeroMesh:
    """Flat trapezoidal lifting surface from root (y_root) to tip (y_tip > y_root), streamwise
    chords, linear LE and TE. Panels are equal fractions of the local chord (chordwise lines are
    straight constant-percent-chord lines) and spanwise strips at the given spacing.

    Parameters in metres. Dihedral is allowed through root_le/tip_le z-values (planar surface).
    ``span_stations`` (optional): explicit normalised spanwise stations 0 = s_0 < ... < s_n = 1
    (overrides n_span / span_spacing), e.g. geometric growth for 2-D-limit tests.
    """
    rle, tle = np.asarray(root_le, float), np.asarray(tip_le, float)
    if not tle[1] > rle[1]:
        raise ValueError("tip must be outboard of the root (y_tip > y_root)")
    if span_stations is not None:
        s = np.asarray(span_stations, dtype=float)
        if not (abs(s[0]) < 1e-15 and abs(s[-1] - 1) < 1e-15 and np.all(np.diff(s) > 0)):
            raise ValueError("span_stations must increase strictly from 0 to 1")
        n_span = len(s) - 1
        span_spacing = "explicit"
    else:
        s = _spacing(n_span, span_spacing)
    f = _spacing(n_chord, chord_spacing)
    le = rle[None, :] + s[:, None] * (tle - rle)[None, :]                  # (n_span+1, 3)
    ch = root_chord + s * (tip_chord - root_chord)                          # (n_span+1,)
    corners, strip, row = [], [], []
    for j in range(n_span):
        for i in range(n_chord):
            p1 = le[j] + np.array([f[i] * ch[j], 0, 0])
            p2 = le[j] + np.array([f[i + 1] * ch[j], 0, 0])
            p4 = le[j + 1] + np.array([f[i] * ch[j + 1], 0, 0])
            p3 = le[j + 1] + np.array([f[i + 1] * ch[j + 1], 0, 0])
            corners.append([p1, p2, p3, p4])
            strip.append(j)
            row.append(i)
    return AeroMesh(corners=np.array(corners), strip=np.array(strip), row=np.array(row), n_chord=n_chord,
                    n_span=n_span, label=label,
                    meta={"root_le": rle.tolist(), "root_chord": root_chord, "tip_le": tle.tolist(),
                          "tip_chord": tip_chord, "chord_spacing": chord_spacing, "span_spacing": span_spacing})


def full_span(mesh: AeroMesh) -> AeroMesh:
    """Concatenate the mirror image (left wing, panels first) and the mesh (right wing)."""
    m = mesh.mirror_xz()
    order = np.argsort(-m.strip, kind="stable")
    c = np.concatenate([m.corners[order], mesh.corners])
    strip = np.concatenate([m.strip[order] - mesh.n_span if mesh.n_span > 0 else m.strip[order], mesh.strip])
    row = np.concatenate([m.row[order], mesh.row])
    return AeroMesh(corners=c, strip=strip, row=row, n_chord=mesh.n_chord,
                    n_span=2 * mesh.n_span if mesh.n_span > 0 else -1, label=mesh.label + " (full span)",
                    meta=dict(mesh.meta))
