"""Coordinate frames and transformations of the generic case format (docs/case_schema.md §4).

A frame is a right-handed Cartesian system given relative to a parent frame (or the root frame ``global``):
    origin  o  (in parent coordinates, a length quantity)
    axes    x̂, ŷ  (unit vectors in parent coordinates; ẑ = x̂ × ŷ, so every frame is right-handed by construction)
The rotation matrix R (columns x̂, ŷ, ẑ) maps frame components to parent components:
    point   p_parent = o + R p_frame
    vector  v_parent = R v_frame                    (displacements, forces)
    axial   ω_parent = R ω_frame                    (small-rotation vectors; proper rotations only, det R = +1)
    tensor  T_parent = R T_frame Rᵀ                 (e.g. a 3x3 translational mass or inertia block)

Small-rotation convention (right-hand rule; displacement u = θ × r). For a surface deflection w(x, y) in a frame with
ẑ normal to the surface:  θx = +∂w/∂y,  θy = −∂w/∂x  (the TM-100492 columns "dz/dx" = θx, "dz/dy" = θy, CLAUDE.md §3).
Slopes are NOT vectors: transform the rotation vector (θx, θy, θz), then convert back to slopes in the target frame.
"""
from __future__ import annotations

import numpy as np

ORTHO_TOL = 1e-12


class FrameError(ValueError):
    pass


def rotation_from_axes(x_axis, y_axis, tol: float = ORTHO_TOL) -> np.ndarray:
    x = np.asarray(x_axis, float)
    y = np.asarray(y_axis, float)
    if x.shape != (3,) or y.shape != (3,):
        raise FrameError("axes must be 3-vectors")
    if abs(np.linalg.norm(x) - 1) > tol or abs(np.linalg.norm(y) - 1) > tol:
        raise FrameError(f"axes must be unit vectors (|x| = {np.linalg.norm(x):.15g}, |y| = {np.linalg.norm(y):.15g})")
    if abs(x @ y) > tol:
        raise FrameError(f"axes must be orthogonal (x·y = {x @ y:.3e})")
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


class Frames:
    """Tree of frames from a case's ``frames`` list (values already in SI metres). Root id: ``global``."""

    def __init__(self, frames: list[dict]):
        self.parent: dict[str, str | None] = {"global": None}
        self.R: dict[str, np.ndarray] = {"global": np.eye(3)}
        self.o: dict[str, np.ndarray] = {"global": np.zeros(3)}
        pending = {f["id"]: f for f in frames}
        if "global" in pending:
            raise FrameError("frame id 'global' is reserved (root frame)")
        while pending:
            progressed = False
            for fid, f in list(pending.items()):
                par = f.get("parent", "global")
                if par in self.R:
                    self.parent[fid] = par
                    self.R[fid] = rotation_from_axes(f["x_axis"], f["y_axis"])
                    self.o[fid] = np.asarray(f["origin_m"], float)
                    del pending[fid]
                    progressed = True
            if not progressed:
                raise FrameError(f"unresolved or cyclic frame parents: {sorted(pending)}")

    def to_global(self, fid: str) -> tuple[np.ndarray, np.ndarray]:
        """(R, o) with p_global = o + R p_frame."""
        if fid not in self.R:
            raise FrameError(f"unknown frame {fid!r}")
        R, o = np.eye(3), np.zeros(3)
        f = fid
        chain = []
        while f is not None:
            chain.append(f)
            f = self.parent[f]
        for f in chain:                                   # compose from the frame up to the root
            R, o = self.R[f] @ R, self.R[f] @ o + self.o[f]
        return R, o

    def between(self, src: str, dst: str) -> tuple[np.ndarray, np.ndarray]:
        """(R, o) with p_dst = o + R p_src."""
        Rs, os_ = self.to_global(src)
        Rd, od = self.to_global(dst)
        return Rd.T @ Rs, Rd.T @ (os_ - od)

    def points(self, p, src: str, dst: str) -> np.ndarray:
        R, o = self.between(src, dst)
        return np.asarray(p, float) @ R.T + o

    def vectors(self, v, src: str, dst: str) -> np.ndarray:
        R, _o = self.between(src, dst)
        return np.asarray(v, float) @ R.T

    rotations = vectors                                   # axial vectors transform like vectors under proper rotations

    def tensors(self, T, src: str, dst: str) -> np.ndarray:
        R, _o = self.between(src, dst)
        return R @ np.asarray(T, float) @ R.T


def slopes_to_rotation(dwdx, dwdy) -> np.ndarray:
    """Surface slopes (in a frame whose ẑ is the surface normal) -> rotation vector components (θx, θy, 0)."""
    return np.stack([np.asarray(dwdy, float), -np.asarray(dwdx, float), np.zeros_like(np.asarray(dwdx, float))], -1)


def rotation_to_slopes(theta) -> tuple[np.ndarray, np.ndarray]:
    """Rotation vector (…, 3) -> (dw/dx, dw/dy) = (−θy, θx). θz (in-plane rotation) does not produce a slope."""
    t = np.asarray(theta, float)
    return -t[..., 1], t[..., 0]
