"""Small geometric kernels for M9.3 diagnostics: closest point on triangles / panels (no projection is ever applied to
input data; the results are reported only)."""
from __future__ import annotations

import numpy as np


def closest_on_triangles(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray):
    """Closest points of points P (m,3) on triangles (n,3 each), Ericson, Real-Time Collision Detection §5.1.5.
    Returns (Q (m,n,3), bary (m,n,3))."""
    P = P[:, None, :]
    ab, ac = (B - A)[None], (C - A)[None]
    ap = P - A[None]
    d1, d2 = np.sum(ab * ap, -1), np.sum(ac * ap, -1)
    bp = P - B[None]
    d3, d4 = np.sum(ab * bp, -1), np.sum(ac * bp, -1)
    cp = P - C[None]
    d5, d6 = np.sum(ab * cp, -1), np.sum(ac * cp, -1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    shape = d1.shape
    u = np.zeros(shape)
    v = np.zeros(shape)
    w = np.zeros(shape)                      # bary = (1 - v - w, v, w) unless set
    done = np.zeros(shape, bool)

    def put(mask, vv, ww):
        nonlocal done
        m = mask & ~done
        v[m], w[m] = vv[m] if np.ndim(vv) else vv, ww[m] if np.ndim(ww) else ww
        done |= m

    with np.errstate(divide="ignore", invalid="ignore"):
        put((d1 <= 0) & (d2 <= 0), 0.0, 0.0)                                         # vertex A
        put((d3 >= 0) & (d4 <= d3), 1.0, 0.0)                                         # vertex B
        put((d6 >= 0) & (d5 <= d6), 0.0, 1.0)                                         # vertex C
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), d1 / (d1 - d3), np.zeros(shape))       # edge AB
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.zeros(shape), d2 / (d2 - d6))       # edge AC
        e = (d4 - d3) + (d5 - d6)
        t = (d4 - d3) / e
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), 1.0 - t, t)              # edge BC
        den = va + vb + vc
        put(np.ones(shape, bool), vb / den, vc / den)                                 # interior
    u = 1.0 - v - w
    Q = u[..., None] * A[None] + v[..., None] * B[None] + w[..., None] * C[None]
    return Q, np.stack([u, v, w], -1)


def point_quad_distance(P: np.ndarray, corners: np.ndarray, chunk: int = 64):
    """Distance of points P (m,3) to the panel set (n,4,3) split into triangles (1,2,3), (1,3,4).
    Returns (dist (m,), panel index (m,), closest point (m,3))."""
    P = np.asarray(P, float)
    c = np.asarray(corners, float)
    A = np.concatenate([c[:, 0], c[:, 0]])
    B = np.concatenate([c[:, 1], c[:, 2]])
    C = np.concatenate([c[:, 2], c[:, 3]])
    n = len(c)
    dist = np.empty(len(P))
    idx = np.empty(len(P), int)
    q = np.empty((len(P), 3))
    for s in range(0, len(P), chunk):
        Q, _b = closest_on_triangles(P[s:s + chunk], A, B, C)
        d = np.linalg.norm(Q - P[s:s + chunk, None, :], axis=-1)
        k = np.argmin(d, axis=1)
        r = np.arange(len(k))
        dist[s:s + chunk] = d[r, k]
        idx[s:s + chunk] = k % n
        q[s:s + chunk] = Q[r, k]
    return dist, idx, q
