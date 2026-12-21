"""Eigenvalue/eigenvector tracking along a parameter (velocity or reduced frequency).

Never sorts by frequency (formulation §4.4). Branch assignment between consecutive steps uses

    cost_ij = (1 - MAC_W(x_i_prev, x_j_new)) + w_p * |p_i_prev - p_j_new| / scale

solved as a linear assignment problem (Hungarian algorithm). MAC_W is the weighted complex
modal assurance criterion

    MAC_W(a, b) = |a^H W b|^2 / ((a^H W a)(b^H W b)),

with W real symmetric positive definite (the structural mass matrix by default). The weighting
makes the correlation independent of the DOF units (m vs rad) and it is invariant to any complex
scaling of a or b (eigenvector normalization independence, tested).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment


def mac(a: NDArray, b: NDArray, W: NDArray | None = None) -> float:
    """Weighted complex MAC in [0, 1]."""
    a = np.asarray(a, dtype=np.complex128)
    b = np.asarray(b, dtype=np.complex128)
    W = np.eye(len(a)) if W is None else W
    num = abs(np.conj(a) @ W @ b) ** 2
    den = np.real(np.conj(a) @ W @ a) * np.real(np.conj(b) @ W @ b)
    return float(num / den)


def mac_matrix(A: NDArray, Bm: NDArray, W: NDArray | None = None) -> NDArray[np.float64]:
    """MAC between all columns of A (n x r) and all columns of Bm (n x s)."""
    return np.array([[mac(A[:, i], Bm[:, j], W) for j in range(Bm.shape[1])] for i in range(A.shape[1])])


@dataclass(frozen=True)
class Assignment:
    """Result of matching previous branches to new candidates."""

    index: NDArray[np.int64]      # index[i] = candidate assigned to previous branch i
    mac: NDArray[np.float64]      # MAC of each assigned pair
    ambiguous: bool               # True if any MAC < mac_min or the best/second-best margin is small


def assign(prev_p: NDArray, prev_X: NDArray, new_p: NDArray, new_X: NDArray, W: NDArray | None = None,
           w_p: float = 0.5, mac_min: float = 0.9, margin_min: float = 0.01) -> Assignment:
    """Match r previous branches to s >= r new eigenpairs (columns of new_X).

    The eigenvalue scale for the proximity term is max(|prev_p|) (dimension-free cost).
    ``ambiguous`` flags steps that should be refined (smaller parameter step):

    * any assigned MAC < ``mac_min``; or
    * for some branch i the cheapest other candidate is not clearly worse than the chosen one:
      alt_i - best_i < max(2 best_i, margin_min), i.e. the chosen match must cost less than a third
      of any alternative and the alternatives must differ by at least ``margin_min``.

    M2b change (was: alt_i - best_i < 0.05 absolute). The absolute test could never be satisfied
    for branches with intrinsically similar shapes (two aerodynamically dominated roots of the
    3-DOF section), however small the step. With the relative test the cost of the correct match
    vanishes under bisection while that of a wrong match does not, so refinement resolves genuine
    ambiguity. ``margin_min`` (default 0.01) keeps truly degenerate candidates ambiguous.
    """
    prev_p = np.atleast_1d(prev_p)
    new_p = np.atleast_1d(new_p)
    Mc = mac_matrix(prev_X, new_X, W)
    scale = max(float(np.max(np.abs(prev_p))), 1e-300)
    dist = np.abs(prev_p[:, None] - new_p[None, :]) / scale
    cost = (1.0 - Mc) + w_p * dist
    rows, cols = linear_sum_assignment(cost)
    idx = np.empty(len(prev_p), dtype=np.int64)
    idx[rows] = cols
    macs = Mc[np.arange(len(prev_p)), idx]
    ambiguous = bool(np.any(macs < mac_min))
    if new_X.shape[1] > 1:
        best = cost[np.arange(len(prev_p)), idx]
        for i in range(len(prev_p)):
            alt_cost = float(np.min(np.delete(cost[i], idx[i])))
            if alt_cost - best[i] < max(2.0 * best[i], margin_min):
                ambiguous = True
    return Assignment(index=idx, mac=macs, ambiguous=ambiguous)
