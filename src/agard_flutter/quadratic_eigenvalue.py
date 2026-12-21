"""Quadratic eigenvalue problem (QEP)  (p^2 M + p B + K) x = 0.

First-order (companion) linearisation with state z = [x, p x] (formulation §4.2 step 3):

    A z = p E z,   A = [[0, I], [-K, -B]],   E = [[I, 0], [0, M]]

solved as a generalized eigenproblem (no explicit inverse of M). M, B, K may be complex.
Each returned eigenvector is the displacement part x, checked by the relative residual

    r = ||(p^2 M + p B + K) x|| / ( (|p|^2 ||M|| + |p| ||B|| + ||K||) ||x|| ).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eig


def solve_qep(M: NDArray, B: NDArray, K: NDArray) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """All 2n eigenpairs of (p^2 M + p B + K) x = 0.

    Returns
    -------
    p : (2n,) complex eigenvalues [1/s if M, B, K are dimensional]
    X : (n, 2n) complex eigenvectors (columns), each scaled to unit 2-norm.
    Infinite eigenvalues (singular M) are removed; M must be nonsingular for a full set.
    """
    n = M.shape[0]
    Z = np.zeros((n, n))
    I = np.eye(n)
    A = np.block([[Z, I], [-K, -B]]).astype(np.complex128)
    E = np.block([[I, Z], [Z, M]]).astype(np.complex128)
    p, V = eig(A, E)
    finite = np.isfinite(p)
    p = p[finite]
    X = V[:n, finite]
    # p = 0 eigenvectors have a zero velocity part; the displacement part is used throughout.
    X = X / np.linalg.norm(X, axis=0, keepdims=True)
    return p.astype(np.complex128), X.astype(np.complex128)


def qep_residual(M: NDArray, B: NDArray, K: NDArray, p: complex, x: NDArray) -> float:
    """Relative backward-error-type residual of one eigenpair (dimensionless)."""
    r = (p * p * M + p * B + K) @ x
    scale = (abs(p) ** 2 * np.linalg.norm(M, 2) + abs(p) * np.linalg.norm(B, 2) + np.linalg.norm(K, 2))
    return float(np.linalg.norm(r) / (scale * np.linalg.norm(x)))


def normalize_vector(x: NDArray, W: NDArray | None = None, ref_index: int | None = None) -> NDArray[np.complex128]:
    """Scale x to unit W-norm (x^H W x = 1) with the reference component real and positive.

    ``ref_index`` defaults to the component of largest W-weighted magnitude. Used for
    reporting only; no physical result may depend on this choice (tested).
    """
    x = np.asarray(x, dtype=np.complex128)
    W = np.eye(len(x)) if W is None else W
    nrm = np.sqrt(np.real(np.conj(x) @ W @ x))
    x = x / nrm
    if ref_index is None:
        ref_index = int(np.argmax(np.abs(x) * np.sqrt(np.abs(np.diag(W)))))
    ph = x[ref_index] / abs(x[ref_index])
    return x / ph
