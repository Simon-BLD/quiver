"""Quadratic eigenvalue solver (companion linearisation)."""
import numpy as np
import pytest

from agard_flutter.quadratic_eigenvalue import normalize_vector, qep_residual, solve_qep


def test_sdof_damped_closed_form():
    m, c, k = 2.0, 0.6, 50.0
    p, X = solve_qep(np.array([[m]]), np.array([[c]]), np.array([[k]]))
    wn, z = np.sqrt(k / m), c / (2 * np.sqrt(k * m))
    ref = -z * wn + 1j * wn * np.sqrt(1 - z * z)
    assert min(abs(p - ref)) < 1e-12 * wn and min(abs(p - np.conj(ref))) < 1e-12 * wn


def test_random_complex_residuals_and_count():
    rng = np.random.default_rng(7)
    n = 4
    M = rng.normal(size=(n, n)); M = M @ M.T + n * np.eye(n)
    B = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    K = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) + 10 * np.eye(n)
    p, X = solve_qep(M, B, K)
    assert p.shape == (2 * n,) and X.shape == (n, 2 * n)
    assert max(qep_residual(M, B, K, p[j], X[:, j]) for j in range(2 * n)) < 1e-12
    assert np.allclose(np.linalg.norm(X, axis=0), 1.0)


def test_undamped_gives_imaginary_pairs():
    M = np.diag([1.0, 2.0]); K = np.array([[5.0, -1.0], [-1.0, 8.0]])
    p, _ = solve_qep(M, np.zeros((2, 2)), K)
    assert np.allclose(p.real, 0, atol=1e-12)
    w = np.sort(np.abs(p.imag))[::2]
    from scipy.linalg import eigh
    assert np.allclose(w, np.sqrt(eigh(K, M, eigvals_only=True)), rtol=1e-12)


def test_normalize_vector():
    W = np.diag([3.0, 0.5])
    x = np.array([0.3 - 0.2j, -1.1 + 0.7j])
    y = normalize_vector(x, W)
    assert np.real(np.conj(y) @ W @ y) == pytest.approx(1.0)
    j = int(np.argmax(np.abs(y) * np.sqrt(np.diag(W))))
    assert abs(y[j].imag) < 1e-15 and y[j].real > 0
    # independent of the input scaling
    assert np.allclose(normalize_vector((2 - 5j) * x, W), y)
