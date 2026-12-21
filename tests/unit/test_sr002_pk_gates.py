"""SR-002 (CP-007): the acceptance gate of pk_solve on EVERY return path (review r22 F1 / F4). Analytic 1-DOF system
with k-independent aerodynamics, so the exact consistent root is known in closed form:
  p^2 + 0.2 p + 4 = 0  ->  p = -0.1 + i sqrt(3.99),  k* = Im p b / V."""
from __future__ import annotations

import numpy as np

from agard_flutter import pk_solver as P
from agard_flutter.aeroelastic_system import AeroelasticSystem

B_REF, RHO, V = 0.5, 2.0, 3.0


def _system():
    M, B, K = np.eye(1), np.array([[0.2]]), np.array([[4.0]])
    return AeroelasticSystem(M=M, B=B, K=K, K_hyst=K.astype(complex), Q=lambda k: np.zeros((1, 1), complex),
                             b_ref=B_REF, rho=RHO)


def test_fixed_point_accepts_the_exact_root_unchanged():
    s = _system()
    p_ex = complex(-0.1, np.sqrt(3.99))
    k_ex = p_ex.imag * B_REF / V
    q = P.pk_solve(s, V, k_ex, np.ones(1, complex), p_ex)
    assert q.converged and q.oscillatory and q.method == "fixed-point" and abs(q.p - p_ex) < 1e-12


def test_fixed_point_reevaluation_jump_onto_a_real_root_is_rejected(monkeypatch):
    """Review r22 F1: the fixed-point return re-evaluates at the accepted k; if the selection there lands on a REAL
    eigenvalue (injected: the second evaluation returns the real parts only), the point must be rejected (never
    converged and oscillatory, no division by Im p = 0)."""
    s = _system()
    p_ex = complex(-0.1, np.sqrt(3.99))
    k_ex = p_ex.imag * B_REF / V
    orig, calls = P.pk_eigensystem, {"n": 0}

    def jumped(system, V_, k):
        p, X, mats = orig(system, V_, k)
        calls["n"] += 1
        return (p.real.astype(complex) if calls["n"] == 2 else p), X, mats
    monkeypatch.setattr(P, "pk_eigensystem", jumped)
    q = P.pk_solve(s, V, k_ex, np.ones(1, complex), p_ex)
    assert calls["n"] >= 2
    assert not q.converged and not q.oscillatory and q.method == "fixed-point: real root (rejected)"
    assert np.isnan(q.g)
