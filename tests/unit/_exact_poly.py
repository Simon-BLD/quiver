"""Exact real-root oracle for small real QEPs (SR-004 acceptance tests; tests only, no project code, no eigen-solver).

The stored floating-point matrices M, B, K are exact binary rationals. d(x) = det(M x^2 + B x + K) is expanded EXACTLY in
fractions.Fraction (Laplace expansion, n <= 3). Real roots are counted with multiplicity on rational intervals by the
Yun square-free decomposition d = c * prod s_i^i and Sturm sequences of every s_i.
Polynomials are lists of Fractions, lowest degree first.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np


def _trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def padd(a, b):
    n = max(len(a), len(b))
    return _trim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)])


def pneg(a):
    return [-x for x in a]


def pmul(a, b):
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return _trim(out)


def pdivmod(a, b):
    a, b = _trim(a), _trim(b)
    if b == [0]:
        raise ZeroDivisionError
    q = [Fraction(0)] * max(1, len(a) - len(b) + 1)
    r = list(a)
    while len(r) >= len(b) and r != [0]:
        c = r[-1] / b[-1]
        d = len(r) - len(b)
        q[d] = c
        for i, y in enumerate(b):
            r[i + d] -= c * y
        r = _trim(r[:-1]) if len(r) > 1 else [Fraction(0)]
    return _trim(q), _trim(r)


def deriv(a):
    return _trim([i * a[i] for i in range(1, len(a))]) or [Fraction(0)]


def monic(a):
    a = _trim(a)
    return [x / a[-1] for x in a]


def pgcd(a, b):
    a, b = _trim(a), _trim(b)
    while b != [0]:
        a, b = b, pdivmod(a, b)[1]
    return monic(a)


def peval(a, x):
    v = Fraction(0)
    for c in reversed(a):
        v = v * x + c
    return v


def det_qep(M, B, K):
    """Exact det(M x^2 + B x + K) as a Fraction polynomial (n <= 3)."""
    n = M.shape[0]
    E = [[[Fraction(float(K[i, j])), Fraction(float(B[i, j])), Fraction(float(M[i, j]))] for j in range(n)] for i in range(n)]

    def det(rows, cols):
        if len(rows) == 1:
            return _trim(E[rows[0]][cols[0]])
        out = [Fraction(0)]
        for t, c in enumerate(cols):
            minor = det(rows[1:], cols[:t] + cols[t + 1:])
            term = pmul(_trim(E[rows[0]][c]), minor)
            out = padd(out, term if t % 2 == 0 else pneg(term))
        return out

    return det(list(range(n)), list(range(n)))


def squarefree(a):
    """Yun: a = c * prod_i s_i^i; returns [(s_i, i)] with nonconstant s_i."""
    a = _trim(a)
    out = []
    b = deriv(a)
    g = pgcd(a, b)
    c, _ = pdivmod(a, g)
    d = padd(pdivmod(b, g)[0], pneg(deriv(c)))
    i = 1
    while len(_trim(c)) > 1:
        s = pgcd(c, d)
        if len(s) > 1:
            out.append((s, i))
        c = pdivmod(c, s)[0]
        d = padd(pdivmod(d, s)[0], pneg(deriv(c)))
        i += 1
    return out


def _sturm(a):
    seq = [_trim(a), deriv(a)]
    while seq[-1] != [0] and len(seq[-1]) > 1:
        r = pdivmod(seq[-2], seq[-1])[1]
        if r == [0]:
            break
        seq.append(pneg(r))
    return seq


def _changes(vals):
    s = [v for v in vals if v != 0]
    return sum(1 for x, y in zip(s, s[1:]) if (x > 0) != (y > 0))


def _V(seq, x):
    if x == "-inf":
        return _changes([(c[-1] if (len(c) - 1) % 2 == 0 else -c[-1]) for c in seq])
    if x == "+inf":
        return _changes([c[-1] for c in seq])
    return _changes([peval(c, x) for c in seq])


def count_real(a, lo="-inf", hi="+inf"):
    """Number of real roots of a in (lo, hi], counted with multiplicity (lo, hi Fractions or '-inf' / '+inf')."""
    if lo not in ("-inf",):
        lo = Fraction(lo)
    if hi not in ("+inf",):
        hi = Fraction(hi)
    n = 0
    for s, mult in squarefree(a):
        seq = _sturm(s)
        n += mult * (_V(seq, lo) - _V(seq, hi))
    return n


class QEPSystem:
    """Minimal AeroelasticSystem stand-in with q = 0: F(p; V, k) = M p^2 + B p + K exactly (qep_matrices subtracts 0)."""

    def __init__(self, M, B, K):
        self.M, self.B, self.K = np.asarray(M, float), np.asarray(B, float), np.asarray(K, float)
        self.b_ref = 1.0

    def q_inf(self, V):
        return 0.0

    def Q(self, k):
        return np.zeros(self.M.shape, complex)


def congruence(M, B, K, T):
    """T^T X T for each matrix (real congruence: same eigenvalues as the diagonal problem, coupled entries)."""
    return T.T @ M @ T, T.T @ B @ T, T.T @ K @ T
