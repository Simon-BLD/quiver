"""SR-003 (M11.3, OI-59 / OI-66): certified, weight-free continuation of the p-k consistent-root SET.

Formulation Eq. (4.1). At airspeed V [m/s] and reduced frequency k [-] (k = omega b_ref / V):

    F(p; V, k) = M p^2 + (B - q b_ref/(V k) Q_I(k)) p + (K - q Q_R(k)),     p [1/s]
    G_j(k; V)  = Im p_j(k; V) b_ref / V - k          (consistency function of eigenvalue branch j)

A consistent p-k root is a pair (branch j, k*) with G_j(k*; V) = 0 and p_j(k*) non-real (upper half-plane member). The
p-k method has n tracked roots only by convention: the number of consistent roots changes with V where a zero pair of
one G_j is created or annihilated (p-k FOLD, dG_j/dk = 0). M11.3 analysis (verification report section 3): OI-59 at T8
point 19 is such a fold pair preceded by a silent label switch of the frozen tracker; the QEP eigenvalues stay distinct
and well conditioned (kappa ~ 10). The weighted score of the CP-007 prototype (w_re, w_im, floor_rel; OI-66) decided
identities that do not exist across a fold; no choice of weights makes that decision well posed.

This module replaces every weight by geometry and structure:

1 Spectrum (``spectrum``). All 2n eigenvalues of the Fan-Lin-Van Dooren scaled and normalised companion pencil (A, E)
  by the real QZ algorithm (as the M11.2 prototype ``candidates``), completeness checked (2n finite, adjacent
  conjugate pairs of a real QEP). Each eigenvalue carries its normwise backward error eta and the first-order
  absolute uncertainty radius (Higham & Higham 1998; Tisseur 2000)
        delta = gam * kappa * max(eta, u) * (||A|| + |mu| ||E||),   kappa = ||y|| ||x|| / |y^H E x|,   p = gam mu,
  u = unit roundoff. delta is the radius inside which the computed eigenvalue is indistinguishable from the exact one.
2 Certified matching (``match``) of two equally long lists of eigenvalues / roots, in the complex p-plane with the
  ONE metric |p_a - p_b| [1/s] (Re p and Im p have the same unit; no relative weighting exists to choose). The
  minimum-total-distance one-to-one assignment is accepted element by element when
        rho = |p_b - p^_a| / (s / 2) < 1,     s = min( min_{a' != a} |p^_a - p^_a'|,  min_{b' != b} |p_b - p_b'| )
  (separations include optional extra values that must not be confused with the element). rho < 1 makes p_b the
  unique nearest new value of p^_a AND p^_a the unique nearest old value of p_b (disjoint discs of radius s/2): the
  pairing is the same for every assignment criterion. The constant 1/2 is the disjoint-disc constant, not a tuned
  weight. A first-order (secant) predictor p^ is used where a history exists, and its assignment must AGREE with the
  zero-order one. Two values closer than delta_a + delta_b are NUMERICALLY INDISTINGUISHABLE: refinement cannot
  certify them (reported as a cluster; only their set is meaningful).
3 Eigenvalue branches along k at fixed V (``k_branches``): the full list of 2n eigenvalues (constant length through
  real <-> complex transitions) continued along the census k grid; an uncertified interval is bisected (depth
  ``max_depth``), otherwise recorded.
4 Consistent set (``consistent_set``): zeros of G_j on every certified upper-half-plane interval with a sign change
  (Brent; the branch value at an interior k by certified matching to the interval's left end), each with its branch,
  slope sign of G_j, backward error, kappa and uncertainty; real roots of the k -> 0 problem (K_FLOOR); the exact static
  count. COMPLETE only if the M11.1 census rules hold (grid ends, branch ends at the real axis) and no sign change of
  G lies inside an uncertified interval. COMPLETE is a statement at the grid resolution (the grid is part of the
  definition, as in M11.1).
5 V transitions (``transition``): consistent sets at V_a, V_b matched by 2. A count change by 2 is a FOLD only if the
  two roots are ADJACENT zeros of G on the SAME branch with OPPOSITE slopes (structural criterion, independent of the
  matching), unique, and every other root matches certified. Anything else is bisected in V; unexplained after
  ``max_depth`` levels -> UNRESOLVED (no identity is invented).
6 Columns (``continue_sweep``): the n tracked p-k roots of ``pk_sweep`` are columns attached to roots of the set. At a
  death fold (A, B) a column on A follows its solution curve (the zero curve of G_j in the (k, V) plane): if B was born
  with C in a birth fold during the sweep and C is alive and free, the column continues on C (S-curve; the hysteresis
  interval is recorded); otherwise FOLD_TERMINATED (no consistent root on its curve beyond the fold; NOT unresolved,
  NOT stable: the label-free set carries every stability statement). A column whose root is not matched certified is
  LOST for the rest of the sweep (never re-attached by proximity).
Work limits: ``Budget`` counts spectra (QEP factorisations) per sweep; ``max_depth`` bounds every bisection; exhaustion
gives UNRESOLVED, never a stability statement. Real <-> oscillatory transitions of a COLUMN are not certified here
(UNRESOLVED; the label-free real-root and static counts remain valid).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eig
from scipy.optimize import brentq, linear_sum_assignment

from .stability import static_unstable_count

#: res_max: gross backward-error gate of an accepted root (M11.2 pre-application section 4: measured <= 1.8e-15).
#: lower limit of k in Q(k)/k, identical to pk_solver.K_FLOOR (re-stated to avoid an import cycle; a test pins it)
K_FLOOR = 1e-8
U_ROUND = np.finfo(float).eps / 2
#: Brent stops on relative floating-point resolution of k only; the frozen consistency gate |G| <= tol_abs + tol_rel k
#: is applied afterwards (at a steep near-axis zero dG/dk ~ 1e4, an absolute k tolerance of 1e-12 cannot meet it)
XTOL_K = 1e-300

#: Defaults. osc_tol, tol_abs, tol_rel and K_FLOOR are the frozen pk_solver conventions; k_min and n_k the M11.1 census
#: definition; max_depth = pk_sweep's frozen max_refine (10); max_evals is a work limit fixed from the M11.3 experiments
#: (verification report section 6: at least 10x the largest use measured on every pathology and regression case).
#: None of them is a matching weight.
DEFAULTS = dict(osc_tol=1e-9, tol_abs=1e-12, tol_rel=1e-11, res_max=1e-8, k_min=1e-4, n_k=300, max_depth=10,
                max_evals=3_000_000)


class Budget:
    def __init__(self, max_evals: int):
        self.max_evals, self.used = int(max_evals), 0

    def take(self, n: int = 1) -> None:
        self.used += n
        if self.used > self.max_evals:
            raise BudgetExceeded(self.used)


class BudgetExceeded(RuntimeError):
    pass


class SpectrumError(RuntimeError):
    """The computed eigenvalue set fails a completeness check (never a silent choice)."""


# ------------------------------------------------------------------------------------------------------ 1 spectrum
@dataclass
class Spectrum:
    V: float
    k: float
    p: np.ndarray            # (2n,) all eigenvalues [1/s]
    X: np.ndarray            # (n, 2n) right QEP eigenvectors (unit 2-norm)
    eta: np.ndarray          # (2n,) normwise backward error of the pencil eigenpair
    kappa: np.ndarray        # (2n,) Wilkinson factor of the normalised pencil
    delta: np.ndarray        # (2n,) absolute uncertainty radius [1/s]
    residual: np.ndarray     # (2n,) relative QEP residual ||F(p) x|| / ((|p|^2 ||M|| + |p| ||B|| + ||K||) ||x||)


def qep_matrices(system, V: float, k: float):
    """(M, B_eff, K_eff) at (V, k), exactly as pk_solver.pk_eigensystem builds them."""
    q = system.q_inf(V)
    kk = max(k, K_FLOOR)
    Qk = system.Q(kk)
    if not np.all(np.isfinite(Qk)):
        raise FloatingPointError(f"non-finite aerodynamic matrix at k={kk!r}")
    return system.M, system.B - q * system.b_ref / (V * kk) * Qk.imag, system.K - q * Qk.real


def _norm2(X) -> float:
    """Spectral norm of a 2-D array: largest singular value. The same operation as np.linalg.norm(X, 2) (numpy's
    _multi_svd_norm: identity moveaxis, svd(compute_uv=False), amax) without the generic wrapper; bitwise identical
    (SR-005, test P3)."""
    return np.max(np.linalg.svd(X, compute_uv=False))


def _pencil(M, B, K):
    """Fan-Lin-Van Dooren scaled, normalised companion pencil (A, E) of M p^2 + B p + K: eigenvalues mu, p = gam mu.
    Returns (A, E, gam, real_qep, (||M||, ||B||, ||K||)) (spectral norms). SR-005: blocks written into preallocated
    arrays (same block expressions and result dtype as np.block; bitwise identical, test P3)."""
    n = M.shape[0]
    nM, nB, nK = _norm2(M), _norm2(B), _norm2(K)
    gam = np.sqrt(nK / nM) if nM > 0 and nK > 0 else 1.0
    dlt = 2.0 / (nK + gam * nB) if nK + gam * nB > 0 else 1.0
    real_qep = not (np.iscomplexobj(M) or np.iscomplexobj(B) or np.iscomplexobj(K))
    I = np.eye(n)
    A21, A22, E22 = -dlt * K, -dlt * gam * B, dlt * gam * gam * M
    A = np.zeros((2 * n, 2 * n), np.result_type(I, A21, A22))
    A[:n, n:] = I
    A[n:, :n] = A21
    A[n:, n:] = A22
    E = np.zeros((2 * n, 2 * n), np.result_type(I, E22))
    E[:n, :n] = I
    E[n:, n:] = E22
    if not real_qep:
        A, E = A.astype(complex), E.astype(complex)
    return A, E, gam, real_qep, (nM, nB, nK)


def spectrum(system, V: float, k: float, budget: Budget | None = None, osc_tol: float = 1e-9) -> Spectrum:
    """All 2n eigenpairs of F(p; V, k) with backward errors and uncertainty radii (module docstring item 1)."""
    if budget is not None:
        budget.take()
    M, B, K = qep_matrices(system, V, k)
    n = M.shape[0]
    A, E, gam, real_qep, (nM, nB, nK) = _pencil(M, B, K)
    mu, vl, vr = eig(A, E, left=True, right=True)
    fin = np.isfinite(mu)
    if int(fin.sum()) != 2 * n:
        raise SpectrumError(f"V={V:.6g}, k={k:.6g}: {int(fin.sum())} finite eigenvalues, expected {2 * n}")
    P = gam * mu
    if real_qep:                                         # LAPACK xGGEV: adjacent (Im > 0, Im < 0) pairs, else Im == 0
        j = 0
        while j < 2 * n:
            if P[j].imag == 0:
                j += 1
            elif P[j].imag > 0 and j + 1 < 2 * n and P[j + 1].imag < 0:
                if abs(P[j + 1] - np.conj(P[j])) > osc_tol * abs(P[j]):      # frozen osc_tol convention (M11.2)
                    raise SpectrumError(f"V={V:.6g}, k={k:.6g}: adjacent pair {P[j]:.6g}, {P[j + 1]:.6g} not conjugate")
                j += 2
            else:
                raise SpectrumError(f"V={V:.6g}, k={k:.6g}: eigenvalue {P[j]:.6g} has no adjacent conjugate partner")
    nA, nE = _norm2(A), _norm2(E)
    nv = np.linalg.norm(vr, axis=0)
    eta = np.linalg.norm(A @ vr - (E @ vr) * mu, axis=0) / ((nA + np.abs(mu) * nE) * nv)
    den = np.abs(np.einsum("ij,ij->j", vl.conj(), E @ vr))
    with np.errstate(divide="ignore"):
        kap = np.where(den > 0, np.linalg.norm(vl, axis=0) * nv / np.where(den > 0, den, 1.0), np.inf)
    X = vr[:n, :] / np.linalg.norm(vr[:n, :], axis=0)
    Fx = (M @ X) * P * P + (B @ X) * P + K @ X
    res = np.linalg.norm(Fx, axis=0) / (np.abs(P) ** 2 * nM + np.abs(P) * nB + nK)
    delta = gam * kap * np.maximum(eta, U_ROUND) * (nA + np.abs(mu) * nE)
    return Spectrum(float(V), float(k), np.asarray(P, complex), X, eta, kap, delta, res)


# ------------------------------------------------------------------------------- 1b real / oscillatory (SR-004, OI-67)
REAL, OSC, UNRESOLVED = "real", "oscillatory", "unresolved"


@dataclass
class AxisCensus:
    """Certified real / oscillatory character of every eigenvalue of F(p; V, k) (SR-004).

    cls[j] = REAL: the disc |p - center[j]| <= radius[j] contains exactly one exact eigenvalue, and it is real.
    cls[j] = OSC: that disc contains exactly one exact eigenvalue and does not meet the real axis.
    cls[j] = UNRESOLVED: no isolated enclosing disc (near coalescence, repeated eigenvalue, incomplete pairing);
    center / radius then describe the eigenvalue's own enclosing disc (it may contain others).
    stable[j]: the connected component of enclosing discs that contains p_j lies in Re p < 0 (every exact eigenvalue in
    it is stable whatever its class). Units: p, center, radius [1/s]."""
    V: float
    k: float
    p: np.ndarray
    cls: np.ndarray
    center: np.ndarray
    radius: np.ndarray
    stable: np.ndarray

    def __repr__(self) -> str:
        return f"AxisCensus(V={self.V:.6g}, k={self.k:.3g}, " + ", ".join(
            f"{z:.6g}:{c}" for z, c in zip(self.p, self.cls)) + ")"


def _gershgorin(A, E, lam, X):
    """Radii of the Gershgorin discs about lam_j of the pencil A - z E, transformed by the computed right eigenvectors X:
        (E X)^-1 A X = diag(lam) + (E X)^-1 R,   R = A X - E X diag(lam)
    (exact identity; same eigenvalues as the pencil when E X is nonsingular). Disc j: centre lam_j, radius
    sum_k |((E X)^-1 R)_jk| (bounding the diagonal shift and the off-diagonal row sum together). The floating-point
    residual is bounded elementwise by |R^| + gamma (|A||X| + |E||X||lam|), gamma = (N + 2) u / (1 - (N + 2) u) (Higham,
    ASNA Lemma 3.5 / eq. 3.13 for the N-term inner products). None if E X is numerically singular."""
    N = A.shape[0]
    EX = E @ X
    try:
        if not np.isfinite(np.linalg.cond(EX)) or np.linalg.cond(EX) * U_ROUND >= 1.0:
            return None
        Wi = np.linalg.inv(EX)
    except np.linalg.LinAlgError:
        return None
    g = (N + 2) * U_ROUND / (1 - (N + 2) * U_ROUND)
    R = A @ X - EX * lam[None, :]
    Rb = np.abs(R) + g * (np.abs(A) @ np.abs(X) + (np.abs(E) @ np.abs(X)) * np.abs(lam)[None, :])
    rad = (np.abs(Wi) @ Rb).sum(axis=1) * (1 + g)
    return rad if np.all(np.isfinite(rad)) else None


def _components(c, r):
    """Connected components (labels) of the union of closed discs |z - c_j| <= r_j."""
    N = len(c)
    lab = list(range(N))

    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]
            i = lab[i]
        return i
    for i in range(N):
        for j in range(i + 1, N):
            if abs(c[i] - c[j]) <= r[i] + r[j]:
                lab[find(i)] = find(j)
    return [find(i) for i in range(N)]


def _mu_disc(chart: str, c: complex, R: float):
    """Disc of the mu-plane that is the image of the chart disc |z - c| <= R (Moebius map mu = 1/w for chart 'w');
    None if the w-disc contains w = 0 (its image contains mu = infinity)."""
    if chart == "mu":
        return complex(c), float(R)
    den = abs(c) ** 2 - R * R
    if den <= 0:
        return None
    return complex(np.conj(c) / den), float(R / den)


def axis_census(system, V: float, k: float, budget: Budget | None = None, S: Spectrum | None = None) -> AxisCensus:
    """SR-004 (OI-67): classify every eigenvalue of F(p; V, k) as REAL / OSC / UNRESOLVED by a Gershgorin enclosure of
    the FLV-scaled real companion pencil (A, E) after transformation by its computed eigenvectors; no tolerance on
    Im p and no first-order perturbation estimate (proposal section 3).

    Gershgorin's theorem: every eigenvalue lies in the union of the discs D_j; a disc disjoint from all others contains
    exactly ONE eigenvalue. REAL (real QEP): D_j isolated and its mirror image conj(D_j) meets no other disc - the
    eigenvalue lam in D_j has its conjugate (also an eigenvalue) in conj(D_j), hence in D_j, hence lam = conj(lam).
    OSC: D_j isolated and disjoint from the real axis. Both charts are tried, the pencil (A, E) for mu and the reversed
    pencil (E, A) for w = 1/mu (the FLV scaling makes ||A|| ~ ||E|| ~ 1; the reversed chart encloses |mu| >> 1 tightly);
    each certification is a separate application of the theorem. For a real QEP an eigenvalue whose mirror disc meets
    no disc (inconsistent enclosure, e.g. an incomplete conjugate-pair set) is UNRESOLVED. stable: the disc component of p_j lies in Re mu < 0 in either chart."""
    M, B, K = qep_matrices(system, V, k)
    A, E, gam, real_qep, _ = _pencil(M, B, K)
    if S is None:
        S = spectrum(system, V, k, budget)
    mu = np.asarray(S.p, complex) / gam
    N = len(mu)
    mu_e, _vl, vr = eig(A, E, left=True, right=True)
    X = vr.astype(complex)
    cls = np.array([UNRESOLVED] * N, dtype=object)
    cen = np.asarray(S.p, complex).copy()
    rad = np.full(N, np.inf)
    stable = np.zeros(N, bool)
    charts = []
    r_mu = _gershgorin(A, E, mu, X)
    if r_mu is not None:
        charts.append(("mu", mu, r_mu))
    if np.all(mu != 0):
        w = 1.0 / mu
        r_w = _gershgorin(E, A, w, X)
        if r_w is not None:
            charts.append(("w", w, r_w))
    for chart, z, r in charts:
        comp = _components(z, r)
        img = [_mu_disc(chart, z[i], r[i]) for i in range(N)]
        comp_stable = {}
        for i in range(N):
            ok = img[i] is not None and img[i][0].real + img[i][1] < 0
            comp_stable[comp[i]] = comp_stable.get(comp[i], True) and ok
        for j in range(N):
            if comp_stable[comp[j]]:
                stable[j] = True
            if cls[j] != UNRESOLVED or img[j] is None:
                continue
            # real QEP: conj(lam_j) is an eigenvalue inside conj(D_j), so conj(D_j) must meet some disc; otherwise the
            # enclosure is inconsistent (e.g. an eigenvalue list that is not the pencil's) and nothing is certified.
            # (LAPACK returns a pair as (ar +- i ai) / beta_j with separate beta_j: conjugate, not bitwise.)
            paired = (not real_qep) or any(abs(np.conj(z[j]) - z[i]) <= r[i] + r[j] for i in range(N))
            isolated = all(abs(z[i] - z[j]) > r[i] + r[j] for i in range(N) if i != j)
            if not (paired and isolated):
                if rad[j] == np.inf:
                    cen[j], rad[j] = gam * img[j][0], gam * img[j][1]
                continue
            mirror_free = all(abs(np.conj(z[j]) - z[i]) > r[i] + r[j] for i in range(N) if i != j)
            if real_qep and mirror_free and abs(z[j].imag) <= r[j]:
                cls[j] = REAL
            elif abs(z[j].imag) > r[j]:
                cls[j] = OSC
            else:
                continue
            cen[j], rad[j] = gam * img[j][0], gam * img[j][1]
    return AxisCensus(float(V), float(k), np.asarray(S.p, complex).copy(), cls, cen, rad, stable)


# ------------------------------------------------------------------------------------------------------ 2 matching
@dataclass
class Match:
    perm: np.ndarray         # perm[a] = index in list b
    rho: np.ndarray          # disc ratio per element (< 1: certified)
    indistinct: np.ndarray   # element a involved in a numerically indistinguishable pair (either list)

    @property
    def certified(self) -> np.ndarray:
        """rho < 1 AND not numerically indistinguishable: a displacement below the eigenvalue uncertainty cannot decide
        an identity (only the cluster is meaningful), whatever its disc ratio."""
        return (self.rho < 1.0) & ~self.indistinct

    @property
    def ok(self) -> bool:
        return bool(np.all(self.certified))


def _separation(z: np.ndarray, extra: np.ndarray) -> np.ndarray:
    allz = np.concatenate([z, extra]) if extra.size else z
    out = np.full(len(z), np.inf)
    for i in range(len(z)):
        d = np.abs(allz - z[i])
        d[i] = np.inf
        out[i] = d.min() if d.size else np.inf
    return out


def match(pa, pb, da=None, db=None, pred=None, extra_a=(), extra_b=()) -> Match:
    """Certified one-to-one matching of equally long lists pa -> pb (module docstring item 2). da, db: uncertainty radii;
    pred: predicted positions of pa (default pa); extra_a / extra_b: further values that count for the separations."""
    pa = np.asarray(pa, complex)
    pb = np.asarray(pb, complex)
    if len(pa) != len(pb):
        raise ValueError("match() needs equally long lists")
    n = len(pa)
    if n == 0:
        return Match(np.zeros(0, int), np.zeros(0), np.zeros(0, bool))
    da = np.zeros(n) if da is None else np.asarray(da, float)
    db = np.zeros(n) if db is None else np.asarray(db, float)
    ph = pa if pred is None else np.asarray(pred, complex)
    D = np.abs(ph[:, None] - pb[None, :])
    r, c = linear_sum_assignment(D)
    perm = np.empty(n, int)
    perm[r] = c
    sa = _separation(ph, np.asarray(extra_a, complex))
    sb = _separation(pb, np.asarray(extra_b, complex))
    s = np.minimum(sa, sb[perm])
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(np.isfinite(s), D[np.arange(n), perm] / (0.5 * s), 0.0)
    if pred is not None:                                 # the zero-order assignment must agree with the predicted one
        D0 = np.abs(pa[:, None] - pb[None, :])
        r0, c0 = linear_sum_assignment(D0)
        perm0 = np.empty(n, int)
        perm0[r0] = c0
        rho = np.where(perm0 == perm, rho, np.inf)
    ind = np.zeros(n, bool)
    for i in range(n):
        for j in range(n):
            if i != j and abs(pa[i] - pa[j]) <= da[i] + da[j]:
                ind[i] = True
            if i != j and abs(pb[perm[i]] - pb[perm[j]]) <= db[perm[i]] + db[perm[j]]:
                ind[i] = True
    return Match(perm, rho, ind)


# ------------------------------------------------------------------------------------------------ 3 k branches
@dataclass
class KBranches:
    V: float
    k: np.ndarray            # (m,) grid incl. inserted bisection points
    P: np.ndarray            # (m, 2n) eigenvalue j of branch j at k[i]
    D: np.ndarray            # (m, 2n) uncertainty radii
    bad: list                # (i, sorted branch indices) of intervals [k_i, k_i+1] not certified
    spectra: list            # Spectrum at each k (ordered as P)


def _ordered(S: Spectrum, perm: np.ndarray) -> Spectrum:
    return Spectrum(S.V, S.k, S.p[perm], S.X[:, perm], S.eta[perm], S.kappa[perm], S.delta[perm], S.residual[perm])


def _is_pair(z1: complex, z2: complex, osc_tol: float) -> bool:
    """z1, z2 form a conjugate pair or are both real (a real QEP's pair, as a SET)."""
    tol = osc_tol * max(abs(z1), abs(z2), 1e-300)
    return abs(z1 - np.conj(z2)) <= tol or (abs(z1.imag) <= tol and abs(z2.imag) <= tol)


def _pair_certify(pa: np.ndarray, pb: np.ndarray, m: Match, osc_tol: float, pred=None) -> np.ndarray | None:
    """Pair-level certification. If every uncertified element belongs to a pair {j, j'} that is a conjugate (or real)
    pair at BOTH ends, and each such pair is disc-separated as a set from all other values (its largest member
    displacement < half the distance from the pair to every other value, at both ends), the pairs are certified as
    sets; inside a pair the UPPER member maps to the upper member (a real QEP's pair has no other identity; where both
    are real the larger value maps to the upper one, a convention without effect on G). Returns the new permutation or
    None."""
    ph = pa if pred is None else pred
    stuck = [int(j) for j in np.where(~m.certified)[0]]
    perm = m.perm.copy()
    left = set(stuck)
    while left:
        j = left.pop()
        cands = [jj for jj in left if _is_pair(pa[j], pa[jj], osc_tol)]
        if len(cands) != 1:
            return None
        jj = cands[0]
        left.discard(jj)
        b1, b2 = perm[j], perm[jj]
        if not _is_pair(pb[b1], pb[b2], osc_tol):
            return None
        others_a = np.delete(ph, [j, jj])
        others_b = np.delete(pb, [b1, b2])
        sep = min(np.min(np.abs(others_a[:, None] - ph[[j, jj]][None, :])) if others_a.size else np.inf,
                  np.min(np.abs(others_b[:, None] - pb[[b1, b2]][None, :])) if others_b.size else np.inf)
        disp = max(min(abs(pb[b1] - ph[x]), abs(pb[b2] - ph[x])) for x in (j, jj))
        if not disp < 0.5 * sep:
            return None
        up_a = j if (pa[j].imag, pa[j].real) >= (pa[jj].imag, pa[jj].real) else jj
        lo_a = jj if up_a == j else j
        up_b = b1 if (pb[b1].imag, pb[b1].real) >= (pb[b2].imag, pb[b2].real) else b2
        lo_b = b2 if up_b == b1 else b1
        perm[up_a], perm[lo_a] = up_b, lo_b
    return perm


def k_branches(system, V: float, ks, prm: dict, budget: Budget) -> KBranches:
    """Continue all 2n eigenvalues along ks at fixed V (module docstring item 3)."""
    ks = np.asarray(ks, float)
    S0 = spectrum(system, V, ks[0], budget, prm["osc_tol"])
    out_k, out_S, bad = [ks[0]], [S0], []

    def step(Sa: Spectrum, kb: float, depth: int, prev: Spectrum | None):
        Sb = spectrum(system, V, kb, budget, prm["osc_tol"])
        pred = None
        if prev is not None and Sa.k != prev.k:
            pred = Sa.p + (Sa.p - prev.p) * (kb - Sa.k) / (Sa.k - prev.k)
        m = match(Sa.p, Sb.p, Sa.delta, Sb.delta, pred)
        if m.ok:
            return [(_ordered(Sb, m.perm), None)]
        pp = _pair_certify(Sa.p, Sb.p, m, prm["osc_tol"], pred)
        if pp is not None:
            return [(_ordered(Sb, pp), None)]
        stuck = np.where(~m.certified)[0]
        if depth == 0 or np.all(m.indistinct[stuck]):
            return [(_ordered(Sb, m.perm), sorted(int(j) for j in stuck))]
        km = 0.5 * (Sa.k + kb)
        left = step(Sa, km, depth - 1, prev)
        right = step(left[-1][0], kb, depth - 1, left[-2][0] if len(left) > 1 else Sa)
        return left + right

    for kb in ks[1:]:
        prev = out_S[-2] if len(out_S) > 1 else None
        for S, flag in step(out_S[-1], kb, prm["max_depth"], prev):
            if flag is not None:
                bad.append((len(out_S) - 1, flag))
            out_k.append(S.k)
            out_S.append(S)
    P = np.array([S.p for S in out_S])
    D = np.array([S.delta for S in out_S])
    return KBranches(float(V), np.array(out_k), P, D, bad, out_S)


def _branch_at(system, V, Sa: Spectrum, Sb: Spectrum, j: int, kk: float, prm: dict, budget: Budget):
    """(Spectrum at kk, index of branch j) for kk inside the certified interval [Sa.k, Sb.k]: certified match to Sa
    with the positions predicted by linear interpolation between the two certified ends (no weight); pair-level
    certification where branch j and its conjugate partner coalesce near the real axis."""
    Sk = spectrum(system, V, kk, budget, prm["osc_tol"])
    pred = Sa.p + (Sb.p - Sa.p) * (kk - Sa.k) / (Sb.k - Sa.k)
    m = match(Sa.p, Sk.p, Sa.delta, Sk.delta, pred)
    if m.certified[j]:
        return Sk, int(m.perm[j])
    pp = _pair_certify(Sa.p, Sk.p, m, prm["osc_tol"], pred)
    if pp is None:
        raise SpectrumError(f"branch {j} not certified inside its interval at k={kk:.6g}")
    return Sk, int(pp[j])


# ------------------------------------------------------------------------------------------------ 4 consistent set
@dataclass
class CRoot:
    p: complex
    k: float
    branch: int
    slope: int               # sign of dG/dk at the zero (+1 / -1)
    rank: int                # position of the zero along its branch (ascending k)
    x: np.ndarray
    residual: float
    kappa: float
    delta: float             # eigenvalue uncertainty + |dp/dk| * consistency tolerance [1/s]
    axis: bool = False       # first zero of an upper segment that begins at the real axis (k -> 0 edge, OI-27)
    axis_k: float = float("nan")    # lower end of the grid interval in which that segment meets the axis


@dataclass
class ConsistentSet:
    V: float
    roots: list              # list[CRoot]
    real: list               # real eigenvalues of the k -> 0 problem (K_FLOOR)
    static_unstable: int
    complete: bool
    reasons: list
    k_max: float
    k_first: float = float("nan")   # end of the first census grid interval (domain entry / exit criterion)
    re_tol: float = 1e-9

    @property
    def p(self) -> np.ndarray:
        return np.array([r.p for r in self.roots], complex)

    @property
    def n_flutter(self) -> int:
        return sum(1 for r in self.roots if r.p.real > self.re_tol * abs(r.p))

    @property
    def n_neutral(self) -> int:
        return sum(1 for r in self.roots if abs(r.p.real) <= self.re_tol * abs(r.p))

    @property
    def n_real_unstable(self) -> int:
        return sum(1 for z in self.real if z > self.re_tol * max(abs(z), 1e-300))

    def summary(self) -> dict:
        return {"V": self.V, "complete": self.complete, "n_roots": len(self.roots), "n_flutter": self.n_flutter,
                "n_neutral": self.n_neutral, "n_real_unstable": self.n_real_unstable,
                "static_unstable": self.static_unstable, "n_axis_roots": sum(r.axis for r in self.roots),
                "reasons": list(self.reasons), "roots_p": [[float(r.p.real), float(r.p.imag)] for r in self.roots]}


def k_grid(prm: dict, k_max: float) -> np.ndarray:
    return np.linspace(prm["k_min"], k_max, prm["n_k"])


def _axis_bracket(system, V, Sa: Spectrum, Sb: Spectrum, j: int, prm: dict, budget: Budget):
    """Interval in which branch j passes between the real axis and the upper half-plane with G >= 0 at the oscillatory
    end (G = -k < 0 on the axis): halving to floating-point resolution in k (the zero lies O((k V / (b c))^2) beyond the
    square-root branch point; a fixed depth cannot reach it; every halving is budgeted) until an oscillatory point with
    G < 0 is found. Returns the oscillatory bracket (k1, k2) with a sign change of G."""
    b = system.b_ref
    osc_a = Sa.p[j].imag > prm["osc_tol"] * abs(Sa.p[j])
    k_r, k_o = (Sb.k, Sa.k) if osc_a else (Sa.k, Sb.k)
    while abs(k_o - k_r) > 4 * np.finfo(float).eps * max(abs(k_o), abs(k_r)):
        km = 0.5 * (k_r + k_o)
        Sk, q = _branch_at(system, V, Sa, Sb, j, km, prm, budget)
        z = Sk.p[q]
        if not z.imag > prm["osc_tol"] * max(abs(z), 1e-300):
            k_r = km
        elif z.imag * b / V - km < 0:
            return (km, k_o) if km < k_o else (k_o, km)
        else:
            k_o = km
    raise SpectrumError("axis root not separated from the axis at floating-point resolution in k")


def consistent_set(system, V: float, k_max: float, prm: dict | None = None, budget: Budget | None = None) -> ConsistentSet:
    """All consistent oscillatory p-k roots at V, label-free (module docstring item 4)."""
    prm = dict(DEFAULTS, **(prm or {}))
    budget = budget or Budget(prm["max_evals"])
    b = system.b_ref
    reasons: list[str] = []
    grid = k_grid(prm, k_max)
    kb = k_branches(system, V, grid, prm, budget)
    ks, P = kb.k, kb.P
    G = P.imag * b / V - ks[:, None]
    upper = P.imag > prm["osc_tol"] * np.maximum(np.abs(P), 1e-300)
    bad = {}
    for i, js in kb.bad:
        for j in js:
            bad.setdefault(j, set()).add(i)
    roots: list[CRoot] = []
    tol = lambda kk: prm["tol_abs"] + prm["tol_rel"] * kk          # noqa: E731
    for j in range(P.shape[1]):
        if not upper[:, j].any():
            continue
        if upper[0, j] and G[0, j] < 0:
            reasons.append(f"branch {j}: G < 0 at the lower grid end k={ks[0]:.4g} (a root may lie below k_min)")
        if upper[-1, j] and G[-1, j] >= 0:
            reasons.append(f"branch {j}: G >= 0 at the grid end k={ks[-1]:.4g} (a root may lie above k_max)")
        zj = []
        seg_axis_k = float("nan")                       # axis meeting point of the current upper segment (if any)
        seg_first = True                                # no zero found yet on the current upper segment
        for i in range(len(ks) - 1):
            ua, ub = upper[i, j], upper[i + 1, j]
            if not ua and not ub:
                continue
            Sa, Sb_ = kb.spectra[i], kb.spectra[i + 1]
            if ua != ub:                                 # branch reaches / leaves the real axis inside the interval
                if ub:                                   # a segment begins at the axis
                    seg_axis_k, seg_first = float(ks[i]), True
                g_osc = G[i, j] if ua else G[i + 1, j]
                if g_osc < 0:
                    continue
                if i in bad.get(j, ()):
                    reasons.append(f"branch {j}: meets the real axis in the uncertified interval k={ks[i]:.4g}")
                    continue
                try:
                    lo, hi = _axis_bracket(system, V, Sa, Sb_, j, prm, budget)
                except (SpectrumError, ValueError, RuntimeError) as e:
                    reasons.append(f"branch {j}: meets the real axis near k={ks[i]:.4g} with G >= 0; root not located ({e})")
                    continue
            else:
                ga, gb = G[i, j], G[i + 1, j]
                if ga * gb > 0 or (ga == 0 and i > 0):   # a node zero is taken from the interval it ends
                    continue
                if i in bad.get(j, ()):
                    reasons.append(f"branch {j}: sign change of G inside the uncertified interval k={ks[i]:.4g}..{ks[i + 1]:.4g}")
                    continue
                lo, hi = ks[i], ks[i + 1]

            def Gk(kk, Sa=Sa, Sb_=Sb_, j=j):
                Sk, q = _branch_at(system, V, Sa, Sb_, j, kk, prm, budget)
                return Sk.p[q].imag * b / V - kk

            try:
                glo = G[i, j] if lo == ks[i] else Gk(lo)
                ghi = G[i + 1, j] if hi == ks[i + 1] else Gk(hi)
                kc = hi if ghi == 0 else lo if glo == 0 else brentq(Gk, lo, hi, xtol=XTOL_K,
                                                                    rtol=4 * np.finfo(float).eps, maxiter=200)
                Sk, q = (kb.spectra[i + 1], j) if kc == ks[i + 1] else (kb.spectra[i], j) if kc == ks[i] else \
                    _branch_at(system, V, Sa, Sb_, j, kc, prm, budget)
            except (SpectrumError, ValueError, RuntimeError) as e:
                reasons.append(f"branch {j}: bracket k={lo:.6g}..{hi:.6g} not resolved ({e})")
                continue
            pc = complex(Sk.p[q])
            if abs(pc.imag * b / V - kc) > tol(kc) or Sk.residual[q] > prm["res_max"]:
                reasons.append(f"branch {j}: root at k={kc:.6g} fails the consistency / residual gate")
                continue
            dpdk = abs(P[i + 1, j] - P[i, j]) / max(ks[i + 1] - ks[i], 1e-300)
            is_axis = bool(seg_first and np.isfinite(seg_axis_k))
            zj.append(CRoot(pc, float(pc.imag * b / V), j, 1 if ghi > glo else -1, 0, Sk.X[:, q].copy(),
                            float(Sk.residual[q]), float(Sk.kappa[q]), float(Sk.delta[q] + dpdk * tol(kc)),
                            axis=is_axis, axis_k=seg_axis_k if is_axis else float("nan")))
            seg_first = False
            if ua and not ub:                            # the segment ends at the axis
                seg_axis_k, seg_first = float("nan"), True
        for r_, z in enumerate(sorted(zj, key=lambda z: z.k)):
            z.rank = r_
        roots += zj
    S0 = spectrum(system, V, K_FLOOR, budget, prm["osc_tol"])
    # SR-004 (OI-67): the k -> 0 real roots by certified inclusion (the same function as the stability record); an
    # undecidable eigenvalue that can be unstable makes the census incomplete (a certainly stable one cannot change any
    # stability statement)
    ax = axis_census(system, V, K_FLOOR, S=S0)
    real = sorted(float(z.real) for z, c in zip(ax.p, ax.cls) if c == REAL)
    for z, c, st in zip(ax.p, ax.cls, ax.stable):
        if c == UNRESOLVED and z.imag >= 0 and not st:
            reasons.append(f"k->0 eigenvalue {z:.6g}: real / oscillatory character not certified and not certainly stable")
    for a in range(len(roots)):
        for c in range(a + 1, len(roots)):
            if abs(roots[a].p - roots[c].p) <= roots[a].delta + roots[c].delta:
                reasons.append(f"roots {roots[a].p:.6g} and {roots[c].p:.6g} are numerically indistinguishable")
    return ConsistentSet(float(V), roots, real, static_unstable_count(system, V), not reasons, reasons, float(k_max),
                         float(grid[1]))


# ------------------------------------------------------------------------------------------------ 5 transitions
@dataclass
class Transition:
    kind: str                # CERTIFIED / FOLD_DEATH / FOLD_BIRTH / UNRESOLVED
    pairs: list              # (index in Sa, index in Sb) certified
    fold: tuple | None = None    # (i, j) indices of the fold pair in Sa (death) or Sb (birth)
    reason: str = ""


def _adjacent_fold_pairs(S: ConsistentSet) -> list[tuple[int, int]]:
    out = []
    for a, ra in enumerate(S.roots):
        for c, rc in enumerate(S.roots):
            if a < c and ra.branch == rc.branch and abs(ra.rank - rc.rank) == 1 and ra.slope == -rc.slope:
                out.append((a, c))
    return out


def _is_entry_root(S: ConsistentSet, i: int) -> bool:
    """Root i of S lies at the census domain's lower edge: it is the first zero of an upper segment that meets the real
    axis inside the FIRST grid interval [k_min, k_1] (it entered / leaves the domain k >= k_min through that edge as V
    changes; below k_min the k -> 0 problem represents it)."""
    r = S.roots[i]
    return bool(r.axis and np.isfinite(r.axis_k) and r.axis_k < S.k_first)


def transition(Sa: ConsistentSet, Sb: ConsistentSet, pred: np.ndarray | None = None) -> Transition:
    """Classify the change of the consistent set from V_a to V_b (module docstring item 5). Events (each needs every
    other root matched certified, and a unique explanation): FOLD_DEATH / FOLD_BIRTH (count change 2: adjacent zeros of
    G on one branch with opposite slopes), DOMAIN_EXIT / DOMAIN_ENTRY (count change 1: a root at the census domain's
    lower edge k_min, see _is_entry_root)."""
    if not (Sa.complete and Sb.complete):
        return Transition("UNRESOLVED", [], reason="consistent set incomplete at "
                          + ", ".join(f"V={S.V:.6g}" for S in (Sa, Sb) if not S.complete))
    na, nb = len(Sa.roots), len(Sb.roots)
    pa, pb = Sa.p, Sb.p
    da = np.array([r.delta for r in Sa.roots])
    db = np.array([r.delta for r in Sb.roots])
    pr = None if pred is None else np.asarray(pred, complex)
    if na == nb:
        m = match(pa, pb, da, db, pr)
        pairs = [(a, int(m.perm[a])) for a in range(na) if m.certified[a]]
        if m.ok:
            return Transition("CERTIFIED", pairs)
        return Transition("UNRESOLVED", pairs, reason=f"{na - len(pairs)} root(s) not matched certified")
    expl = []

    def survivors_a(drop: tuple, kind: str):
        keep = [a for a in range(na) if a not in drop]
        m = match(pa[keep], pb, da[keep], db, None if pr is None else pr[keep], extra_a=pa[list(drop)])
        if m.ok:
            expl.append(Transition(kind, [(keep[t], int(m.perm[t])) for t in range(len(keep))], drop))

    def survivors_b(drop: tuple, kind: str):
        keep = [c for c in range(nb) if c not in drop]
        m = match(pa, pb[keep], da, db[keep], pr, extra_b=pb[list(drop)])
        if m.ok:
            expl.append(Transition(kind, [(a, keep[int(m.perm[a])]) for a in range(na)], drop))

    if na - nb == 2:
        for fp in _adjacent_fold_pairs(Sa):
            survivors_a(fp, "FOLD_DEATH")
    elif nb - na == 2:
        for fp in _adjacent_fold_pairs(Sb):
            survivors_b(fp, "FOLD_BIRTH")
    elif na - nb == 1:
        for i in range(na):
            if _is_entry_root(Sa, i):
                survivors_a((i,), "DOMAIN_EXIT")
    elif nb - na == 1:
        for i in range(nb):
            if _is_entry_root(Sb, i):
                survivors_b((i,), "DOMAIN_ENTRY")
    if len(expl) == 1:
        return expl[0]
    return Transition("UNRESOLVED", [], reason=f"root count {na} -> {nb}: {len(expl)} event explanations")


# ------------------------------------------------------------------------------------------------ 6 sweep / columns
@dataclass
class Row:
    V: float
    S: ConsistentSet
    ids: list                # root id of each root of S
    cols: list               # per column: root id or None
    status: list             # per column: CERTIFIED / S_CURVE / FOLD_TERMINATED / LOST / UNRESOLVED_INIT / REAL
    note: str = ""


@dataclass
class ContinuationResult:
    rows: list
    events: list             # dicts: kind, V_interval, ids, columns
    steps: list              # dicts as PKSweep.steps: V, why, status, notes
    evals: int
    budget_exhausted: bool
    params: dict

    @property
    def V(self) -> np.ndarray:
        return np.array([r.V for r in self.rows])


def _attach(refs_p: np.ndarray, S: ConsistentSet) -> list:
    """Certified attachment of the initial references (one per column) to roots of S (rectangular: each reference's
    nearest root must be unique and mutual with rho < 1 against the separations of S)."""
    out = []
    p = S.p
    s_ref = _separation(refs_p, np.zeros(0))
    s_root = _separation(p, np.zeros(0)) if len(p) else np.zeros(0)
    for q, z in enumerate(refs_p):
        if len(p) == 0:
            out.append(None)
            continue
        d = np.abs(p - z)
        i = int(np.argmin(d))
        out.append(i if d[i] < 0.5 * min(s_root[i], s_ref[q]) else None)
    used = [i for i in out if i is not None]
    if len(used) != len(set(used)):
        out = [None if out.count(i) > 1 else i for i in out]
    return out


def continue_sweep(system, Vs, initial, k_max: float, prm: dict | None = None) -> ContinuationResult:
    """Certified continuation of the consistent-root set over increasing Vs with n columns initialised from
    ``initial`` = [(k, x, p)] at Vs[0] (module docstring item 6)."""
    prm = dict(DEFAULTS, **(prm or {}))
    budget = Budget(prm["max_evals"])
    Vs = np.sort(np.asarray(Vs, float))
    ncol = len(initial)
    next_id = [0]

    def new_ids(n):
        out = list(range(next_id[0], next_id[0] + n))
        next_id[0] += n
        return out

    events, steps = [], []
    born_with: dict[int, int] = {}
    born_V: dict[int, float] = {}
    exhausted = False
    try:
        S0 = consistent_set(system, Vs[0], k_max, prm, budget)
    except BudgetExceeded:
        S0, exhausted = None, True
    if S0 is None:
        return ContinuationResult([], [], [{"V": float(Vs[0]), "why": "budget", "status": "unresolved:budget exhausted",
                                            "notes": []}], budget.used, True, prm)
    ids0 = new_ids(len(S0.roots))
    refs_p = np.array([complex(p) for (_, _, p) in initial])
    att = _attach(refs_p, S0) if S0.complete else [None] * ncol
    cols = [ids0[i] if i is not None else None for i in att]
    status = ["CERTIFIED" if c is not None else "UNRESOLVED_INIT" for c in cols]
    if any(c is None for c in cols):
        steps.append({"V": float(Vs[0]), "why": "initial attachment", "status": "unresolved:initial references not "
                      "attached certified to the consistent set" + ("" if S0.complete else " (set incomplete)"),
                      "notes": S0.reasons[:5]})
    rows = [Row(float(Vs[0]), S0, ids0, cols, status)]
    hist: dict[int, list] = {i: [(float(Vs[0]), S0.roots[t].p)] for t, i in enumerate(ids0)}

    def predict(row: Row, Vb: float):
        out = []
        for t, i in enumerate(row.ids):
            h = hist.get(i, [])
            if len(h) >= 2 and h[-1][0] != h[-2][0]:
                (V1, p1), (V2, p2) = h[-2], h[-1]
                out.append(p2 + (p2 - p1) * (Vb - V2) / (V2 - V1))
            else:
                out.append(row.S.roots[t].p)
        return np.array(out, complex)

    def apply(row: Row, Sb: ConsistentSet, tr: Transition) -> Row:
        ids_b: list = [None] * len(Sb.roots)
        for a, c in tr.pairs:
            ids_b[c] = row.ids[a]
        died = []
        if tr.kind == "FOLD_DEATH":
            died = [row.ids[tr.fold[0]], row.ids[tr.fold[1]]]
            events.append({"kind": "FOLD_DEATH", "V_interval": [row.V, Sb.V], "ids": died})
        if tr.kind == "FOLD_BIRTH":
            i, j = tr.fold
            a, c = new_ids(2)
            ids_b[i], ids_b[j] = a, c
            born_with[a], born_with[c] = c, a
            born_V[a] = born_V[c] = Sb.V
            events.append({"kind": "FOLD_BIRTH", "V_interval": [row.V, Sb.V], "ids": [a, c]})
        exited = []
        if tr.kind == "DOMAIN_EXIT":
            exited = [row.ids[tr.fold[0]]]
            events.append({"kind": "DOMAIN_EXIT", "V_interval": [row.V, Sb.V], "ids": exited})
        if tr.kind == "DOMAIN_ENTRY":
            ids_b[tr.fold[0]] = new_ids(1)[0]
            events.append({"kind": "DOMAIN_ENTRY", "V_interval": [row.V, Sb.V], "ids": [ids_b[tr.fold[0]]]})
        for t in range(len(ids_b)):
            if ids_b[t] is None:
                ids_b[t] = new_ids(1)[0]                 # unmatched root of an UNRESOLVED transition: new identity
        alive = set(ids_b)
        cols_b, st_b = list(row.cols), list(row.status)
        for q, cid in enumerate(row.cols):
            if cid is None:
                continue
            if cid in alive:
                st_b[q] = "CERTIFIED"
                continue
            if cid in died:
                partner = died[1] if died[0] == cid else died[0]
                c_new = born_with.get(partner)
                taken = {c for qq, c in enumerate(cols_b) if qq != q}
                if c_new is not None and c_new in alive and c_new not in taken:
                    cols_b[q], st_b[q] = c_new, "S_CURVE"
                    events.append({"kind": "S_CURVE", "column": q, "V_interval": [born_V[partner], Sb.V],
                                   "ids": [cid, partner, c_new]})
                else:
                    cols_b[q], st_b[q] = None, "FOLD_TERMINATED"
                    events.append({"kind": "FOLD_TERMINATED", "column": q, "V_interval": [row.V, Sb.V], "ids": [cid]})
            elif cid in exited:                          # left the census domain at k_min: k -> 0 domain (OI-27)
                cols_b[q], st_b[q] = None, "LEFT_DOMAIN"
                events.append({"kind": "LEFT_DOMAIN", "column": q, "V_interval": [row.V, Sb.V], "ids": [cid]})
            else:
                cols_b[q], st_b[q] = None, "LOST"
        for t, i in enumerate(ids_b):
            hist.setdefault(i, []).append((Sb.V, Sb.roots[t].p))
        return Row(Sb.V, Sb, ids_b, cols_b, st_b)

    def advance(row: Row, Vb: float, depth: int) -> list:
        Sb = consistent_set(system, Vb, k_max, prm, budget)
        tr = transition(row.S, Sb, predict(row, Vb))
        if tr.kind != "UNRESOLVED":
            return [apply(row, Sb, tr)]
        # no-progress rule: bisection cannot complete a set at its own velocity, so an incomplete set is not bisected
        if depth < prm["max_depth"] and Sb.complete and row.S.complete:
            Vm = 0.5 * (row.V + Vb)
            left = advance(row, Vm, depth + 1)
            return left + advance(left[-1], Vb, depth + 1)
        new = apply(row, Sb, tr)
        lost = [q for q in range(ncol) if row.cols[q] is not None and new.cols[q] is None]
        steps.append({"V": float(Vb), "why": tr.reason, "status": f"unresolved:{tr.reason}",
                      "notes": [f"column {q} lost" for q in lost] + Sb.reasons[:5]})
        return [new]

    try:
        for Vb in Vs[1:]:
            rows.extend(advance(rows[-1], float(Vb), 0))
    except BudgetExceeded:
        exhausted = True
        last = rows[-1]
        steps.append({"V": float(last.V), "why": "budget", "status": f"unresolved:work limit reached "
                      f"({budget.max_evals} spectra) after V={last.V:.6g}", "notes": []})
    return ContinuationResult(rows, events, steps, budget.used, exhausted, prm)


# ------------------------------------------------------------------------------------------------ crossings
class _NotCertified(RuntimeError):
    pass


def continuation_crossings(system, sweep, xtol: float = 1e-12, g_noise: float = 0.0) -> list[dict]:
    """g = 0 crossings of the certified columns of a continuation sweep (replaces pk_flutter_points there).

    A crossing is a sign change of g between two consecutive rows on which the column sits on the SAME root identity
    (an S-curve transfer row is excluded: the column moved to another sheet of its solution curve, which is not a
    continuous crossing in V; the label-free census carries the stability statement there). g(V) inside the bracket
    is the column root continued from the bracket's lower row by a certified transition; Brent in V. If any
    evaluation is not certified the crossing is reported UNREFINED (linear interpolation of g, flagged), never by a
    proximity fallback."""
    from .pk_solver import PKPoint
    res = sweep.cont_result
    prm = res.params
    budget = Budget(prm["max_evals"])
    b = system.b_ref
    out = []
    rows = res.rows
    for i in range(len(rows) - 1):
        ra, rb = rows[i], rows[i + 1]
        for q in range(len(ra.cols)):
            ca, cb = ra.cols[q], rb.cols[q]
            if ca is None or cb is None or ca != cb:
                continue                                 # identity not continuous on this interval (transfer / lost)
            pa = ra.S.roots[ra.ids.index(ca)].p
            pb = rb.S.roots[rb.ids.index(cb)].p
            ga, gb = 2 * pa.real / pa.imag, 2 * pb.real / pb.imag
            if ga * gb > 0 or ga == gb or max(abs(ga), abs(gb)) <= g_noise:
                continue
            ia = ra.ids.index(ca)

            def root_at(V, ra=ra, ia=ia):
                S = consistent_set(system, V, ra.S.k_max, prm, budget)
                tr = transition(ra.S, S)
                for a_, c_ in tr.pairs:
                    if a_ == ia and tr.kind == "CERTIFIED":
                        return S.roots[c_]
                raise _NotCertified(f"V={V:.6g}: {tr.kind} {tr.reason}")

            def g_of(V):
                r = root_at(V)
                return 2 * r.p.real / r.p.imag

            refined, why = True, ""
            try:
                Vf = brentq(g_of, ra.V, rb.V, xtol=xtol * ra.V, rtol=4 * np.finfo(float).eps, maxiter=200)
                r = root_at(Vf)
                pt = PKPoint(float(Vf), complex(r.p), float(r.k), r.x, True, 0, "sr003:certified crossing",
                             float(r.residual), True, float("nan"), [])
            except (_NotCertified, BudgetExceeded, ValueError, RuntimeError) as e:
                refined, why = False, str(e)
                Vf = ra.V + (rb.V - ra.V) * ga / (ga - gb)
                pt = PKPoint(float(Vf), complex(np.nan, np.nan), float("nan"), np.full(system.M.shape[0], np.nan, complex),
                             False, 0, f"sr003:crossing not refined ({why})", float("nan"), True, float("nan"), [])
            out.append({"method": "p-k", "branch": q, "V": float(Vf), "k": pt.k, "omega": pt.omega, "x": pt.x,
                        "direction": "onset" if ga < 0 < gb else "recovery", "point": pt,
                        "bracket_V": (ra.V, rb.V), "refined": refined, "certified": refined, "note": why})
    _ = b
    return sorted(out, key=lambda d: d["V"])
