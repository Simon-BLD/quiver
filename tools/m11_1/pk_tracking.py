"""M11.1 CP-007 PROTOTYPE (non-frozen; not used by any production path): joint p-k root tracking and label-free
stability counting. It uses the frozen building blocks read-only (`pk_eigensystem`, `K_FLOOR`, `mac`, the exact
static criterion) and changes nothing in `src/`. It is the executable form of CP-007 design note §5 (5a-5g), refined
in M11.1, and the reference implementation for the source revision proposal SR-002 (docs/change_proposals/
CP-007_revision_M11_1.md). Equations (formulation Eq. 4.1):

  F(p; V, k) x = [M p^2 + (B - q b/(V k) Q_I(k)) p + (K - q Q_R(k))] x = 0,   consistency  k = Im p * b / V.

5a  Candidate set at (V, k): every QEP eigenpair. M11.2 revision: for a real QEP (the p-k case) the companion
    pencil is factorised by the REAL QZ algorithm and an eigenvalue is real BY STRUCTURE when it comes from a 1 x 1
    block of the real generalised Schur form (Im exactly 0); |Im p| <= osc_tol |p| is also REAL (near-coalescence
    convention, OI-59 route 2), else the upper-half-plane member of the pair. Every real candidate must pass the
    backward-error gate of its realified eigenpair, and the set must be complete (2n finite eigenvalues, adjacent
    conjugate pairs); otherwise CandidateSetError (step UNRESOLVED / census INCOMPLETE). The M11.1 rule 'no computed
    conjugate partner => real' is withdrawn (absence of a partner alone is not proof of realness). Each candidate
    carries its backward error and the Wilkinson factor of the scaled AND normalised companion pencil (A, E)
    (p = gam mu, gam = sqrt(||K|| / ||M||), coefficients times delta = 2 / (||K|| + gam ||B||), Fan, Lin & Van Dooren
    2004; M11.2: delta was missing in M11.1):  kappa = ||y|| ||x|| / |y^H E x|  (>= 1 / ||E||, ||E|| <= 2 with
    delta), from the left / right eigenvectors of the pencil itself (no nearest-value pairing). It diverges ONLY near a defective (coalescing)
    eigenvalue. (M11.1: the relative normwise number (||A|| + |p| ||E||) kappa / |p| (Tisseur 2000) was tried first;
    its 1/|p| factor flags every real root approaching p = 0 at divergence - an artefact for identity decisions.)
5b  Score of reference q (x_q, predicted p^_q) against candidate j:
        s = MAC_W(x_q, x_j) - w_re |Re p_j - Re p^_q| / sig_re - w_im |Im p_j - Im p^_q| / sig_im,
    sig = max(|last accepted change of that component|, floor_rel |p_q|). Real <-> oscillatory pairing is forbidden
    unless the reference lies within split_frac |p| of the real axis (pair split / merge).
5c  Joint one-to-one assignment (Hungarian, scipy linear_sum_assignment) of ALL references at the same k; margin =
    best total - EXACT second-best total (best with one assigned edge forbidden, maximised over the edges; every
    other assignment omits at least one edge of the best one). More references than admissible candidates:
    explicit CANDIDATE_DEFICIT, never a forced choice.
5d  Corrector for root r: phi_r(k) = Im p_r(k) b/V - k with p_r(k) = the candidate ASSIGNED to r at k. Fixed point
    first; else a k scan, brackets only where the assigned candidate keeps its IDENTITY between neighbouring scan
    points (neighbour matching by the same score, margin >= m_min), then Brent. Acceptance gates after Brent:
    consistency |phi| <= tol_abs + tol_rel k, backward error <= res_max, identity unchanged. Otherwise
    NOT_CONVERGED (never converged=True). Real references: the k -> 0 convention (evaluation at K_FLOOR), flagged
    non-oscillatory, never a damping value (OI-27).
5e  Step uniqueness gate: two accepted roots closer than eps |p| (any class) -> DUPLICATE; the step is not accepted.
5f  Ambiguity: margin < m_min or kappa > kappa_max -> AMBIGUOUS_IDENTITY (labels are conventions there; the
    label-free count decides stability statements).
5g  Label-free count (`consistent_roots`): all consistent oscillatory roots at V from continuous candidate branches
    on a k grid, plus the real roots at K_FLOOR and the exact static count. COMPLETE only if the eigenvalue count is
    conserved at every grid point, every neighbour matching is unambiguous, no branch begins / ends with phi >= 0,
    phi >= 0 at the lower and phi < 0 at the upper grid end, and every bracketed root passes the consistency and
    residual gates; otherwise INCOMPLETE and no stability count is claimed. COMPLETE is a statement AT THE GRID
    RESOLUTION: an even number of phi zeros (or a tangential touch) inside one grid interval is not seen (review
    r21 F2); the grid (300 points to k_max in the probes) is part of the census definition.
Budget: every function counts QEP evaluations against `max_evals`; exceeding it gives BUDGET_EXCEEDED.
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.linalg import eig
from scipy.optimize import brentq, linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agard_flutter.mode_tracking import mac  # noqa: E402
from agard_flutter.pk_solver import K_FLOOR  # noqa: E402
from agard_flutter.stability import static_unstable_count  # noqa: E402

NEG = -1e6          # score of a forbidden pairing (finite: linear_sum_assignment needs finite costs)

#: Proposed parameter set (to be fixed by the owner in SR-002 BEFORE any production run; tests pass them explicitly)
DEFAULTS = dict(osc_tol=1e-9, w_re=0.5, w_im=0.5, floor_rel=0.02, split_frac=0.05, m_min=0.05, kappa_max=1e6,
                eps_dup=1e-7, re_tol=1e-9, res_max=1e-8, tol_abs=1e-12, tol_rel=1e-11, max_evals=2000, n_scan=81, jump_depth=12)


class Budget:
    def __init__(self, max_evals: int):
        self.max_evals, self.used = int(max_evals), 0

    def take(self, n: int = 1) -> None:
        self.used += n
        if self.used > self.max_evals:
            raise BudgetExceeded(self.used)


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Candidate:
    p: complex
    x: np.ndarray
    real: bool
    residual: float
    kappa: float


@dataclass
class Ref:
    """Reference of one tracked root: last accepted (k, x, p) and the previous accepted p (for the predictor)."""
    k: float
    x: np.ndarray
    p: complex
    p_prev: complex | None = None

    @property
    def real(self) -> bool:
        return self.k == 0.0

    def predicted(self) -> complex:
        return self.p if self.p_prev is None else 2 * self.p - self.p_prev


@dataclass
class Root:
    status: str                    # CONVERGED / NON_OSCILLATORY / NOT_CONVERGED / CANDIDATE_DEFICIT / BUDGET_EXCEEDED /
                                   # CANDIDATE_SET_INCOMPLETE (M11.2)
    p: complex = complex("nan")
    k: float = float("nan")
    x: np.ndarray | None = None
    consistency: float = float("nan")
    residual: float = float("nan")
    method: str = ""
    margin: float = float("nan")
    kappa: float = float("nan")

    @property
    def accepted(self) -> bool:
        return self.status in ("CONVERGED", "NON_OSCILLATORY")


@dataclass
class Step:
    V: float
    roots: list[Root]
    status: str                    # OK / AMBIGUOUS_IDENTITY / DUPLICATE / UNRESOLVED
    notes: list[str] = field(default_factory=list)
    evals: int = 0


# --------------------------------------------------------------------------------------------- 5a candidate set
def qep_matrices(system, V: float, k: float):
    """(M, Beff, Keff) at (V, k) exactly as the frozen pk_eigensystem builds them (read-only re-statement)."""
    q = system.q_inf(V)
    kk = max(k, K_FLOOR)
    Qk = system.Q(kk)
    if not np.all(np.isfinite(Qk)):
        raise FloatingPointError(f"non-finite aerodynamic matrix at k={kk!r}")
    return system.M, system.B - q * system.b_ref / (V * kk) * Qk.imag, system.K - q * Qk.real


class CandidateSetError(RuntimeError):
    """The computed eigenvalue set fails a completeness check (finite count != 2n, or unpaired non-real eigenvalues of
    a real QEP, or a real candidate whose realified eigenpair fails the backward-error gate). Never a silent choice:
    the caller reports the step UNRESOLVED / the census INCOMPLETE (M11.2, brief section 4)."""


def candidates(system, V: float, k: float, prm: dict, budget: Budget | None = None) -> list[Candidate]:
    """5a candidate set (M11.2 revision). Raises CandidateSetError when the set is incomplete.

    Linearisation: Fan, Lin & Van Dooren (2004) scaling p = gam mu, gam = sqrt(||K|| / ||M||), AND the normalisation
    delta = 2 / (||K|| + gam ||B||) of the QEP coefficients (M11.2: the M11.1 prototype omitted delta, which left the
    identity blocks of the companion pencil ~||K|| ~ 1e6 times smaller than the K block; measured on T8 points 19 / 45
    / 54 this raised QEP backward errors from ~1.5e-15 to ~9e-9 and made kappa scale-dependent).
    Realness (M11.2 revision, replaces the M11.1 'no conjugate partner' rule): for a real QEP the pencil is factorised
    by the REAL QZ algorithm; an eigenvalue is real by structure when it comes from a 1 x 1 diagonal block of the real
    generalised Schur form (LAPACK xGGEV returns ALPHAI = 0 exactly), i.e. it is an exact real eigenvalue of a nearby
    real pencil (backward stability of real QZ); non-real eigenvalues come from 2 x 2 blocks as adjacent (Im > 0,
    Im < 0) pairs. A pair with |Im p| <= osc_tol |p| is also treated as real (near-coalescence convention, OI-59
    route 2). Every real candidate is checked by the backward error of its REALIFIED eigenpair (Re p, real x)
    <= res_max; completeness: 2n finite eigenvalues and every Im > 0 eigenvalue followed by its Im < 0 partner."""
    if budget is not None:
        budget.take()
    M, B, K = qep_matrices(system, V, k)
    n = M.shape[0]
    nM, nB, nK = np.linalg.norm(M, 2), np.linalg.norm(B, 2), np.linalg.norm(K, 2)
    gam = np.sqrt(nK / nM) if nM > 0 and nK > 0 else 1.0         # Fan-Lin-Van Dooren scaling p = gam mu
    dlt = 2.0 / (nK + gam * nB) if nK + gam * nB > 0 else 1.0     # ... and coefficient normalisation delta
    real_qep = not (np.iscomplexobj(M) or np.iscomplexobj(B) or np.iscomplexobj(K))
    Z, I = np.zeros((n, n)), np.eye(n)
    A = np.block([[Z, I], [-dlt * K, -dlt * gam * B]])
    E = np.block([[I, Z], [Z, dlt * gam * gam * M]])
    if not real_qep:
        A, E = A.astype(complex), E.astype(complex)
    mu, vl, vr = eig(A, E, left=True, right=True)
    P = gam * mu
    fin = np.isfinite(P)
    if int(fin.sum()) != 2 * n:
        raise CandidateSetError(f"V={V:.6g}, k={k:.6g}: {int(fin.sum())} finite eigenvalues, expected {2 * n}")
    if real_qep:                                        # LAPACK xGGEV: (Im > 0, Im < 0) adjacent pairs, else Im == 0
        j = 0
        while j < 2 * n:
            if P[j].imag == 0:
                j += 1
            elif P[j].imag > 0 and j + 1 < 2 * n and P[j + 1].imag < 0:
                # a 2 x 2 real Schur block gives conjugates to round-off (measured <= 4e-16 relative); osc_tol bounds
                # it without relying on the LAPACK contract alone (local review o1 F1, M11.2)
                if abs(P[j + 1] - np.conj(P[j])) > prm["osc_tol"] * abs(P[j]):
                    raise CandidateSetError(f"V={V:.6g}, k={k:.6g}: adjacent pair {P[j]:.6g}, {P[j + 1]:.6g} is not conjugate")
                j += 2
            else:
                raise CandidateSetError(f"V={V:.6g}, k={k:.6g}: eigenvalue {P[j]:.6g} has no adjacent conjugate partner")
    out = []
    for j in range(2 * n):
        p = complex(P[j])
        structural = real_qep and p.imag == 0.0
        real = structural or abs(p.imag) <= prm["osc_tol"] * max(abs(p), 1e-300)
        if not real and p.imag < 0:
            continue                                     # lower member of a complex pair
        x = vr[:n, j]
        if real:
            # realified eigenvector: rotate the phase so that the real part carries the largest norm, drop Im
            if not structural or np.iscomplexobj(x) and np.any(x.imag != 0):
                u, _, _ = np.linalg.svd(np.column_stack([x.real, x.imag]), full_matrices=False)
                x = u[:, 0]
            x = np.asarray(x.real, float).astype(complex)
        x = x / np.linalg.norm(x)
        pp = complex(p.real, 0.0) if real else complex(p)
        r = (pp * pp * M + pp * B + K) @ x
        res = float(np.linalg.norm(r) / (abs(pp) ** 2 * nM + abs(pp) * nB + nK))
        if real and res > prm["res_max"]:
            raise CandidateSetError(f"V={V:.6g}, k={k:.6g}: real candidate {p:.6g} fails the realified backward-error "
                                    f"gate ({res:.3g} > res_max)")
        y = vl[:, j]
        den = abs(y.conj() @ E @ vr[:, j])
        kap = float(np.linalg.norm(y) * np.linalg.norm(vr[:, j]) / den) if den > 0 else np.inf   # Wilkinson factor
        out.append(Candidate(pp, x, bool(real), res, kap))
    return out


# --------------------------------------------------------------------------------------------- 5b / 5c assignment
def score_matrix(refs: list[Ref], cands: list[Candidate], W, prm: dict) -> np.ndarray:
    S = np.full((len(refs), len(cands)), NEG)
    for q, r in enumerate(refs):
        pr = r.predicted()
        d = abs(r.p - r.p_prev) if r.p_prev is not None else 0.0
        dre = abs(r.p.real - r.p_prev.real) if r.p_prev is not None else 0.0
        dim = abs(r.p.imag - r.p_prev.imag) if r.p_prev is not None else 0.0
        floor = prm["floor_rel"] * max(abs(r.p), 1e-300)
        sre, sim = max(dre, floor), max(dim, floor)
        near_axis = abs(r.p.imag) <= prm["split_frac"] * max(abs(r.p), 1e-300)
        for j, c in enumerate(cands):
            if (c.real != r.real) and not near_axis:
                continue                                 # no silent real <-> oscillatory switch (pair split / merge only)
            S[q, j] = (mac(r.x, c.x, W) - prm["w_re"] * abs(c.p.real - pr.real) / sre
                       - prm["w_im"] * abs(c.p.imag - pr.imag) / sim)
        _ = d
    return S


def assign(S: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Best one-to-one assignment (index[q] = candidate or -1), exact margin to the second-best assignment, and
    feasibility (every reference got an admissible candidate)."""
    nq, nc = S.shape
    if nq == 0:
        return np.zeros(0, int), np.inf, True
    ri, ci = linear_sum_assignment(-S)
    idx = -np.ones(nq, int)
    idx[ri] = ci
    feasible = len(ri) == nq and all(S[q, idx[q]] > NEG / 2 for q in range(nq))
    best = float(S[ri, ci].sum())
    second = -np.inf
    for q, j in zip(ri, ci):                            # exact second best: forbid one edge of the best assignment
        S2 = S.copy()
        S2[q, j] = NEG
        r2, c2 = linear_sum_assignment(-S2)
        if len(r2) == len(ri) and all(S2[a, b] > NEG / 2 for a, b in zip(r2, c2)):
            second = max(second, float(S2[r2, c2].sum()))
    return idx, best - second, feasible


# --------------------------------------------------------------------------------------------- 5d corrector
def _assigned(system, V, k, refs, r, prm, budget):
    c = candidates(system, V, k, prm, budget)
    S = score_matrix(refs, c, system.weight, prm)
    idx, margin, feasible = assign(S)
    j = idx[r]
    if j < 0 or S[r, j] <= NEG / 2:
        return None, c, margin, feasible
    return c[j], c, margin, feasible


def _same_identity(a: Candidate, b: Candidate, ca, cb, W, prm) -> bool:
    """Is candidate b (at k_b) the continuation of a (at k_a)? Neighbour matching of the two candidate sets with the
    5b score (references = candidates at k_a, unit predictor); margin >= m_min required."""
    refs = [Ref(k=0.0 if c.real else 1.0, x=c.x, p=c.p) for c in ca]
    S = score_matrix(refs, cb, W, prm)
    idx, margin, feasible = assign(S)
    ia = next(i for i, c in enumerate(ca) if c is a)
    return feasible and margin >= prm["m_min"] and idx[ia] >= 0 and cb[idx[ia]] is b


def solve_root(system, V: float, refs: list[Ref], r: int, prm: dict, budget: Budget) -> Root:
    b = system.b_ref
    ref = refs[r]
    if ref.real:                                         # k -> 0 convention (OI-27): never a damping value
        c, _, margin, feas = _assigned(system, V, K_FLOOR, refs, r, prm, budget)
        if c is None:
            return Root("CANDIDATE_DEFICIT", margin=margin)
        if c.real:
            return Root("NON_OSCILLATORY", c.p, 0.0, c.x, 0.0, c.residual, "k0-convention", margin, c.kappa)
        ref = Ref(k=c.p.imag * b / V, x=c.x, p=c.p)      # pair merge: continue as oscillatory
    k = max(ref.k, K_FLOOR) if ref.k > 0 else max(ref.p.imag * b / V, K_FLOOR)

    def accept(kk, c, method, margin):
        phi = c.p.imag * b / V - kk
        ok = abs(phi) <= prm["tol_abs"] + prm["tol_rel"] * kk and c.residual <= prm["res_max"] and not c.real
        return Root("CONVERGED" if ok else "NOT_CONVERGED", c.p, float(c.p.imag * b / V), c.x, abs(phi), c.residual,
                    method, margin, c.kappa)

    # fixed point with joint assignment at every evaluation
    for it in range(60):
        c, cs_k, margin, feas = _assigned(system, V, k, refs, r, prm, budget)
        if c is None:
            break                                        # iterate left the branch's k domain: go to the scan
        if c.real:
            # pair merged onto the axis: a real root is evaluated ONLY by the k -> 0 convention (at K_FLOOR, like a
            # real reference), so that the 5e duplicate gate compares eigenvalues of the same QEP (review r21 F3)
            c0, _, margin0, _ = _assigned(system, V, K_FLOOR, refs, r, prm, budget)
            if c0 is not None and c0.real:
                return Root("NON_OSCILLATORY", c0.p, 0.0, c0.x, 0.0, c0.residual, "assigned-real (k0-convention)",
                            margin0, c0.kappa)
            return Root("NOT_CONVERGED", method="assigned real at the trial k but not at K_FLOOR")
        kn = c.p.imag * b / V
        if abs(kn - k) <= prm["tol_abs"] + prm["tol_rel"] * k:
            c2, cs_kn, margin2, _ = _assigned(system, V, kn, refs, r, prm, budget)
            # identity post-check as on the bracket path (5d; review r21 F6)
            if c2 is not None and not c2.real and _same_identity(c, c2, cs_k, cs_kn, system.weight, prm):
                root = accept(kn, c2, "fixed-point", margin2)
                if root.status == "CONVERGED":
                    return root
            break
        k = kn
    # identity-continuous bracketing on a k scan around the reference
    k0 = max(ref.k, ref.p.imag * b / V, K_FLOOR)
    ks = np.linspace(0.5 * k0, 1.5 * k0, prm["n_scan"])
    sel = [_assigned(system, V, kk, refs, r, prm, budget) for kk in ks]
    def phi_of(sel_, kk):
        return (sel_[0].p.imag * b / V - kk) if sel_[0] is not None and not sel_[0].real else np.nan

    def segments(ka, sa, kb, sb, depth):
        """Identity-continuous sub-intervals of [ka, kb] with a sign change of phi. An interval whose end candidates
        are not the same identity contains an assignment jump: it is bisected (at most jump_depth levels, budgeted)
        so that a sign change next to the jump is not lost (OI-59 step 54) and never bracketed ACROSS the jump."""
        fa, fb = phi_of(sa, ka), phi_of(sb, kb)
        if not (np.isfinite(fa) or np.isfinite(fb)):
            return []                                    # no oscillatory candidate at either end: nothing to refine
        if sa[0] is not None and sb[0] is not None and not sa[0].real and not sb[0].real and                 _same_identity(sa[0], sb[0], sa[1], sb[1], system.weight, prm):
            return [(ka, sa, kb, sb)] if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0 else []
        if depth == 0:
            return []
        km = 0.5 * (ka + kb)
        sm = _assigned(system, V, km, refs, r, prm, budget)
        return segments(ka, sa, km, sm, depth - 1) + segments(km, sm, kb, sb, depth - 1)

    if all(sl[0] is None for sl in sel):
        return Root("CANDIDATE_DEFICIT", method="no admissible candidate anywhere on the scan")
    brackets = []
    for i in range(len(ks) - 1):
        brackets += segments(ks[i], sel[i], ks[i + 1], sel[i + 1], prm["jump_depth"])
    if not brackets:
        return Root("NOT_CONVERGED", method="no identity-continuous bracket")
    a_, sa, b_, sb = min(brackets, key=lambda t: abs(0.5 * (t[0] + t[2]) - k0))

    def phi(kk):
        return phi_of(_assigned(system, V, kk, refs, r, prm, budget), kk)

    fa, fb = phi_of(sa, a_), phi_of(sb, b_)
    if fa == 0.0:
        kc = a_
    elif fb == 0.0:
        kc = b_
    else:
        kc = brentq(phi, a_, b_, xtol=prm["tol_abs"], rtol=max(prm["tol_rel"], 4 * np.finfo(float).eps), maxiter=200)
    c, cs, margin, _ = _assigned(system, V, kc, refs, r, prm, budget)
    if c is None or c.real or not _same_identity(sa[0], c, sa[1], cs, system.weight, prm):
        return Root("NOT_CONVERGED", method="identity changed inside the bracket")
    return accept(kc, c, "bracket", margin)


# --------------------------------------------------------------------------------------------- 5e / 5f step
def track_step(system, V: float, refs: list[Ref], prm: dict | None = None) -> Step:
    prm = dict(DEFAULTS, **(prm or {}))
    budget = Budget(prm["max_evals"])
    notes: list[str] = []
    try:
        roots = [solve_root(system, V, refs, r, prm, budget) for r in range(len(refs))]
    except BudgetExceeded as e:
        return Step(V, [Root("BUDGET_EXCEEDED") for _ in refs], "UNRESOLVED", [f"budget exceeded ({e.args[0]} evals)"],
                    budget.used)
    except CandidateSetError as e:                      # incomplete candidate set: never a silent choice (M11.2)
        return Step(V, [Root("CANDIDATE_SET_INCOMPLETE") for _ in refs], "UNRESOLVED", [str(e)], budget.used)
    if any(not rt.accepted for rt in roots):
        return Step(V, roots, "UNRESOLVED", [f"root {i}: {rt.status} ({rt.method})" for i, rt in enumerate(roots)
                                             if not rt.accepted], budget.used)
    for i, j in itertools.combinations(range(len(roots)), 2):
        if abs(roots[i].p - roots[j].p) <= prm["eps_dup"] * max(abs(roots[i].p), 1e-300):
            return Step(V, roots, "DUPLICATE", [f"roots {i} and {j} converged to the same eigenvalue"], budget.used)
    status = "OK"
    for i, rt in enumerate(roots):
        if rt.margin < prm["m_min"] or rt.kappa > prm["kappa_max"]:
            status = "AMBIGUOUS_IDENTITY"
            notes.append(f"root {i}: margin {rt.margin:.3g}, kappa {rt.kappa:.3g}")
    return Step(V, roots, status, notes, budget.used)


def next_refs(refs: list[Ref], step: Step) -> list[Ref]:
    return [Ref(k=rt.k if rt.status == "CONVERGED" else 0.0, x=rt.x, p=rt.p, p_prev=r.p) for r, rt in zip(refs, step.roots)]


# --------------------------------------------------------------------------------------------- 5g label-free count
@dataclass
class Census:
    V: float
    oscillatory: list[complex]           # consistent oscillatory roots (upper half-plane)
    real: list[float]                    # real roots at K_FLOOR (k -> 0 convention; signs exact near 0)
    static_unstable: int                 # exact static criterion (frozen stability.py)
    complete: bool
    reasons: list[str]

    re_tol: float = 1e-9                 # |Re p| <= re_tol |p|: NEUTRAL (round-off sign is never a stability verdict)

    @property
    def n_flutter(self) -> int:
        return sum(1 for p in self.oscillatory if p.real > self.re_tol * abs(p))

    @property
    def n_neutral(self) -> int:
        return sum(1 for p in self.oscillatory if abs(p.real) <= self.re_tol * abs(p))

    @property
    def n_real_unstable(self) -> int:
        return sum(1 for p in self.real if p > 0)


def consistent_roots(system, V: float, k_grid, prm: dict | None = None) -> Census:
    """All consistent oscillatory p-k roots at V found WITHOUT tracked references: candidate branches are continued
    along k_grid by neighbour matching, phi_j(k) = Im p_j(k) b/V - k is bracketed on each continuous branch.
    An exhausted budget gives an INCOMPLETE census (never an exception; review r21 F10)."""
    prm = dict(DEFAULTS, **(prm or {}))
    budget = Budget(prm["max_evals"])
    try:
        return _consistent_roots(system, V, k_grid, prm, budget)
    except BudgetExceeded as e:
        return Census(V, [], [], static_unstable_count(system, V), False, [f"budget exceeded ({e.args[0]} evals)"],
                      prm["re_tol"])
    except CandidateSetError as e:                      # M11.2: an incomplete candidate set is never counted
        return Census(V, [], [], static_unstable_count(system, V), False, [f"candidate set incomplete: {e}"],
                      prm["re_tol"])


def _consistent_roots(system, V: float, k_grid, prm: dict, budget: Budget) -> Census:
    b = system.b_ref
    ks = np.asarray(k_grid, float)
    reasons: list[str] = []
    C = [candidates(system, V, k, prm, budget) for k in ks]
    # branches: chains of oscillatory candidates matched between neighbouring grid points. A branch may begin or end
    # inside the grid where a complex pair merges from / splits onto the real axis; that is legitimate if the
    # eigenvalue count is conserved (2 N_upper + N_real = 2n at every grid point) and phi < 0 at the open end (phi
    # tends to -k on the axis, so phi > 0 at the last grid point of a branch would leave a root unresolved).
    n2 = 2 * system.M.shape[0]
    complete = True
    for i, Ci in enumerate(C):
        if 2 * sum(not c.real for c in Ci) + sum(c.real for c in Ci) != n2:
            complete = False
            reasons.append(f"k={ks[i]:.4g}: eigenvalue count not conserved (infinite or lost eigenvalues)")
    chains = [[(0, j)] for j, c in enumerate(C[0]) if not c.real]
    for i in range(len(ks) - 1):
        ja = [j for j, c in enumerate(C[i]) if not c.real]
        jb = [j for j, c in enumerate(C[i + 1]) if not c.real]
        refs = [Ref(k=1.0, x=C[i][j].x, p=C[i][j].p) for j in ja]
        S = score_matrix(refs, [C[i + 1][j] for j in jb], system.weight, prm)
        idx, margin, _ = assign(S)
        pairs = [(q, idx[q]) for q in range(len(ja)) if idx[q] >= 0 and S[q, idx[q]] > NEG / 2]
        if len(pairs) != min(len(ja), len(jb)) or (len(pairs) > 0 and margin < prm["m_min"]):
            complete = False
            reasons.append(f"k={ks[i]:.4g}->{ks[i + 1]:.4g}: ambiguous neighbour matching (margin {margin:.3g})")
        nxt = {ja[q]: jb[j] for q, j in pairs}
        for ch in chains:
            if ch[-1][0] == i and ch[-1][1] in nxt:
                ch.append((i + 1, nxt[ch[-1][1]]))
            elif ch[-1][0] == i and C[i][ch[-1][1]].p.imag * b / V - ks[i] >= 0:
                complete = False
                reasons.append(f"branch ends after k={ks[i]:.4g} with phi >= 0: a root may lie before it reaches the axis")
        for j in sorted(set(jb) - set(nxt.values())):
            chains.append([(i + 1, j)])
            if C[i + 1][j].p.imag * b / V - ks[i + 1] >= 0:
                complete = False
                reasons.append(f"branch begins before k={ks[i + 1]:.4g} with phi >= 0: a root may lie after it leaves the axis")
    roots: list[complex] = []
    for ch in chains:
        def phi_at(t):
            g, j = ch[t]
            return C[g][j].p.imag * b / V - ks[g]
        g_first, j_first = ch[0]
        if g_first == 0 and phi_at(0) < 0:
            # lower grid end (review r21 F2): phi -> Im p(0) b / V >= 0 as k -> 0 on an oscillatory branch, so phi < 0
            # at the first grid point means a consistent root may lie below k_min
            complete = False
            reasons.append(f"phi < 0 at the lower grid end k={ks[0]:.4g}: a consistent root may lie below k_min")
        for t in range(len(ch) - 1):
            fa, fb = phi_at(t), phi_at(t + 1)
            if fa * fb > 0:
                continue
            g0, g1 = ch[t][0], ch[t + 1][0]
            ref = C[g0][ch[t][1]]

            def select(kk, ref=ref):
                """The continuation of the bracketed branch at kk (one selector for Brent AND the reported root;
                review r21 F1): best MAC minus relative eigenvalue distance among the oscillatory candidates."""
                cs = [c for c in candidates(system, V, kk, prm, budget) if not c.real]
                if not cs:
                    return None
                return cs[int(np.argmax([mac(ref.x, c.x, system.weight) - abs(c.p - ref.p) / max(abs(ref.p), 1e-300)
                                         for c in cs]))]

            def phi(kk):
                c = select(kk)
                return np.nan if c is None else c.p.imag * b / V - kk
            try:
                kc = ks[g0] if fa == 0 else ks[g1] if fb == 0 else brentq(
                    phi, ks[g0], ks[g1], xtol=prm["tol_abs"], rtol=max(prm["tol_rel"], 4 * np.finfo(float).eps))
            except (ValueError, RuntimeError) as e:
                complete = False
                reasons.append(f"k={ks[g0]:.4g}->{ks[g1]:.4g}: bracket not resolved ({type(e).__name__})")
                continue
            c = select(kc)
            if c is None:                                     # the pair merged onto the axis inside the bracket (F7)
                complete = False
                reasons.append(f"k={kc:.4g}: no oscillatory candidate at the bracketed root")
                continue
            if abs(c.p.imag * b / V - kc) > prm["tol_abs"] + prm["tol_rel"] * kc or c.residual > prm["res_max"]:
                complete = False                              # never report an inconsistent point as a root (F1)
                reasons.append(f"k={kc:.4g}: bracketed point fails the consistency / residual gate")
                continue
            pc = c.p
            if not any(abs(pc - z) <= prm["eps_dup"] * abs(pc) for z in roots):
                roots.append(pc)
    if any(c.p.imag * b / V - ks[-1] >= 0 for c in C[-1] if not c.real):
        complete = False
        reasons.append("phi >= 0 at the grid end: a consistent root may lie above k_max")
    real = sorted(c.p.real for c in candidates(system, V, K_FLOOR, prm, budget) if c.real)
    return Census(V, roots, real, static_unstable_count(system, V), complete, reasons, prm["re_tol"])


# --------------------------------------------------------------------------------------------- OI-57 / OI-58 helpers
def divergence_speeds_closed(system, V_max: float, n: int = 400) -> list[float]:
    """OI-57 correction prototype: the frozen sign test vals[i] * vals[i+1] < 0 misses a root ON a grid node. Here
    a node with det = 0 exactly is a root itself, and a sign change between nonzero neighbours is refined by Brent."""
    def f(V):
        return np.linalg.det(system.K - system.q_inf(V) * system.Q(0.0).real) / np.linalg.det(system.K)
    Vs = np.linspace(V_max / n, V_max, n)
    vals = [f(V) for V in Vs]
    out = [float(V) for V, v in zip(Vs, vals) if v == 0.0]
    for i in range(n - 1):
        if vals[i] != 0.0 and vals[i + 1] != 0.0 and vals[i] * vals[i + 1] < 0:
            out.append(brentq(f, Vs[i], Vs[i + 1], xtol=1e-12 * V_max))
    return sorted(out)


def classify_point(p: complex, k: float, V: float, b_ref: float, osc_tol: float = 1e-9,
                   tol_abs: float = 1e-12, tol_rel: float = 1e-11) -> str:
    """OI-58 correction prototype: the class of a returned p-k point from the eigenvalue itself, never from the
    solver path. Returns OSCILLATORY_CONSISTENT, OSCILLATORY_INCONSISTENT (not a p-k solution: not converged) or
    NON_OSCILLATORY (k -> 0 convention; no damping value)."""
    if abs(p.imag) <= osc_tol * max(abs(p), 1e-300):
        return "NON_OSCILLATORY"
    ok = abs(p.imag * b_ref / V - k) <= tol_abs + tol_rel * max(k, 0.0)
    return "OSCILLATORY_CONSISTENT" if ok else "OSCILLATORY_INCONSISTENT"
