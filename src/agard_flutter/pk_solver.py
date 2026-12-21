"""p-k flutter method (Hassig) with genuinely converged reduced-frequency iteration.

Formulation Eq. (4.1). At airspeed V and real reduced frequency k (k = omega b_ref / V):

    [ M p^2 + (B - q_inf b_ref/(V k) Q_I(k)) p + (K - q_inf Q_R(k)) ] x = 0,
    Q = Q_R + i Q_I,  q_inf = rho V^2 / 2,  p = omega (gamma + i)   [1/s]

The damping term follows from i Q_I x = (Q_I/omega)(i omega x) = (b_ref/(V k)) Q_I x_dot.
Consistency requires k = Im(p) b_ref / V for the tracked root. At a converged point with
Re p = 0 the equation is identical to the harmonic flutter equation, so p-k and k-method
neutral points coincide (verified).

Reported damping: gamma = Re p / Im p, g = 2 gamma (formulation §0), i.e. g ~ 2 zeta for
light damping. Flutter onset: g of a tracked root crosses 0 from - to + with increasing V.

Iteration per root (formulation §4.2):
  1. k0 from the previous converged velocity (or the in-vacuo frequency at the first V);
  2. evaluate Q(k), solve the QEP (companion form);
  3. select the root by correlation with the reference eigenvector (mass-weighted MAC) and
     proximity to the reference eigenvalue (never by frequency ordering);
  4. k_new = Im(p) b_ref / V; converged when |k_new - k| <= tol_abs + tol_rel * k;
  5. under-relaxation is switched on when the update stops contracting; if fixed-point
     iteration still fails, a bracketing (Brent) solve of f(k) = Im p(k) b_ref/V - k is used.
Non-convergence, loss of oscillatory character (Im p -> 0) and doubtful root selection are
returned as flags and are never silently accepted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from .aeroelastic_system import AeroelasticSystem
from .mode_tracking import mac
from .quadratic_eigenvalue import qep_residual, solve_qep

K_FLOOR: float = 1e-8   # [-] lower limit of k in Q(k)/k (Im Q/k ~ ln k as k -> 0)


@dataclass
class PKPoint:
    V: float
    p: complex
    k: float
    x: NDArray[np.complex128]
    converged: bool
    iterations: int
    method: str                     # "fixed-point", "relaxed", "brent", or "failed"
    residual: float                 # QEP residual of the selected pair
    oscillatory: bool               # False if Im p ~ 0 (divergence-type / real root)
    selection_mac: float            # MAC of the selected root with the reference vector
    k_history: list[float] = field(default_factory=list)
    #: SR-010 (M17, Codex review B F3): Im of the selected eigenvalue BEFORE the real-axis projection of the
    #: '...: real root (rejected)' return (p is returned as Re + 0i there); NaN on every other path
    imag_before_projection: float = float("nan")

    @property
    def omega(self) -> float:
        return float(self.p.imag)

    @property
    def gamma(self) -> float:
        # SR-002 (OI-58): never divide by Im p = 0, whatever the flag says
        return float(self.p.real / self.p.imag) if self.oscillatory and self.p.imag != 0 else np.nan

    @property
    def g(self) -> float:
        return 2.0 * self.gamma

    @property
    def freq_hz(self) -> float:
        """Im p / 2 pi [Hz] for oscillatory roots; NaN for non-oscillatory roots (M2b)."""
        return self.omega / (2 * np.pi) if self.oscillatory else float("nan")

    @property
    def root_class(self):
        """Four-way classification (stability.RootClass), M2b."""
        from .stability import RootClass, classify
        if not self.oscillatory:
            return RootClass.UNSTABLE_NONOSCILLATORY if self.p.real > 0 else RootClass.STABLE_NONOSCILLATORY
        return classify(self.p)


def pk_eigensystem(system: AeroelasticSystem, V: float, k: float):
    """QEP matrices at (V, k) and all eigenpairs. Returns (p, X, (M, Beff, Keff))."""
    q = system.q_inf(V)
    kk = max(k, K_FLOOR)
    Qk = system.Q(kk)
    if not np.all(np.isfinite(Qk)):
        raise FloatingPointError(f"non-finite aerodynamic matrix at k={kk!r}")
    Keff = system.K - q * Qk.real
    Beff = system.B - q * system.b_ref / (V * kk) * Qk.imag
    p, X = solve_qep(system.M, Beff, Keff)
    if p.size == 0 or not np.all(np.isfinite(p)):
        raise FloatingPointError(f"invalid QEP eigenvalues at V={V!r}, k={kk!r}")
    return p, X, (system.M, Beff, Keff)


def _select(system, p, X, x_ref, p_ref, osc_tol):
    W = system.weight
    best, best_score, best_mac = None, -np.inf, 0.0
    scale = max(abs(p_ref), 1e-300)
    for j in range(len(p)):
        if p[j].imag < -osc_tol * scale:          # use the upper half-plane member of each pair
            continue
        m = mac(x_ref, X[:, j], W)
        score = m - 0.5 * abs(p[j] - p_ref) / scale
        if score > best_score:
            best, best_score, best_mac = j, score, m
    return best, best_mac


def pk_solve(system: AeroelasticSystem, V: float, k0: float, x_ref: NDArray, p_ref: complex,
             tol_abs: float = 1e-12, tol_rel: float = 1e-11, max_iter: int = 200,
             osc_tol: float = 1e-9) -> PKPoint:
    """Converged p-k solution of one tracked root at airspeed V [m/s].

    Parameters
    ----------
    k0 : initial reduced frequency [-]
    x_ref, p_ref : reference eigenvector and eigenvalue [1/s] used for root selection (kept fixed
        during the iteration so that the selection cannot drift)
    tol_abs, tol_rel : convergence |dk| <= tol_abs + tol_rel * k
    osc_tol : roots with Im p <= osc_tol * |p_ref| are treated as non-oscillatory
    """
    if not V > 0:
        raise ValueError("p-k requires V > 0 [m/s]")
    b = system.b_ref
    hist = [float(k0)]

    def evaluate(k):
        p, X, mats = pk_eigensystem(system, V, k)
        j, m = _select(system, p, X, x_ref, p_ref, osc_tol)
        return p[j], X[:, j], mats, m

    def accepted(kf, label, n_it=max_iter, consistency=True):
        """SR-002 (OI-58, CP-007 5d): a returned root is accepted only if the eigenvalue selected AT kf is oscillatory
        (every return path; the fixed-point return re-evaluates at the accepted k: review r22 F1) and, on the two
        bracketing paths, p-k consistent with the same gate as the fixed point: Brent also converges onto a
        discontinuity of the selection map (no root there). On the fixed-point path the frozen convergence criterion
        |dk| <= tol at the previous iterate is kept unchanged (consistency=False): applying the phi gate at the
        re-evaluated k there changed frozen M6 baselines (measured in M11.1), which is outside the scope of SR-002.
        An accepted point is constructed exactly as by the frozen code (bitwise identical)."""
        pj, xj, mats, mj = evaluate(kf)
        if pj.imag <= osc_tol * max(abs(p_ref), 1e-300):
            return PKPoint(V, complex(pj.real, 0.0), 0.0, xj, False, n_it, f"{label}: real root (rejected)",
                           qep_residual(*mats, pj, xj), False, mj, hist, imag_before_projection=float(pj.imag)), False
        if consistency and abs(pj.imag * b / V - kf) > tol_abs + tol_rel * kf:
            return None, False
        return PKPoint(V, complex(pj), float(pj.imag * b / V), xj, True, n_it, label,
                       qep_residual(*mats, pj, xj), True, mj, hist), True

    k = float(k0)
    relax = 1.0
    method = "fixed-point"
    prev_dk = np.inf
    for it in range(1, max_iter + 1):
        pj, xj, mats, mj = evaluate(k)
        if pj.imag <= osc_tol * max(abs(p_ref), 1e-300):
            return PKPoint(V, complex(pj), 0.0, xj, False, it, "non-oscillatory",
                           qep_residual(*mats, pj, xj), False, mj, hist)
        k_new = pj.imag * b / V
        dk = k_new - k
        if abs(dk) <= tol_abs + tol_rel * k:
            # re-evaluate at the accepted k so that (p, x, k) are mutually consistent
            k = k_new
            hist.append(k)
            pt, _ = accepted(k, method, it, consistency=False)   # SR-002 (review r22 F1): real-root check only
            return pt                                # frozen point, or a real root (rejected, never converged)
        if abs(dk) > 0.9 * abs(prev_dk) and it > 3 and relax > 0.1:
            relax *= 0.5
            method = "relaxed"
        prev_dk = dk
        k = k + relax * dk
        hist.append(k)

    # Fallback: bracketing solve of f(k) = Im p(k) b/V - k around the last iterate
    def f(kk):
        pj_, _, _, _ = evaluate(kk)
        return pj_.imag * b / V - kk

    lo, hi = 0.5 * k, 1.5 * k
    try:
        for _ in range(20):
            if f(lo) * f(hi) < 0:
                break
            lo, hi = 0.7 * lo, 1.3 * hi
        kf = brentq(f, lo, hi, xtol=tol_abs, rtol=max(tol_rel, 4 * np.finfo(float).eps), maxiter=200)
        pt, ok = accepted(kf, "brent")
        if ok:
            return pt
    except (ValueError, RuntimeError):
        pass
    # M2b: global scan of f(k). A sign change -> solve there (nearest to the last iterate).
    # No sign change anywhere -> no consistent oscillatory p-k solution exists for this root (fold of
    # the p-k solution branch, typical of strongly damped roots): report the k -> 0 evaluation,
    # flagged non-oscillatory and NOT converged, instead of an arbitrary iterate.
    ks = np.geomspace(1e-4, max(4.0 * k, 1.0), 80)
    # SR-010 (M17, C2): the scan never evaluates Q beyond its verified range (no extrapolation, CLAUDE.md M6). The
    # frozen nodes <= k_max are kept unchanged and k_max is appended when nodes were removed; without a declared
    # k range the frozen scan is used as before.
    k_max_q = getattr(system.Q, "k_max", None)
    if k_max_q is not None and ks[-1] > k_max_q:
        ks = ks[ks <= k_max_q]
        if ks.size == 0 or ks[-1] < k_max_q:      # (review B F10: k_max below the first node -> the single node k_max)
            ks = np.append(ks, float(k_max_q))
    fs = np.array([f(kk) for kk in ks])
    idx = [i for i in range(len(ks) - 1) if fs[i] * fs[i + 1] < 0]
    rejected = None
    for i in sorted(idx, key=lambda i: abs(np.log(ks[i] / max(k, 1e-12)))):   # SR-002: every bracket, nearest first
        try:
            kf = brentq(f, ks[i], ks[i + 1], xtol=tol_abs, rtol=max(tol_rel, 4 * np.finfo(float).eps), maxiter=200)
            pt, ok = accepted(kf, "brent-scan")      # inside the try, as the frozen evaluate(kf) (review r22 F4)
        except (ValueError, RuntimeError):
            continue
        if ok:
            return pt
        rejected = rejected or pt
    if rejected is not None:                                # only real roots / jumps: reported, never converged
        return rejected
    if np.all(fs < 0):
        pj, xj, mats, mj = evaluate(K_FLOOR)
        return PKPoint(V, complex(pj), 0.0, xj, False, max_iter, "no consistent k (fold)",
                       qep_residual(*mats, pj, xj), False, mj, hist)
    pj, xj, mats, mj = evaluate(k)
    osc = bool(pj.imag > osc_tol * max(abs(p_ref), 1e-300))  # SR-002: class from the eigenvalue, never assumed
    return PKPoint(V, complex(pj), k, xj, False, max_iter, "failed", qep_residual(*mats, pj, xj),
                   osc, mj, hist)


@dataclass
class PKSweep:
    """p-k sweep. ``points[r]`` is the list of PKPoint of tracked root r along ``V`` (increasing)."""

    V: NDArray[np.float64]
    points: list[list[PKPoint]]
    refinements: int
    warnings: list[str]
    #: SR-002 (M11.2): structured record of every step the frozen bisection left unresolved, {"V", "why", "status",
    #: "notes"} with status "unresolved:<why>" (OI-59: reported, never a silently accepted label)
    steps: list[dict] = field(default_factory=list)
    #: SR-003 (M11.3): label-free consistent-root census per row (pk_continuation.ConsistentSet.summary) and the
    #: continuation record (events, work used, limits). Empty / None when the frozen tracking resolved every step.
    census: list[dict] = field(default_factory=list)
    continuation: dict | None = None
    cont_result: object = field(default=None, repr=False)   # pk_continuation.ContinuationResult (in memory only)

    def array(self, attr: str) -> NDArray:
        """(n_V, n_modes) array of a PKPoint attribute (e.g. 'g', 'omega', 'k')."""
        return np.array([[getattr(self.points[r][i], attr) for r in range(len(self.points))]
                         for i in range(len(self.V))])

    def all_converged(self) -> bool:
        """True if every OSCILLATORY point converged (non-oscillatory roots are flagged separately)."""
        return all(pt.converged for col in self.points for pt in col if pt.oscillatory)

    def non_oscillatory(self) -> list[tuple[int, float]]:
        """(mode, V) of every point whose tracked root lost its oscillatory character (Im p ~ 0).

        For such roots the p-k assumption (real k = Im(p) b/V) does not hold; their values are
        flagged diagnostics and are excluded from damping plots and flutter detection.
        """
        return [(r, pt.V) for r, col in enumerate(self.points) for pt in col if not pt.oscillatory]


def in_vacuo_modes(system: AeroelasticSystem):
    """Undamped structural eigenpairs (rho = 0): omega ascending [rad/s], vectors (n, n)."""
    p, X = solve_qep(system.M, system.B, system.K)
    sel = p.imag > 0
    p, X = p[sel], X[:, sel]
    order = np.argsort(p.imag)
    return p[order], X[:, order]


class _FrozenUnresolved(Exception):
    """SR-003: the frozen per-root tracking left a step unresolved (internal; switches to the certified continuation)."""

    def __init__(self, V: float, why: str):
        super().__init__(V, why)
        self.V, self.why = V, why


def _collapsed(system, pts) -> bool:
    """Two references are the same eigenpair (OI-59 collapse; the frozen duplicate criterion of ``bad``): bisection
    from them cannot separate the roots (no progress). A step the frozen tracking resolved never satisfies it."""
    return any(a.oscillatory and b.oscillatory and abs(a.p - b.p) <= 1e-9 * max(abs(a.p), 1e-300)
               and mac(a.x, b.x, system.weight) > 0.999 for i, a in enumerate(pts) for b in pts[i + 1:])


def pk_sweep(system: AeroelasticSystem, V_values: NDArray, modes: list[int] | None = None,
             mac_min: float = 0.9, max_refine: int = 10, initial: list | None = None,
             continuation: bool | dict = True, progress=None, **solve_kw) -> PKSweep:
    """Tracked p-k sweep over increasing V [m/s] (V > 0).

    Roots are initialised at the first V from the in-vacuo modes (labels = ascending in-vacuo
    frequency, the only place where frequency order is used). Each step uses the previous
    converged (k, x, p) as start and reference. A step is bisected when (i) a solve does not
    converge, (ii) the selection MAC drops below ``mac_min``, or (iii) two tracked roots select
    the same eigenvalue (branch switching). Remaining problems are listed in ``warnings``.

    ``initial`` (M6): optional list of (k, x, p) references at the first V, one per tracked root,
    e.g. from a density continuation at fixed V (``flutter3d.density_continuation``). It replaces the
    in-vacuo initialisation when the first velocity is already strongly aeroelastic; ``modes`` is
    then ignored. Default None keeps the M2/M2b behaviour.

    ``continuation`` (SR-003, M11.3; OI-59 / OI-66): when the frozen tracking leaves a step unresolved after
    ``max_refine`` bisections (or at the first velocity), the frozen columns are not trusted: the whole sweep is
    recomputed by the certified, weight-free continuation of the consistent-root set (pk_continuation.continue_sweep)
    from the same initial references, and its columns, census, events and step statuses are returned. A sweep the
    frozen tracking resolves completely is returned unchanged (bitwise). True = default limits, a dict overrides
    pk_continuation.DEFAULTS, False = SR-002 stage-1 behaviour. The continuation needs the verified k range of Q
    (``system.Q.k_max``); without it the stage-1 behaviour is kept, bounded by the no-progress rule (a step whose
    references are already collapsed onto one eigenpair is not bisected again).

    ``progress`` (SR-010, M17, OI-87): optional callable(dict), called after every grid velocity and when the certified
    continuation engages; it has no numerical effect.
    """
    Vs = np.sort(np.asarray(V_values, dtype=float))
    if Vs[0] <= 0:
        raise ValueError("V must be > 0")
    p0, X0 = in_vacuo_modes(system)
    modes = list(range(len(p0))) if modes is None else modes
    if initial is not None:
        modes = list(range(len(initial)))
    warnings: list[str] = []
    steps: list[dict] = []                                  # SR-002 (M11.2): structured step record
    n_ref = 0
    k_max = getattr(system.Q, "k_max", None)
    engage = bool(continuation) and k_max is not None

    def solve_all(V, refs):
        pts = []
        for (k_prev, x_prev, p_prev) in refs:
            k_start = k_prev if k_prev > 0 else abs(p_prev.imag) * system.b_ref / V
            pts.append(pk_solve(system, V, k_start, x_prev, p_prev, **solve_kw))
        return pts

    def bad(pts):
        if any(not pt.converged and pt.oscillatory for pt in pts):
            return "not converged"
        if any(pt.oscillatory and pt.selection_mac < mac_min for pt in pts):
            return "low selection MAC"
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if (pts[i].oscillatory and pts[j].oscillatory
                        and abs(pts[i].p - pts[j].p) <= 1e-9 * max(abs(pts[i].p), 1e-300)
                        and mac(pts[i].x, pts[j].x, system.weight) > 0.999):
                    return "two roots selected the same eigenvalue"
        return None

    # first point
    V0 = Vs[0]
    if initial is not None:
        refs = [(float(k_), np.asarray(x_), complex(p_)) for (k_, x_, p_) in initial]
    else:
        refs = [(abs(p0[r].imag) * system.b_ref / V0, X0[:, r], p0[r]) for r in modes]
    refs0 = list(refs)
    first = solve_all(V0, refs)
    trigger = None
    if (why := bad(first)) is not None:
        warnings.append(f"V={V0:.6g}: {why} at first velocity")
        steps.append({"V": float(V0), "why": why, "status": f"unresolved:{why} at first velocity", "notes": []})
        if engage:
            trigger = _FrozenUnresolved(float(V0), f"{why} at first velocity")
    rows = [(V0, first)]

    def advance(V_prev, pts_prev, V_new, depth):
        nonlocal n_ref
        refs_ = [(pt.k, pt.x, pt.p) for pt in pts_prev]
        pts = solve_all(V_new, refs_)
        why = bad(pts)
        if why is not None and depth < max_refine and not _collapsed(system, pts_prev):
            n_ref += 1
            Vm = 0.5 * (V_prev + V_new)
            r1 = advance(V_prev, pts_prev, Vm, depth + 1)
            r2 = advance(Vm, r1[-1][1], V_new, depth + 1)
            return r1 + r2
        if why is not None and engage:
            raise _FrozenUnresolved(float(V_new), why)
        if why is not None:
            if _collapsed(system, pts_prev):
                why = f"{why} (no progress: references collapsed)"
            warnings.append(f"V={V_new:.6g}: {why} (unresolved after {max_refine} bisections)")
            # SR-002 (M11.2, stage 1): the step stays UNRESOLVED and is recorded as such (OI-59: reported, never a
            # silently accepted label); the joint re-solve (CP-007 stage 2) is deferred (M11.2 report, section 4)
            steps.append({"V": float(V_new), "why": why, "status": f"unresolved:{why}", "notes": []})
        return [(V_new, pts)]

    try:
        if trigger is not None:
            raise trigger
        for i_v, V_new in enumerate(Vs[1:], start=2):
            rows.extend(advance(rows[-1][0], rows[-1][1], V_new, 0))
            if progress is not None:
                progress({"phase": "pk_sweep", "speed": i_v, "of": int(len(Vs)), "V_m_s": float(V_new),
                          "bisections": n_ref})
    except _FrozenUnresolved as e:
        if progress is not None:
            progress({"phase": "pk_sweep_certified_continuation", "V_m_s": float(e.V), "trigger": e.why})
        prm = continuation if isinstance(continuation, dict) else {}
        prm = dict(prm, **{k: v for k, v in solve_kw.items() if k in ("tol_abs", "tol_rel", "osc_tol")})
        return _sweep_from_continuation(system, Vs, refs0, float(k_max), prm, e, n_ref)

    V_arr = np.array([r[0] for r in rows])
    points = [[r[1][m] for r in rows] for m in range(len(modes))]
    return PKSweep(V=V_arr, points=points, refinements=n_ref, warnings=warnings, steps=steps)


def _sweep_from_continuation(system, Vs, refs0, k_max: float, prm: dict, trig: _FrozenUnresolved, n_ref: int) -> PKSweep:
    """SR-003: run the certified continuation over the original grid and express it as a PKSweep (one column per
    tracked root). Certified rows are converged consistent roots; FOLD_TERMINATED columns are NaN, non-oscillatory and
    not converged (the root no longer exists on its solution curve: neither stable nor unresolved); LOST / unattached
    columns are NaN, oscillatory and NOT converged (unresolved evidence)."""
    from .pk_continuation import continue_sweep
    res = continue_sweep(system, Vs, refs0, k_max, prm)
    n = system.M.shape[0]
    ncol = len(refs0)
    nanx = np.full(n, np.nan, complex)
    rows = list(res.rows)
    covered = rows[-1].V if rows else -np.inf
    tail = [float(V) for V in Vs if V > covered + 1e-12 * max(abs(covered), 1.0)]
    points: list[list[PKPoint]] = [[] for _ in range(ncol)]
    census: list[dict] = []
    prev_x = [np.asarray(r[1], complex) for r in refs0]
    for row in rows:
        census.append(row.S.summary())
        for q in range(ncol):
            cid, st = row.cols[q], row.status[q]
            if cid is not None:
                r = row.S.roots[row.ids.index(cid)]
                m = mac(prev_x[q], r.x, system.weight) if np.all(np.isfinite(prev_x[q])) else float("nan")
                prev_x[q] = r.x
                points[q].append(PKPoint(row.V, complex(r.p), float(r.k), r.x, True, 0, f"sr003:{st.lower()}",
                                         float(r.residual), True, float(m), []))
            elif st in ("FOLD_TERMINATED", "LEFT_DOMAIN"):
                points[q].append(PKPoint(row.V, complex(np.nan, np.nan), float("nan"), nanx, False, 0,
                                         "sr003:fold-terminated (no consistent root on its solution curve)"
                                         if st == "FOLD_TERMINATED" else "sr003:left the census domain at k_min "
                                         "(k -> 0 domain: real roots / static criterion)",
                                         float("nan"), False, float("nan"), []))
            else:
                points[q].append(PKPoint(row.V, complex(np.nan, np.nan), float("nan"), nanx, False, 0,
                                         f"sr003:{st.lower()} (identity not certified)", float("nan"), True,
                                         float("nan"), []))
    for V in tail:                                          # work limit reached: nothing is stated beyond it
        census.append({"V": V, "complete": False, "n_roots": None, "n_flutter": None, "n_neutral": None,
                       "n_real_unstable": None, "static_unstable": None, "reasons": ["not computed: work limit"],
                       "roots_p": None})
        for q in range(ncol):
            points[q].append(PKPoint(V, complex(np.nan, np.nan), float("nan"), nanx, False, 0,
                                     "sr003:not computed (work limit)", float("nan"), True, float("nan"), []))
    V_arr = np.array([r.V for r in rows] + tail)
    steps = [{"V": trig.V, "why": trig.why, "status": "sr003:continuation engaged (frozen tracking unresolved: "
              f"{trig.why})", "notes": []}] + list(res.steps)
    warnings = [f"V={trig.V:.6g}: frozen tracking unresolved ({trig.why}); all columns recomputed by the certified "
                "continuation (SR-003)"] + [s["status"] for s in res.steps]
    cont = {"engaged_at_V": trig.V, "trigger": trig.why, "events": res.events, "evals": res.evals,
            "budget_exhausted": res.budget_exhausted, "params": res.params, "frozen_bisections": n_ref}
    return PKSweep(V=V_arr, points=points, refinements=n_ref, warnings=warnings, steps=steps, census=census,
                   continuation=cont, cont_result=res)


def pk_flutter_points(system: AeroelasticSystem, sweep: PKSweep, xtol: float = 1e-12, g_noise: float = 0.0, **solve_kw):
    """All g = 0 crossings of the tracked p-k roots, refined by Brent's method in V.

    g(V) inside a bracket is evaluated by a converged p-k solve started from (and selecting
    against) the bracket's lower-V point. Returns a list of dicts sorted by V.

    g_noise (M3b): a sign change is a crossing only if max(|g_a|, |g_b|) > g_noise. An aerodynamically decoupled
    mode (e.g. the purely in-plane FE mode 6 of a flat symmetric model, w = 1e-11, g_struct = 0) has g = round-off
    whose sign is random; it is neutral, not unstable. Default 0.0 keeps the M2/M2b behaviour.
    """
    if sweep.continuation is not None:                      # SR-003: refine on the certified continuation, never pk_solve
        from .pk_continuation import continuation_crossings
        return continuation_crossings(system, sweep, xtol=xtol, g_noise=g_noise)
    out = []
    for r, col in enumerate(sweep.points):
        for i in range(len(col) - 1):
            a, b_ = col[i], col[i + 1]
            if not (a.oscillatory and b_.oscillatory):
                continue
            if a.g * b_.g > 0 or a.g == b_.g:
                continue
            if max(abs(a.g), abs(b_.g)) <= g_noise:
                continue

            def gV(V, a=a):
                return pk_solve(system, V, a.k, a.x, a.p, **solve_kw).g

            Vf = brentq(gV, a.V, b_.V, xtol=xtol * a.V, rtol=4 * np.finfo(float).eps, maxiter=200)
            pt = pk_solve(system, Vf, a.k, a.x, a.p, **solve_kw)
            out.append({"method": "p-k", "branch": r, "V": float(Vf), "k": pt.k, "omega": pt.omega,
                        "x": pt.x, "direction": "onset" if a.g < 0 < b_.g else "recovery",
                        "point": pt, "bracket_V": (a.V, b_.V)})
    return sorted(out, key=lambda d: d["V"])
