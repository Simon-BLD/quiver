"""Eigenvalue classification and stability assessment (M2b, OI-24).

Four root classes (p = sigma + i omega, upper half-plane representative of each pair):

    STABLE_OSCILLATORY       omega > 0, sigma <= 0
    UNSTABLE_OSCILLATORY     omega > 0, sigma > 0     (flutter)
    STABLE_NONOSCILLATORY    omega = 0, sigma <= 0
    UNSTABLE_NONOSCILLATORY  omega = 0, sigma > 0     (divergence)

"omega = 0" means |Im p| <= osc_tol * |p| (relative), with osc_tol = 1e-9 by default, for classify / is_oscillatory
(tracked p-k roots). The real roots of the k -> 0 problem (pk_real_roots, real_root_census) are decided WITHOUT a
tolerance since SR-004 (OI-67): certified pseudospectral inclusion on the scaled real pencil
(pk_continuation.axis_census); an undecidable eigenvalue is reported, never assigned a class.

Damping g = 2 Re p / Im p and frequency Im p / 2 pi are DEFINED only for oscillatory roots; for
non-oscillatory roots they are NaN and must not appear on V-g / V-f diagrams.

Non-oscillatory roots in the p-k method
---------------------------------------
For a real root the p-k assumption (aerodynamics at real k = Im p b/V) degenerates to k -> 0,
where Im Q(k)/k diverges like ln k (Theodorsen). Consequences, verified against the finite-state
time-domain model (time_domain.py):
* the SIGN of a non-oscillatory root near p = 0 is reliable: at p = 0 the p-k equation reduces
  EXACTLY to the static aeroelastic equation (K - q Q(0)) x = 0, independent of the k floor, so the
  crossing into instability (divergence) is exact;
* the MAGNITUDE of strongly decaying real roots is not reliable (depends on the k floor);
* a heavily damped oscillatory root can be mis-represented by p-k as non-oscillatory (the
  standard case above ~60 m/s: p-k gives a real root, the time-domain model a root with
  g ~ -1.5). Its stability class (stable) is unaffected.
Therefore all real roots of the k -> 0 eigenproblem are RETAINED in the assessment, and an
unstable non-oscillatory classification is confirmed by the exact static criterion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from .aeroelastic_system import AeroelasticSystem


class RootClass(str, Enum):
    STABLE_OSCILLATORY = "stable oscillatory"
    UNSTABLE_OSCILLATORY = "unstable oscillatory"
    STABLE_NONOSCILLATORY = "stable non-oscillatory"
    UNSTABLE_NONOSCILLATORY = "unstable non-oscillatory"

    @property
    def unstable(self) -> bool:
        return self in (RootClass.UNSTABLE_OSCILLATORY, RootClass.UNSTABLE_NONOSCILLATORY)

    @property
    def oscillatory(self) -> bool:
        return self in (RootClass.STABLE_OSCILLATORY, RootClass.UNSTABLE_OSCILLATORY)


def is_oscillatory(p: complex, osc_tol: float = 1e-9) -> bool:
    return abs(p.imag) > osc_tol * max(abs(p), 1e-300)


def classify(p: complex, osc_tol: float = 1e-9) -> RootClass:
    """Class of one eigenvalue p [1/s] (either member of a conjugate pair)."""
    p = complex(p)
    if is_oscillatory(p, osc_tol):
        return RootClass.UNSTABLE_OSCILLATORY if p.real > 0 else RootClass.STABLE_OSCILLATORY
    return RootClass.UNSTABLE_NONOSCILLATORY if p.real > 0 else RootClass.STABLE_NONOSCILLATORY


def damping_and_frequency(p: complex, osc_tol: float = 1e-9) -> tuple[float, float]:
    """(g, f [Hz]) = (2 Re p / Im p, Im p / 2 pi) for oscillatory roots, (NaN, NaN) otherwise."""
    p = complex(p)
    if not is_oscillatory(p, osc_tol):
        return float("nan"), float("nan")
    return 2.0 * p.real / abs(p.imag), abs(p.imag) / (2 * np.pi)


def static_unstable_count(system: AeroelasticSystem, V: float) -> int:
    """Number of statically unstable directions of K - q Q(0) (eigenvalues of K^-1 (K - q Q(0))
    with negative real part). Exact divergence criterion (steady aerodynamics)."""
    q = system.q_inf(V)
    Ks = np.linalg.solve(system.K, system.K - q * system.Q(0.0).real)
    return int(np.sum(np.linalg.eigvals(Ks).real < 0))


def divergence_speeds(system: AeroelasticSystem, V_max: float, n: int = 400) -> list[float]:
    """Airspeeds in (0, V_max] where det(K - q Q(0)) changes sign (refined by Brent's method).
    SR-002 (OI-57): a scan node with det = 0 exactly is a divergence speed itself (the strict sign test missed it)."""
    from scipy.optimize import brentq

    def f(V):
        return np.linalg.det(system.K - system.q_inf(V) * system.Q(0.0).real) / np.linalg.det(system.K)

    Vs = np.linspace(V_max / n, V_max, n)
    vals = [f(V) for V in Vs]
    out = [float(V) for V, v in zip(Vs, vals) if v == 0.0]
    out += [brentq(f, Vs[i], Vs[i + 1], xtol=1e-12 * V_max) for i in range(n - 1) if vals[i] * vals[i + 1] < 0]
    return sorted(out)


@dataclass
class RealRootCensus:
    """k -> 0 eigenvalues by certified class (SR-004). real: certified real roots [1/s], sorted; unresolved: upper
    half-plane members (Im p >= 0) of the eigenvalues whose real / oscillatory character is not certified; unsafe: those
    of them that are not certainly stable (their verified disc reaches Re p >= 0, or no disc could be verified)."""
    real: NDArray[np.float64]
    unresolved: list
    unsafe: list


def real_root_census(system: AeroelasticSystem, V: float) -> RealRootCensus:
    """SR-004 (OI-67): certified real / oscillatory census of the p-k QEP in the k -> 0 limit (k = K_FLOOR).
    Replaces the frozen rule |Im p| <= 1e-9 |p| on complex-QZ eigenvalues of the unscaled pencil, whose round-off
    imaginary part scales with the pencil norm (~1/K_FLOOR), not with |p| (proposal section 2)."""
    from .pk_continuation import REAL, UNRESOLVED, axis_census
    from .pk_solver import K_FLOOR
    ax = axis_census(system, V, K_FLOOR)
    real = np.sort(np.array([z.real for z, c in zip(ax.p, ax.cls) if c == REAL], float))
    unres = [complex(z) for z, c in zip(ax.p, ax.cls) if c == UNRESOLVED and z.imag >= 0]
    unsafe = [complex(z) for z, c, s in zip(ax.p, ax.cls, ax.stable) if c == UNRESOLVED and z.imag >= 0 and not s]
    return RealRootCensus(real, unres, unsafe)


def pk_real_roots(system: AeroelasticSystem, V: float, osc_tol: float = 1e-9) -> NDArray[np.float64]:
    """CERTIFIED real (non-oscillatory) roots of the p-k QEP in the k -> 0 limit (k = K_FLOOR) [1/s] (SR-004).
    Signs near zero are exact (static limit); magnitudes of strongly decaying roots are approximate.
    osc_tol: retained for call compatibility, without effect since SR-004 (no tolerance on Im p)."""
    return real_root_census(system, V).real


@dataclass
class StabilityRecord:
    V: float
    tracked: list[RootClass]                 # class of each tracked p-k root
    real_roots: NDArray[np.float64]          # all non-oscillatory roots (k -> 0)
    real_classes: list[RootClass]
    static_unstable: int                     # exact static criterion
    consistent: bool                         # unstable real roots <=> static instability (and no unsafe unresolved root)
    notes: list[str] = field(default_factory=list)
    real_unresolved: list = field(default_factory=list)   # SR-004: k -> 0 eigenvalues of uncertified class (Im >= 0)

    @property
    def unstable(self) -> bool:
        return (any(c.unstable for c in self.tracked) or any(c.unstable for c in self.real_classes)
                or self.static_unstable > 0)

    @property
    def mechanisms(self) -> list[str]:
        out = []
        if any(c == RootClass.UNSTABLE_OSCILLATORY for c in self.tracked):
            out.append("flutter (unstable oscillatory)")
        if any(c == RootClass.UNSTABLE_NONOSCILLATORY for c in self.real_classes) or self.static_unstable:
            out.append("divergence (unstable non-oscillatory)")
        return out


def assess_pk_sweep(system: AeroelasticSystem, sweep) -> list[StabilityRecord]:
    """Stability record at every velocity of a p-k sweep. Nothing is discarded: tracked roots that
    became non-oscillatory keep their (non-oscillatory) class, and all real roots of the k -> 0
    eigenproblem are classified and cross-checked with the static criterion."""
    recs = []
    for i, V in enumerate(sweep.V):
        # SR-003: a column without a root (fold-terminated / identity not certified: NaN) is not classified (classify(nan)
        # would read "stable"); the note records it, the label-free census of the sweep carries the statement there
        tracked = [classify(col[i].p) for col in sweep.points if np.isfinite(col[i].p)]
        rcen = real_root_census(system, V)
        rr = rcen.real
        rc = [classify(complex(r, 0.0)) for r in rr]
        st = static_unstable_count(system, V)
        n_unst_real = sum(c.unstable for c in rc)
        notes = []
        if rcen.unresolved:
            notes.append(f"k->0 eigenvalue(s) {', '.join(f'{z:.6g}' for z in rcen.unresolved)}: real / oscillatory "
                         f"character not certified (SR-004); " + ("certainly stable" if not rcen.unsafe else
                                                                   "NOT certainly stable: record not consistent"))
        if any(not np.isfinite(col[i].p) for col in sweep.points):
            notes.append("tracked column without a root (SR-003: fold-terminated or identity not certified)")
        if any(not col[i].oscillatory and np.isfinite(col[i].p) for col in sweep.points):
            notes.append("tracked root non-oscillatory in p-k (p-k invalid for strongly damped roots)")
        recs.append(StabilityRecord(V=float(V), tracked=tracked, real_roots=rr, real_classes=rc,
                                    static_unstable=st, consistent=(n_unst_real == st and not rcen.unsafe), notes=notes,
                                    real_unresolved=list(rcen.unresolved)))
    return recs
