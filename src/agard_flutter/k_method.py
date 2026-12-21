"""Classical k-method (V-g method) and direct neutral-stability solution.

k-method (formulation Eq. 4.2; Gennaretti §2.8). For harmonic motion at real k with an
artificial structural damping g applied to the whole stiffness,

    -omega^2 M x + (1 + i g) K_h x - q_inf Q(k) x = 0,   q_inf = rho omega^2 b^2 / (2 k^2)

(K_h = hysteretic stiffness K(1 + i g_s), formulation §1.4). Dividing by omega^2:

    lambda K_h x = (M + rho b^2 / (2 k^2) Q(k)) x,     lambda = (1 + i g) / omega^2

so omega = 1/sqrt(Re lambda), g = Im lambda / Re lambda, V = omega b / k.
g is the damping REQUIRED for neutral harmonic motion; it is artificial except at g = 0
(Gennaretti §2.8). Flutter onset: g of a tracked branch crosses 0 from - to + as V increases
(k decreases).

Direct solve: find real (k, V) with det(-omega^2 M + K_h - q_inf Q(k)) = 0, omega = k V / b
(equivalent to NASA TP-2015-218765 App. C, ASM 3). Used as an independent check.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eig, svd
from scipy.optimize import brentq, root

from .aeroelastic_system import AeroelasticSystem
from .mode_tracking import assign, mac


@dataclass(frozen=True)
class KPoint:
    """k-method solution at one reduced frequency (all n roots)."""

    k: float
    lam: NDArray[np.complex128]     # (n,) lambda = (1 + i g)/omega^2 [s^2]
    omega: NDArray[np.float64]      # (n,) [rad/s]; NaN if Re(lambda) <= 0 (non-physical)
    g: NDArray[np.float64]          # (n,) required damping [-]
    V: NDArray[np.float64]          # (n,) [m/s]
    X: NDArray[np.complex128]       # (n, n) eigenvectors (columns)


def k_point(system: AeroelasticSystem, k: float) -> KPoint:
    """Solve the k-method eigenproblem at one real reduced frequency k > 0 (k = omega b_ref / V)."""
    if not k > 0:
        raise ValueError("k-method requires k > 0")
    A = system.M + system.rho * system.b_ref**2 / (2.0 * k * k) * system.Q(k)
    lam, X = eig(A, system.K_hyst)
    X = X / np.linalg.norm(X, axis=0, keepdims=True)
    re = lam.real
    with np.errstate(invalid="ignore", divide="ignore"):
        omega = np.where(re > 0, 1.0 / np.sqrt(np.abs(re)), np.nan)
        g = lam.imag / re
    V = omega * system.b_ref / k
    return KPoint(k=float(k), lam=lam.astype(np.complex128), omega=omega, g=g, V=V, X=X.astype(np.complex128))


@dataclass
class KSweep:
    """Tracked k-method sweep. Branch arrays have shape (n_k, n_branch); k is decreasing (V increasing)."""

    k: NDArray[np.float64]
    omega: NDArray[np.float64]
    g: NDArray[np.float64]
    V: NDArray[np.float64]
    X: NDArray[np.complex128]          # (n_k, n, n_branch)
    min_mac: NDArray[np.float64]       # (n_k,) worst assignment MAC to the previous step
    refinements: int = 0
    unresolved: list[float] = field(default_factory=list)  # k values where tracking stayed ambiguous


def k_sweep(system: AeroelasticSystem, k_values: NDArray, max_refine: int = 12) -> KSweep:
    """Tracked k-method sweep over decreasing k (increasing V).

    Branches are labelled by ascending omega at the first (largest) k only; afterwards they
    follow eigenvector correlation (mass-weighted MAC) and eigenvalue proximity. Ambiguous
    steps are bisected in k (up to ``max_refine`` levels); persistent ambiguity is recorded.
    """
    ks = np.sort(np.asarray(k_values, dtype=float))[::-1]
    W = system.weight
    first = k_point(system, ks[0])
    order = np.argsort(np.nan_to_num(first.omega, nan=np.inf))
    pts = [(ks[0], first.lam[order], first.X[:, order])]
    min_mac = [1.0]
    n_ref = 0
    unresolved: list[float] = []

    def step(k_prev, lam_prev, X_prev, k_new, depth):
        nonlocal n_ref
        new = k_point(system, k_new)
        a = assign(lam_prev, X_prev, new.lam, new.X, W)
        if a.ambiguous and depth < max_refine:
            n_ref += 1
            k_mid = 0.5 * (k_prev + k_new)
            out1 = step(k_prev, lam_prev, X_prev, k_mid, depth + 1)
            out2 = step(k_mid, out1[-1][1], out1[-1][2], k_new, depth + 1)
            return out1 + out2
        if a.ambiguous:
            unresolved.append(float(k_new))
        return [(k_new, new.lam[a.index], new.X[:, a.index], float(np.min(a.mac)))]

    for k_new in ks[1:]:
        k_prev, lam_prev, X_prev = pts[-1][0], pts[-1][1], pts[-1][2]
        for kk, lam, X, mm in step(k_prev, lam_prev, X_prev, k_new, 0):
            pts.append((kk, lam, X))
            min_mac.append(mm)

    k_arr = np.array([p[0] for p in pts])
    lam = np.array([p[1] for p in pts])
    X = np.array([p[2] for p in pts])
    re = lam.real
    with np.errstate(invalid="ignore", divide="ignore"):
        omega = np.where(re > 0, 1.0 / np.sqrt(np.abs(re)), np.nan)
        g = lam.imag / re
    V = omega * system.b_ref / k_arr[:, None]
    return KSweep(k=k_arr, omega=omega, g=g, V=V, X=X, min_mac=np.array(min_mac), refinements=n_ref,
                  unresolved=unresolved)


@dataclass(frozen=True)
class FlutterPoint:
    """A neutral-stability (g = 0) crossing."""

    method: str
    branch: int
    V: float            # [m/s]
    k: float            # [-] (based on b_ref)
    omega: float        # [rad/s]
    x: NDArray[np.complex128]
    direction: str      # "onset" (g: - -> + with increasing V) or "recovery" (+ -> -)
    info: dict


def _branch_value(system: AeroelasticSystem, k: float, x_ref: NDArray, lam_ref: complex):
    pt = k_point(system, k)
    W = system.weight
    scores = [mac(x_ref, pt.X[:, j], W) - 0.5 * abs(pt.lam[j] - lam_ref) / abs(lam_ref) for j in range(len(pt.lam))]
    j = int(np.argmax(scores))
    return pt, j


def _march_bracket(system, k_hi, k_lo, x_ref, lam_ref, n_sub=64):
    """March from k_hi to k_lo in n_sub steps, updating the reference each step, and return the
    sub-bracket (k_a, k_b, x_a, lam_a, g_a, g_b) containing the sign change of g, or None."""
    ks = np.linspace(k_hi, k_lo, n_sub + 1)
    pt, j = _branch_value(system, ks[0], x_ref, lam_ref)
    prev = (ks[0], pt.X[:, j], pt.lam[j], pt.g[j], pt.omega[j])
    for kk in ks[1:]:
        pt, j = _branch_value(system, kk, prev[1], prev[2])
        cur = (kk, pt.X[:, j], pt.lam[j], pt.g[j], pt.omega[j])
        if np.isfinite(prev[4]) and np.isfinite(cur[4]) and prev[3] * cur[3] <= 0:
            return prev[0], cur[0], prev[1], prev[2], prev[3], cur[3]
        prev = cur
    return None


def k_flutter_points(system: AeroelasticSystem, sweep: KSweep, xtol: float = 1e-14,
                     g_tol: float = 1e-8) -> list[FlutterPoint]:
    """All g = 0 crossings of all branches, refined by Brent's method in k.

    Safeguards (M2b, k-method part of the eigenvalue classification):
    * a bracket is used only if both ends have a PHYSICAL harmonic solution, Re(lambda) > 0
      (finite omega). A sign change of g caused by Re(lambda) passing through 0 (omega -> inf,
      g -> +-inf) is a pole of g, not a flutter point, and is recorded in ``k_pole_crossings``;
    * the bracket is marched with reference updates until the branch selection is consistent at
      both ends (no root switching inside Brent);
    * the refined root must satisfy |g| <= g_tol;
    * "onset"/"recovery" is decided with respect to increasing V along the branch (V is not
      always monotonic in k).
    Branch selection uses eigenvector correlation, never frequency ordering.
    """
    out: list[FlutterPoint] = []
    for j in range(sweep.g.shape[1]):
        g = sweep.g[:, j]
        w = sweep.omega[:, j]
        for i in range(len(g) - 1):
            if not (np.isfinite(w[i]) and np.isfinite(w[i + 1])):
                continue
            if g[i] * g[i + 1] > 0 or g[i] == g[i + 1]:
                continue
            k_hi, k_lo = sweep.k[i], sweep.k[i + 1]
            x_ref = sweep.X[i, :, j]
            lam_ref = (1 + 1j * g[i]) / w[i] ** 2
            br = _march_bracket(system, k_hi, k_lo, x_ref, lam_ref)
            if br is None:
                continue
            ka, kb, xa, la, ga, gb = br

            def gk(k, xa=xa, la=la):
                pt, jj = _branch_value(system, k, xa, la)
                return pt.g[jj]

            kf = brentq(gk, min(ka, kb), max(ka, kb), xtol=xtol, rtol=4 * np.finfo(float).eps, maxiter=200)
            pt, jj = _branch_value(system, kf, xa, la)
            if not (abs(pt.g[jj]) <= g_tol and np.isfinite(pt.omega[jj])):
                continue
            V_a, V_b = w[i] * system.b_ref / k_hi, w[i + 1] * system.b_ref / k_lo
            rising = g[i + 1] > g[i]                        # g increases from point i to i+1
            direction = "onset" if (rising == (V_b > V_a)) else "recovery"
            out.append(FlutterPoint(method="k-method", branch=j, V=float(pt.V[jj]), k=float(kf),
                                    omega=float(pt.omega[jj]), x=pt.X[:, jj], direction=direction,
                                    info={"g_at_root": float(pt.g[jj]), "bracket_k": (float(k_lo), float(k_hi))}))
    return sorted(out, key=lambda f: f.V)


def k_pole_crossings(sweep: KSweep) -> list[tuple[int, float]]:
    """(branch, k) where Re(lambda) changes sign: no physical harmonic solution on one side
    (omega undefined). Reported for completeness; these are not flutter points."""
    out = []
    for j in range(sweep.g.shape[1]):
        fin = np.isfinite(sweep.omega[:, j])
        for i in range(len(sweep.k) - 1):
            if fin[i] != fin[i + 1]:
                out.append((j, float(0.5 * (sweep.k[i] + sweep.k[i + 1]))))
    return out


def solve_flutter_determinant(system: AeroelasticSystem, k0: float, V0: float, tol: float = 1e-14) -> FlutterPoint:
    """Direct solution of det D(k, V) = 0 for real (k, V) (D: Eq. 2.5 with g = 0).

    det D is scaled by det(K) so that the equations are dimensionless. The flutter mode is the
    right singular vector of the smallest singular value; ``info['sigma_ratio']`` = s_min/s_max
    of D at the solution is a measure of exact singularity.
    """
    dK = np.linalg.det(system.K_hyst)

    def fun(z):
        k, V = z
        d = np.linalg.det(system.flutter_matrix(k * V / system.b_ref, V)) / dK
        return [d.real, d.imag]

    sol = root(fun, [k0, V0], method="hybr", options={"xtol": tol})
    k, V = (float(v) for v in sol.x)
    omega = k * V / system.b_ref
    D = system.flutter_matrix(omega, V)
    _, s, Vh = svd(D)
    x = np.conj(Vh[-1])
    return FlutterPoint(method="determinant", branch=-1, V=V, k=k, omega=omega, x=x, direction="n/a",
                        info={"success": bool(sol.success), "message": str(sol.message),
                              "sigma_ratio": float(s[-1] / s[0]), "residual": [float(v) for v in fun(sol.x)]})
