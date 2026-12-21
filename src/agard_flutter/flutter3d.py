"""Modal 3-D flutter system and analysis driver for AGARD 445.6 (M6; formulation Eqs. 1.3, 1.4, 3.7, 4.1, 4.2).

Modal equation (generalized coordinates xi [m], unit modal mass 1 kg):

    I xi_dd + B xi_d + K xi = q_inf Q(M, k) xi,    K = diag(omega_i^2) [N/m], B = diag(g omega_i) [kg/s] (Eq. 1.4),
    q_inf = rho V^2 / 2 [Pa], Q [m], k = omega b_ref / V, e^{+i omega t}.

Dimensional audit (M6 report §3): every term has units of force per unit modal coordinate [N/m] after
division by xi:  M p^2 -> kg s^-2;  B p -> kg s^-1 s^-1;  K -> N/m = kg s^-2;  q_inf Q -> Pa m = N/m.

This module only ASSEMBLES the generic ``AeroelasticSystem`` and calls the verified solvers
(``pk_solver``, ``k_method``, ``stability``); it contains no new eigen-solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import svd
from scipy.optimize import root

from .aeroelastic_system import AeroelasticSystem
from .coupling.gaf_interp import GAFInterpolator
from .coupling.modal import ModalSet
from .k_method import FlutterPoint, k_flutter_points, k_pole_crossings, k_sweep
from .mode_tracking import mac
from .pk_solver import PKSweep, pk_flutter_points, pk_sweep
from .stability import assess_pk_sweep, divergence_speeds


def agard_system(ms: ModalSet, Qk: GAFInterpolator, rho: float, g_struct: float = 0.0) -> AeroelasticSystem:
    """AeroelasticSystem for modal set ``ms`` (frequencies from its frequency set) and GAF interpolant ``Qk``.

    rho [kg/m^3]; g_struct: hysteretic structural damping (same for all modes), p-k viscous equivalent
    B_ii = g omega_i (Eq. 1.4), k-method K_hyst = diag(omega^2 (1 + i g)).
    """
    if tuple(ms.mode_ids) != tuple(Qk.mode_ids):
        raise ValueError(f"mode sets differ: structure {ms.mode_ids} vs GAF {Qk.mode_ids}")
    w = ms.omega
    n = len(w)
    return AeroelasticSystem(
        M=np.eye(n), B=np.diag(g_struct * w), K=np.diag(w**2), K_hyst=np.diag(w**2 * (1 + 1j * g_struct)).astype(complex),
        Q=Qk, b_ref=Qk.b_ref, rho=float(rho), dof_names=tuple(f"xi{m}" for m in ms.mode_ids),
        dof_units=tuple("m" for _ in range(n)), W=np.eye(n),
        metadata={"model": "AGARD 445.6 weakened model 3, modal", "modes": list(ms.mode_ids),
                  "mode_names": list(ms.mode_names), "frequency_set": ms.freq_label, "freq_hz": ms.freq_hz.tolist(),
                  "freq_class": list(ms.freq_class), "g_struct": g_struct, "rho": float(rho),
                  "gaf": {**Qk.describe(), **{k: Qk.meta.get(k) for k in ("mesh", "dlm_method", "interpolation")}}})


def v_start(system: AeroelasticSystem, k_max: float, margin: float = 1.15) -> float:
    """Lowest sweep speed [m/s] such that the in-vacuo frequencies need k <= k_max / margin."""
    return margin * float(np.sqrt(np.max(np.diag(system.K)))) * system.b_ref / k_max


def participation(x: NDArray) -> NDArray[np.float64]:
    """Modal participation |x_i|^2 / sum |x|^2 of a flutter eigenvector (unit modal mass: kinetic-energy share)."""
    a = np.abs(np.asarray(x)) ** 2
    return a / a.sum()


def determinant_check(system: AeroelasticSystem, V: float, omega: float) -> dict:
    """sigma_min / sigma_max of D(omega, V) (Eq. 2.5, g = 0) and the free (k, V) determinant solution."""
    D = system.flutter_matrix(omega, V)
    s = svd(D, compute_uv=False)
    return {"sigma_ratio": float(s[-1] / s[0])}


def solve_density_at_speed(system: AeroelasticSystem, V: float, rho0: float, k0: float, tol: float = 1e-13) -> dict:
    """Matched-V neutral point: real (k, rho) with det(-omega^2 I + K_h - rho V^2/2 Q(k)) = 0, omega = k V / b_ref.

    Fixed M and V (convention fixed_M_V, OI-13). Scaled by det K (dimensionless residual).
    """
    dK = np.linalg.det(system.K_hyst)

    def fun(z):
        k, rho = z
        s = replace(system, rho=rho)
        d = np.linalg.det(s.flutter_matrix(k * V / system.b_ref, V)) / dK
        return [d.real, d.imag]

    sol = root(fun, [k0, rho0], method="hybr", options={"xtol": tol})
    k, rho = (float(v) for v in sol.x)
    s = replace(system, rho=rho)
    omega = k * V / system.b_ref
    D = s.flutter_matrix(omega, V)
    _, sv, Vh = svd(D)
    return {"success": bool(sol.success), "k": k, "rho": rho, "omega": omega, "V": V,
            "sigma_ratio": float(sv[-1] / sv[0]), "x": np.conj(Vh[-1]), "residual": [float(v) for v in fun(sol.x)]}


def density_continuation(system: AeroelasticSystem, V0: float, n_steps: int = 20, mac_min: float = 0.9,
                         max_refine: int = 10, progress=None, **solve_kw) -> tuple[list, dict]:
    """Tracked p-k roots at V0 for the system's density, by continuation rho: 0 -> rho at FIXED V0.

    Starts from the in-vacuo modes (rho = 0), so the root labels are unambiguous, and keeps k = omega b/V0
    inside the tabulated range (unlike a continuation in V). A step is bisected when a solve fails,
    the selection MAC < mac_min, or two roots select the same eigenvalue. Returns ([(k, x, p)] per root,
    diagnostics).

    SR-010 (M17, CP-013; OI-86; docs/m17/preregistration.md section 4 C1 and Amendment A). A root whose reference is
    oscillatory and whose solve at the step end returns the real-axis classification of pk_solve (method
    'non-oscillatory' or '...: real root (rejected)', |Im p| <= osc_tol |p|) has LOST its oscillatory character; bisection
    cannot repair that. The frozen bisection localises it. At the depth limit, if eligible losses are the ONLY failures of
    the leaf (frozen criteria on the other active roots), the lost roots become 'pending' instead of the leaf being
    unresolved. At the end of the coarse step the losses are certified as SET statements by the label-free SR-003 census
    (pk_continuation.consistent_set) at both coarse step ends, at the census grid AND a refined grid (n_k doubled): both
    complete; the consistent-root count lower by the number of losses; the tracked oscillatory set equal to the census set
    (equal counts, pk_continuation.match certified with the census radius delta and the tracked a posteriori radius
    delta_t = |p(k_t) - p_t| (Amendment B-1), and |p_tracked - p_census| <= 2 (delta + delta_t)). Certified -> event ROOT_LEFT_OSCILLATORY_DOMAIN, the root has ENDED (its label is attributed by
    tracking only). Not certified, no tabulated k range, or a loss together with other failures -> the leaf fraction is
    unresolved as before and the root is SET ASIDE. Ended / set-aside roots never trigger a bisection again; they are still
    solved and returned, and a re-entry into the oscillatory domain is recorded unresolved (event ROOT_REENTERED). After
    any loss the final oscillatory set is certified against the census at rho (endpoint, with its static and real-root
    counts); failure adds the unresolved entry 1.0. Certification holds at the census resolution only. A continuation
    without an eligible depth-limited loss takes the frozen path exactly (same solves, references, recursion, diagnostics,
    no added keys). ``progress``: optional callable(dict) after every coarse step (no numerical effect).
    """
    from .pk_solver import in_vacuo_modes, pk_solve
    p0, X0 = in_vacuo_modes(system)
    refs = [(abs(p0[r].imag) * system.b_ref / V0, X0[:, r], p0[r]) for r in range(len(p0))]
    diag = {"steps": 0, "bisections": 0, "min_mac": 1.0, "unresolved": []}
    n = len(refs)
    osc_tol = float(solve_kw.get("osc_tol", 1e-9))
    k_max = getattr(system.Q, "k_max", None)
    state = ["active"] * n             # SR-010: active | pending | ended | set_aside | reentered
    pending: dict[int, tuple[float, float]] = {}
    events: list[dict] = []

    def is_osc(p) -> bool:
        p = complex(p)
        return p.imag > osc_tol * max(abs(p), 1e-300)

    def solve(frac, refs_):
        s = replace(system, rho=frac * system.rho)
        return [pk_solve(s, V0, max(k_, 1e-6), x_, p_, **solve_kw) for (k_, x_, p_) in refs_]

    def bad_of(pts, roots):
        """The frozen criteria restricted to ``roots`` (on the frozen path: all roots)."""
        sel = [pts[r] for r in roots]
        if any(not pt.converged or not pt.oscillatory for pt in sel):
            return True
        if any(pt.selection_mac < mac_min for pt in sel):
            return True
        return any(abs(sel[i].p - sel[j].p) <= 1e-9 * abs(sel[i].p) for i in range(len(sel)) for j in range(i + 1, len(sel)))

    def lost(ref_p, pt) -> bool:
        """Amendment A-2: eligible loss = oscillatory reference, real-axis return of pk_solve, real eigenvalue. For the
        '...: real root (rejected)' return the test uses Im p BEFORE pk_solve's projection (review B F3); a missing value
        is never eligible."""
        if not (is_osc(ref_p) and not pt.oscillatory):
            return False
        if pt.method == "non-oscillatory":
            im = complex(pt.p).imag
        elif pt.method.endswith("real root (rejected)"):
            im = getattr(pt, "imag_before_projection", float("nan"))
        else:
            return False
        return bool(np.isfinite(im) and abs(im) <= osc_tol * max(abs(complex(pt.p)), 1e-300))

    def advance(f0, refs_, f1, depth):
        pts = solve(f1, refs_)
        act = [r for r in range(n) if state[r] == "active"]
        bad = bad_of(pts, act)
        if bad and depth < max_refine:
            diag["bisections"] += 1
            fm = 0.5 * (f0 + f1)
            r1 = advance(f0, refs_, fm, depth + 1)
            return advance(fm, r1, f1, depth + 1)
        if bad:
            loss = [r for r in act if lost(refs_[r][2], pts[r])]
            if loss and not bad_of(pts, [r for r in act if r not in loss]):
                for r in loss:                          # SR-010: eligible losses only -> pending (certified per coarse step)
                    state[r] = "pending"
                    pending[r] = (float(f0), float(f1))
            else:
                diag["unresolved"].append(f1)           # frozen
                for r in loss:                          # SR-010 A-4: never a reason for a further bisection
                    state[r] = "set_aside"
        for r in range(n):                              # SR-010 A-4: re-entry of a root that left the oscillatory domain
            if state[r] in ("ended", "set_aside", "pending") and pts[r].oscillatory:   # pending: review B F1
                pending.pop(r, None)                    # a pending loss that returns is never certified
                state[r] = "reentered"
                diag["unresolved"].append(f1)
                events.append({"kind": "ROOT_REENTERED", "root": int(r), "frac": float(f1), "certified": False,
                               "note": "a root that had left the oscillatory domain is oscillatory again: unresolved"})
        diag["steps"] += 1
        diag["min_mac"] = min(diag["min_mac"], min((pts[r].selection_mac for r in act), default=diag["min_mac"]))
        return [(pt.k, pt.x, pt.p) for pt in pts]

    def census(frac, n_k=None):
        from .pk_continuation import consistent_set
        return consistent_set(replace(system, rho=frac * system.rho), float(V0), float(k_max),
                              None if n_k is None else {"n_k": n_k})

    #: review B F2: independent cap of the tracked radius. pk_solve accepts |dk| <= tol_abs + tol_rel k, so p_t differs
    #: from the eigenvalue at its own k by about |dp/dk| |dk|; with |d ln p / d ln k| <= DT_AMPL this is
    #: <= DT_AMPL tol_rel |p| (+ the tol_abs term). A larger delta_t is not a tolerance effect: the set is NOT certified.
    DT_AMPL = 100.0
    tol_rel = float(solve_kw.get("tol_rel", 1e-11))
    tol_abs = float(solve_kw.get("tol_abs", 1e-12))

    def dt_cap(p) -> float:
        return DT_AMPL * (tol_rel * abs(p) + tol_abs * V0 / system.b_ref)

    def tracked_radius(frac, tracked_p) -> np.ndarray:
        """Amendment B-1: a posteriori uncertainty of a tracked root, |p(k_t) - p_t| with k_t = Im(p_t) b/V0 (the
        eigenvalue nearest p_t at the root's own k). pk_solve stops on |dk| <= tol, so its p carries an error of order
        |dp/dk| tol / |1 - G'| that the census radius does not include (measured in M17: up to 1.4e-9 1/s)."""
        from .pk_solver import pk_eigensystem
        s = replace(system, rho=frac * system.rho)
        out = []
        for pt in tracked_p:
            P = pk_eigensystem(s, V0, pt.imag * system.b_ref / V0)[0]
            out.append(float(np.min(np.abs(P - pt))))
        return np.asarray(out, float)

    def set_equal(tracked_p, S, dt) -> dict:
        """Amendment A-3 / B-1: the unordered tracked oscillatory set equals the census set (set statement only): equal
        counts, every pair certified by pk_continuation.match with radii (dt, census delta) and |dp| <= 2 (dt + delta)."""
        from .pk_continuation import match
        out = {"complete": bool(S.complete), "n_census": len(S.roots), "n_tracked": len(tracked_p),
               "static_unstable": int(S.static_unstable), "n_real_unstable": int(S.n_real_unstable), "equal": False,
               "max_dp_over_2delta": None}
        if not S.complete or len(tracked_p) != len(S.roots):
            return out
        if not S.roots:
            out["equal"] = True
            return out
        cp = S.p
        dc = np.array([r.delta for r in S.roots], float)
        out["max_tracked_radius"] = float(np.max(dt)) if len(dt) else 0.0
        if not np.all(np.isfinite(dc)) or not np.all(np.isfinite(dt)):
            return out
        cap_ok = all(dt[i] <= dt_cap(tracked_p[i]) for i in range(len(dt)))
        out["tracked_radius_within_cap"] = bool(cap_ok)
        if not cap_ok:                                  # review B F2: never certified with an uncapped radius
            return out
        m = match(np.asarray(tracked_p, complex), cp, da=dt, db=dc)
        rad = [dt[i] + dc[m.perm[i]] for i in range(len(cp))]
        ratio = [abs(tracked_p[i] - cp[m.perm[i]]) / (2.0 * rad[i]) if rad[i] > 0 else np.inf for i in range(len(cp))]
        out["max_dp_over_2delta"] = float(max(ratio))
        out["dp"] = [float(abs(tracked_p[i] - cp[m.perm[i]])) for i in range(len(cp))]
        out["delta_t"] = [float(x) for x in dt]
        out["equal"] = bool(np.all(m.certified) and max(ratio) <= 1.0)
        return out

    def certify(frac, tracked_p) -> dict:
        from .pk_continuation import DEFAULTS
        dt = tracked_radius(frac, tracked_p)
        base = set_equal(tracked_p, census(frac), dt)
        fine = set_equal(tracked_p, census(frac, 2 * DEFAULTS["n_k"]), dt)
        return {"frac": float(frac), "census": base, "refined_census": fine, "equal": base["equal"] and fine["equal"],
                "n_census": base["n_census"]}

    fr = np.linspace(0.0, 1.0, n_steps + 1)
    for i, (f0, f1) in enumerate(zip(fr[:-1], fr[1:])):
        refs_a, state_a = list(refs), list(state)
        n_unres_a = len(diag["unresolved"])
        refs = advance(f0, refs, f1, 0)
        if pending:                                     # SR-010 (d): certify the losses of this coarse step
            lost_now = sorted(pending)
            ca = cb = None
            ok = clean = False
            if k_max is not None:
                pa = [complex(refs_a[r][2]) for r in range(n) if state_a[r] == "active" and is_osc(refs_a[r][2])]
                pb = [complex(refs[r][2]) for r in range(n) if state[r] == "active" and is_osc(refs[r][2])]
                ca, cb = certify(f0, pa), certify(f1, pb)
                # review B F7: no other unresolved leaf in this coarse step (the attribution rests on the frozen
                # criteria holding for the other roots at every leaf)
                clean = len(diag["unresolved"]) == n_unres_a
                ok = (clean and ca["equal"] and cb["equal"] and ca["n_census"] - cb["n_census"] == len(lost_now)
                      and len(pa) - len(pb) == len(lost_now))
            for r in lost_now:
                events.append({"kind": "ROOT_LEFT_OSCILLATORY_DOMAIN", "root": int(r), "frac_interval": list(pending[r]),
                               "coarse_interval": [float(f0), float(f1)], "certified": bool(ok), "attribution": "tracking",
                               "census_start": ca, "census_end": cb,
                               "note": ("set statement certified by the label-free census at the census resolution (SR-003)"
                                        if ok else "no tabulated k range: no census" if k_max is None else
                                        "another leaf of this coarse step is unresolved: attribution not certified"
                                        if not clean else "census certification failed: unresolved")})
                state[r] = "ended" if ok else "set_aside"
                if not ok:
                    diag["unresolved"].append(pending[r][1])
            pending.clear()
        if progress is not None:
            progress({"phase": "density_continuation", "step": i + 1, "of": n_steps, "rho_fraction": float(f1),
                      "bisections": diag["bisections"], "unresolved": len(diag["unresolved"]), "events": len(events)})
    if events:                                          # SR-010 (e): endpoint certification of the start set
        diag["events"] = events
        end = None
        if k_max is not None:
            pe = [complex(refs[r][2]) for r in range(n) if state[r] == "active" and is_osc(refs[r][2])]
            end = certify(1.0, pe)
        diag["endpoint_census"] = end
        diag["endpoint_certified"] = bool(end is not None and end["equal"])
        if not diag["endpoint_certified"]:
            diag["unresolved"].append(1.0)
    return refs, diag


@dataclass
class FlutterAnalysis:
    system: AeroelasticSystem
    pk: PKSweep
    pk_points: list[dict]
    k_sweep: object
    k_points: list[FlutterPoint]
    critical: dict | None
    stability: list
    divergence: list[float]
    k_poles: list
    warnings: list[str] = field(default_factory=list)
    continuation: dict = field(default_factory=dict)
    #: SR-010 (M17, OI-87): wall time per phase [s] (run environment only: never part of a reproducible result)
    timings: dict = field(default_factory=dict)


def _crit(system, pk, pk_points, k_points):
    onsets = [p for p in pk_points if p["direction"] == "onset" and p["point"].converged and p["point"].oscillatory]
    if not onsets:
        return None
    c = onsets[0]
    pt = c["point"]
    # k-method counterpart: the neutral point with the best eigenvector correlation and closest V.
    # The k-method onset/recovery LABEL is not used: where V(k) of a k-method branch is non-monotonic
    # (torsion branch at M 0.678) it is ambiguous; the physical direction is taken from p-k (M6 §7).
    best = None
    if k_points:
        best = max(k_points, key=lambda kp: mac(kp.x, pt.x, system.weight) - abs(kp.V - c["V"]) / c["V"])
    det = determinant_check(system, c["V"], pt.omega)
    out = {"V": c["V"], "omega": pt.omega, "f_hz": pt.omega / (2 * np.pi), "k": pt.k, "branch": c["branch"],
           "q": system.q_inf(c["V"]), "participation": participation(pt.x).tolist(), "x": pt.x,
           "pk_iterations": pt.iterations, "pk_method": pt.method, "pk_residual": pt.residual,
           "selection_mac": pt.selection_mac, "sigma_ratio": det["sigma_ratio"], "bracket_V": c["bracket_V"]}
    if best is not None:
        out["kmethod"] = {"V": best.V, "omega": best.omega, "k": best.k, "branch": best.branch,
                          "kmethod_label": best.direction,
                          "mac_with_pk": mac(best.x, pt.x, system.weight),
                          "dV_rel": (best.V - c["V"]) / c["V"], "domega_rel": (best.omega - pt.omega) / pt.omega,
                          "sigma_ratio": determinant_check(system, best.V, best.omega)["sigma_ratio"]}
    return out


def analyse(system: AeroelasticSystem, V_end: float = 450.0, dV: float = 2.5, V0: float | None = None,
            k_min: float = 0.01, n_k: int = 400, pk_kw: dict | None = None, assess: bool = True,
            progress=None) -> FlutterAnalysis:
    """p-k sweep (tracked, bisection-refined), g = 0 crossings, k-method sweep and crossings, stability record.

    SR-010 (M17, OI-87): ``progress`` (optional callable(dict)) receives the phase and step counts while the analysis runs
    (no percentages: the p-k work cannot be bounded in advance); ``timings`` holds the wall time per phase [s]. Neither has
    a numerical effect. The continuation warning is aggregated (count and fraction range; the full list stays in
    ``continuation['unresolved']``)."""
    import time
    clock = time.perf_counter
    tm: dict = {}

    def phase(name, **kw):
        if progress is not None:
            progress(dict(kw, phase=name))
    k_max = system.Q.k_max
    V0 = v_start(system, k_max) if V0 is None else V0
    Vs = np.arange(V0, V_end + 0.5 * dV, dV)
    pk_kw = pk_kw or {}
    solve_kw = {k: v for k, v in pk_kw.items() if k.startswith("tol")}
    phase("density_continuation_start", V0_m_s=float(Vs[0]))
    t0 = clock()
    init, cont = density_continuation(system, float(Vs[0]), progress=progress, **solve_kw)
    tm["density_continuation_s"] = clock() - t0
    phase("pk_sweep_start", n_speeds=int(len(Vs)))
    t0 = clock()
    pk = pk_sweep(system, Vs, initial=init, progress=progress, **pk_kw)
    tm["pk_sweep_s"] = clock() - t0
    G_NOISE = 1e-9     # M3b: |g| <= 1e-9 on a whole bracket = numerically neutral (aerodynamically decoupled) root
    phase("crossings")
    t0 = clock()
    pk_pts = pk_flutter_points(system, pk, g_noise=G_NOISE, **solve_kw)
    tm["crossings_s"] = clock() - t0
    phase("k_method", n_k=int(n_k))
    t0 = clock()
    ks = np.geomspace(k_max, k_min, n_k)
    kswp = k_sweep(system, ks)
    k_pts = k_flutter_points(system, kswp)
    tm["k_method_s"] = clock() - t0
    warn = list(pk.warnings)
    inert = [r for r in range(len(pk.points)) if all(abs(pt.g) <= G_NOISE for pt in pk.points[r] if pt.oscillatory)]
    if cont["unresolved"]:                  # SR-010 (OI-86/87): aggregated; the full list stays in the continuation record
        u = cont["unresolved"]
        warn.append(f"density continuation at V0: {len(u)} unresolved step(s), rho/rho_sweep {min(u):.6g} ... {max(u):.6g} "
                    "(list in the continuation record)")
    if not pk.all_converged():
        warn.append("p-k: some oscillatory points not converged (listed in sweep)")
    if kswp.unresolved:
        warn.append(f"k-method: {len(kswp.unresolved)} ambiguous tracking steps")
    phase("stability")
    t0 = clock()
    stab = assess_pk_sweep(system, pk) if assess else []
    div = divergence_speeds(system, V_end)
    tm["stability_s"] = clock() - t0
    phase("analysis_done")
    return FlutterAnalysis(system=system, pk=pk, pk_points=pk_pts, k_sweep=kswp, k_points=k_pts,
                           critical=_crit(system, pk, pk_pts, k_pts), stability=stab, divergence=div,
                           k_poles=k_pole_crossings(kswp), warnings=warn, continuation=dict(cont, inert_branches=inert),
                           timings=tm)
