"""Generic export of tracked p-k eigensolutions (schema pk-eigensolution-export/1; M8.5, CP-002).

Serialisation only. Input: an ``AeroelasticSystem``, the ``PKSweep`` it produced (``pk_solver.pk_sweep``) and optionally
the g = 0 crossing points (``pk_solver.pk_flutter_points``). Nothing here changes a solver setting or a label; the only
numerical work is a re-evaluation of each stored point (QEP at the stored (V, k), formulation Eq. 4.1) to verify the
residual, the eigenvalue / eigenvector pairing and the branch continuity. No benchmark-specific constant is used: b_ref,
the mass matrix and the DOF names come from the system object.

Conventions (docs/m8_5_preregistration.md §2):
* time dependence xi(t) = Re[a x e^{pt}], p = sigma + i omega = omega (gamma + i), omega > 0; g = 2 Re p / Im p;
  f = Im p / (2 pi) [Hz]; k = Im p b_ref / V [-] (V in m/s, b_ref in m).
* ``x_raw``: displacement block of the companion state z = [x; p x] exactly as returned by the solver (unit 2-norm,
  LAPACK phase), generalised coordinates of the system (units ``system.dof_units``). Never a state vector.
* display phase reference: j_ref = argmax_i |x_i|^2 M_ii, c = conj(x_jref) / |x_jref| (|c| = 1); x_disp = c x_raw.
  Stored as metadata only; ``x_raw`` is never modified, and relative phases are invariant under c.

Validity classes (pre-registration §3.4): 0 valid, 1 uncertain (branch tracking), 2 invalid (no mode shape).
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from agard_flutter.mode_tracking import assign, mac
from agard_flutter.pk_solver import pk_eigensystem
from agard_flutter.quadratic_eigenvalue import qep_residual

SCHEMA = "pk-eigensolution-export/1"

# Pre-registered criteria (docs/m8_5_preregistration.md §3); never tuned after the results.
CRITERIA = {
    "norm_tol": 1e-12,          # N1 | ||x_raw||_2 - 1 |
    "phase_factor_tol": 1e-12,  # N2 | |c| - 1 |, | x_disp - c x_raw |, Im x_disp[jref]
    "phase_angle_tol": 1e-9,    # N2 relative phase preservation [rad]
    "phase_min_abs": 1e-8,      # N2 components below this are excluded from the angle test
    "residual_solver": 1e-10,   # N3a
    "residual_recomputed": 1e-9,  # N3b
    "consistency_rel": 1e-9,    # N4 |p' - p| / |p|
    "uniqueness_ratio": 10.0,   # N4 second-nearest / nearest distance
    "pairing_mac": 1e-9,        # N5 1 - MAC(x, x')
    "derived_rel": 1e-12,       # N6
    "mac_step": 0.90,           # T1
    "mac_select": 0.90,         # T4
    "assign_w_p": 0.5,          # T2/T3 (mode_tracking.assign defaults)
    "assign_margin_min": 0.01,
    "close_rel": 0.05,          # close-modes flag (informational)
    "envelope_g_max": 0.10,     # envelope display limit |g| (pre-registration §3.5)
    "neutral_g": 1e-6,          # neutral label
    "inert_g": 1e-9,            # inert branch (M3b §4.5)
}

# reason / information bits of ``flags``
FLAGS = {
    "NOT_CONVERGED": 1 << 0, "NON_OSCILLATORY": 1 << 1, "RESIDUAL": 1 << 2, "CONSISTENCY": 1 << 3, "PAIRING": 1 << 4,
    "NORMALISATION": 1 << 5, "LOW_SELECTION_MAC": 1 << 6, "LOW_STEP_MAC_PREV": 1 << 7, "LOW_STEP_MAC_NEXT": 1 << 8,
    "ASSIGN_SWAP_PREV": 1 << 9, "ASSIGN_SWAP_NEXT": 1 << 10, "ASSIGN_AMBIGUOUS_PREV": 1 << 11,
    "ASSIGN_AMBIGUOUS_NEXT": 1 << 12, "CLOSE_MODES": 1 << 13, "INERT_BRANCH": 1 << 14, "STRONGLY_DAMPED": 1 << 15,
}
INVALID_BITS = ("NOT_CONVERGED", "NON_OSCILLATORY", "RESIDUAL", "CONSISTENCY", "PAIRING", "NORMALISATION")
UNCERTAIN_BITS = ("LOW_SELECTION_MAC", "LOW_STEP_MAC_PREV", "LOW_STEP_MAC_NEXT", "ASSIGN_SWAP_PREV", "ASSIGN_SWAP_NEXT",
                  "ASSIGN_AMBIGUOUS_PREV", "ASSIGN_AMBIGUOUS_NEXT")
STATUS = {0: "valid", 1: "uncertain", 2: "invalid"}


def flag_names(bits: int) -> list[str]:
    return [k for k, v in FLAGS.items() if bits & v]


def phase_reference(x: NDArray, M: NDArray) -> tuple[int, complex]:
    """(j_ref, c): dominant generalised coordinate (|x_i|^2 M_ii, lowest index on ties) and the unit factor
    c = conj(x_j)/|x_j| that makes x_j real positive. Display metadata only."""
    w = np.abs(x) ** 2 * np.real(np.diag(M))
    j = int(np.flatnonzero(w == w.max())[0])
    a = x[j]
    return j, (complex(np.conj(a) / abs(a)) if abs(a) > 0 else 1.0 + 0j)


@dataclass
class Recheck:
    residual: float          # N3b
    consistency: float       # N4 |p' - p| / |p|
    uniqueness: float        # N4 second-nearest / nearest distance (inf if nearest distance is 0)
    pairing: float           # N5 1 - MAC(x, x')
    index: int               # column of the selected pair in the QEP solution at (V, k)
    spectrum: NDArray        # all 2n eigenvalues of that QEP, solver order
    gap: float               # nearest other eigenvalue of the same QEP, relative to |p|


def recheck(system, V: float, k: float, p: complex, x: NDArray) -> Recheck:
    """Re-solve the QEP at the stored (V [m/s], k [-]) and verify the stored pair (criteria N3b, N4, N5)."""
    ps, X, mats = pk_eigensystem(system, V, k)
    d = np.abs(ps - p)
    order = np.argsort(d, kind="stable")
    j = int(order[0])
    d1, d2 = float(d[order[0]]), float(d[order[1]]) if len(d) > 1 else np.inf
    scale = max(abs(p), 1e-300)
    others = np.delete(ps, j)
    return Recheck(residual=qep_residual(*mats, complex(p), x), consistency=d1 / scale,
                   uniqueness=(d2 / d1) if d1 > 0 else np.inf, pairing=1.0 - mac(x, X[:, j], system.weight),
                   index=j, spectrum=ps, gap=float(np.min(np.abs(others - p)) / scale) if others.size else np.inf)


def _step_checks(system, P: NDArray, Xs: NDArray, osc: NDArray, i: int, crit: dict):
    """T1-T3 between sweep points i-1 and i for the roots oscillatory at both.

    Returns per root: step MAC (NaN if not applicable), swap flag, ambiguous flag. The assignment is
    ``mode_tracking.assign`` (Hungarian, cost (1 - MAC) + w_p |dp| / max|p_prev|); the per-root margin uses the same cost
    and the same rule as ``assign`` (alt - best < max(2 best, margin_min)), and must agree with its global flag."""
    nR = P.shape[0]
    mac_step = np.full(nR, np.nan)
    swap = np.zeros(nR, bool)
    amb = np.zeros(nR, bool)
    rows = [r for r in range(nR) if osc[r, i - 1] and osc[r, i]]
    for r in rows:
        mac_step[r] = mac(Xs[r, i - 1], Xs[r, i], system.weight)
    if len(rows) < 1:
        return mac_step, swap, amb, True
    prev_p, new_p = P[rows, i - 1], P[rows, i]
    prev_X, new_X = Xs[rows, i - 1].T, Xs[rows, i].T
    a = assign(prev_p, prev_X, new_p, new_X, system.weight, w_p=crit["assign_w_p"], mac_min=crit["mac_step"],
               margin_min=crit["assign_margin_min"])
    W = system.weight
    Mc = np.array([[mac(prev_X[:, u], new_X[:, v], W) for v in range(len(rows))] for u in range(len(rows))])
    scale = max(float(np.max(np.abs(prev_p))), 1e-300)
    cost = (1.0 - Mc) + crit["assign_w_p"] * np.abs(prev_p[:, None] - new_p[None, :]) / scale
    per = np.zeros(len(rows), bool)
    for u, r in enumerate(rows):
        swap[r] = int(a.index[u]) != u
        per[u] = a.mac[u] < crit["mac_step"]
        if len(rows) > 1:
            best = cost[u, a.index[u]]
            alt = float(np.min(np.delete(cost[u], a.index[u])))
            per[u] |= alt - best < max(2.0 * best, crit["assign_margin_min"])
        amb[r] = per[u]
    return mac_step, swap, amb, bool(per.any()) == bool(a.ambiguous)


def export_sweep(system, sweep, crossings: list | None = None, crit: dict | None = None) -> tuple[dict, dict]:
    """Arrays and a JSON-ready summary for one p-k sweep.

    Parameters: system (AeroelasticSystem), sweep (PKSweep; points[r][i]), crossings (pk_flutter_points output).
    Returns (arrays, summary). Array shapes: nR tracked roots, nV velocities, n DOFs. Velocity V [m/s]; p [1/s];
    k [-]; f [Hz]; x [system.dof_units]."""
    crit = dict(CRITERIA if crit is None else crit)
    V = np.asarray(sweep.V, float)
    nR, nV, n = len(sweep.points), len(V), system.n
    M = np.asarray(system.M)
    b = float(system.b_ref)
    P = np.zeros((nR, nV), complex)
    Xs = np.zeros((nR, nV, n), complex)
    conv = np.zeros((nR, nV), bool)
    osc = np.zeros((nR, nV), bool)
    iters = np.zeros((nR, nV), np.int32)
    method = np.empty((nR, nV), dtype="<U24")
    res_solver = np.zeros((nR, nV))
    sel_mac = np.zeros((nR, nV))
    k = np.zeros((nR, nV))
    for r, col in enumerate(sweep.points):
        for i, pt in enumerate(col):
            if abs(pt.V - V[i]) > 1e-12 * V[i]:
                raise ValueError(f"root {r}: point {i} has V={pt.V!r}, sweep V={V[i]!r}")
            P[r, i], Xs[r, i] = pt.p, np.asarray(pt.x)
            conv[r, i], osc[r, i], iters[r, i], method[r, i] = pt.converged, pt.oscillatory, pt.iterations, pt.method
            res_solver[r, i], sel_mac[r, i], k[r, i] = pt.residual, pt.selection_mac, pt.k
    # per-point re-evaluation
    res_re = np.zeros((nR, nV)); cons = np.zeros((nR, nV)); uniq = np.zeros((nR, nV)); pair = np.zeros((nR, nV))
    qidx = np.zeros((nR, nV), np.int32); spec = np.zeros((nR, nV, 2 * n), complex); gap = np.zeros((nR, nV))
    gm = np.zeros((nR, nV)); jref = np.zeros((nR, nV), np.int32); cref = np.zeros((nR, nV), complex)
    norm_err = np.zeros((nR, nV))
    for r in range(nR):
        for i in range(nV):
            x = Xs[r, i]
            rc = recheck(system, V[i], k[r, i], P[r, i], x)
            res_re[r, i], cons[r, i], uniq[r, i], pair[r, i] = rc.residual, rc.consistency, rc.uniqueness, rc.pairing
            qidx[r, i], gap[r, i] = rc.index, rc.gap
            spec[r, i, :len(rc.spectrum)] = rc.spectrum
            gm[r, i] = float(np.real(np.conj(x) @ M @ x))
            jref[r, i], cref[r, i] = phase_reference(x, M)
            norm_err[r, i] = abs(np.linalg.norm(x) - 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(osc, 2.0 * P.real / P.imag, np.nan)
        f = np.where(osc, P.imag / (2 * np.pi), np.nan)
    # branch continuity (T1-T3), recorded on both end points of every step
    mac_prev = np.full((nR, nV), np.nan); mac_next = np.full((nR, nV), np.nan)
    swap_prev = np.zeros((nR, nV), bool); swap_next = np.zeros((nR, nV), bool)
    amb_prev = np.zeros((nR, nV), bool); amb_next = np.zeros((nR, nV), bool)
    assign_consistent = True
    for i in range(1, nV):
        ms, sw, am, ok = _step_checks(system, P, Xs, osc, i, crit)
        assign_consistent &= ok
        mac_prev[:, i], mac_next[:, i - 1] = ms, ms
        swap_prev[:, i], swap_next[:, i - 1] = sw, sw
        amb_prev[:, i], amb_next[:, i - 1] = am, am
    # close modes (other tracked oscillatory roots at the same V)
    close = np.full((nR, nV), np.inf)
    for i in range(nV):
        for r in range(nR):
            if not osc[r, i]:
                continue
            d = [abs(P[s, i] - P[r, i]) / abs(P[r, i]) for s in range(nR) if s != r and osc[s, i]]
            close[r, i] = min(d) if d else np.inf
    inert = np.array([all(abs(g[r, i]) <= crit["inert_g"] for i in range(nV) if osc[r, i]) for r in range(nR)])
    flags = np.zeros((nR, nV), np.int32)
    F = FLAGS
    for r in range(nR):
        for i in range(nV):
            fl = 0
            fl |= F["NOT_CONVERGED"] * (not conv[r, i])
            fl |= F["NON_OSCILLATORY"] * (not osc[r, i])
            fl |= F["RESIDUAL"] * (not (res_solver[r, i] <= crit["residual_solver"] and res_re[r, i] <= crit["residual_recomputed"]))
            fl |= F["CONSISTENCY"] * (not (cons[r, i] <= crit["consistency_rel"] and uniq[r, i] >= crit["uniqueness_ratio"]))
            fl |= F["PAIRING"] * (not pair[r, i] <= crit["pairing_mac"])
            fl |= F["NORMALISATION"] * (not norm_err[r, i] <= crit["norm_tol"])
            fl |= F["LOW_SELECTION_MAC"] * (osc[r, i] and sel_mac[r, i] < crit["mac_select"])
            fl |= F["LOW_STEP_MAC_PREV"] * (np.isfinite(mac_prev[r, i]) and mac_prev[r, i] < crit["mac_step"])
            fl |= F["LOW_STEP_MAC_NEXT"] * (np.isfinite(mac_next[r, i]) and mac_next[r, i] < crit["mac_step"])
            fl |= F["ASSIGN_SWAP_PREV"] * bool(swap_prev[r, i])
            fl |= F["ASSIGN_SWAP_NEXT"] * bool(swap_next[r, i])
            fl |= F["ASSIGN_AMBIGUOUS_PREV"] * bool(amb_prev[r, i])
            fl |= F["ASSIGN_AMBIGUOUS_NEXT"] * bool(amb_next[r, i])
            fl |= F["CLOSE_MODES"] * bool(close[r, i] <= crit["close_rel"])
            fl |= F["INERT_BRANCH"] * bool(inert[r])
            fl |= F["STRONGLY_DAMPED"] * bool(osc[r, i] and abs(g[r, i]) > crit["envelope_g_max"])
            flags[r, i] = fl
    inv_mask = sum(F[b_] for b_ in INVALID_BITS)
    unc_mask = sum(F[b_] for b_ in UNCERTAIN_BITS)
    status = np.where(flags & inv_mask, 2, np.where(flags & unc_mask, 1, 0)).astype(np.int8)
    envelope = (status < 2) & osc & (np.abs(np.nan_to_num(g, nan=np.inf)) <= crit["envelope_g_max"])
    arrays = {
        "V": V, "p": P, "k": k, "g": g, "f": f, "x_raw": Xs, "converged": conv, "oscillatory": osc, "iterations": iters,
        "method": method, "residual_solver": res_solver, "residual_recomputed": res_re, "consistency": cons,
        "uniqueness": uniq, "pairing": pair, "qep_index": qidx, "qep_spectrum": spec, "spectral_gap": gap,
        "selection_mac": sel_mac, "mac_prev": mac_prev, "mac_next": mac_next, "close_rel": close,
        "generalised_mass": gm, "phase_ref_index": jref, "phase_ref_factor": cref, "flags": flags, "status": status,
        "envelope_ok": envelope, "inert_branch": inert,
    }
    cr = crossing_arrays(system, crossings or [], n)
    arrays.update(cr)
    summary = {
        "n_roots": nR, "n_velocities": nV, "n_dof": n, "dof_names": list(system.dof_names), "dof_units": list(system.dof_units),
        "b_ref_m": b, "rho_kg_m3": float(system.rho),
        "counts": {STATUS[s]: int(np.sum(status == s)) for s in STATUS},
        "counts_by_root": [{STATUS[s]: int(np.sum(status[r] == s)) for s in STATUS} for r in range(nR)],
        "flag_counts": {name: int(np.sum((flags & bit) > 0)) for name, bit in FLAGS.items()},
        "max": {"norm_error": float(norm_err.max()),
                "residual_solver_valid": _mx(res_solver, status < 2), "residual_recomputed_valid": _mx(res_re, status < 2),
                "consistency_valid": _mx(cons, status < 2), "pairing_valid": _mx(pair, status < 2)},
        "min": {"step_mac": float(np.nanmin(mac_prev)) if np.isfinite(mac_prev).any() else None,
                "uniqueness_valid": _mn(uniq, status < 2), "selection_mac_oscillatory": _mn(sel_mac, osc)},
        "assign_rule_consistent": bool(assign_consistent),
        "uncertain_points": [{"root": int(r), "V": float(V[i]), "flags": flag_names(int(flags[r, i])),
                              "mac_prev": _f(mac_prev[r, i]), "mac_next": _f(mac_next[r, i]),
                              "selection_mac": float(sel_mac[r, i])}
                             for r in range(nR) for i in range(nV) if status[r, i] == 1],
        "invalid_points": [{"root": int(r), "V": float(V[i]), "method": str(method[r, i]),
                            "flags": [n_ for n_ in flag_names(int(flags[r, i])) if n_ in INVALID_BITS]}
                           for r in range(nR) for i in range(nV) if status[r, i] == 2],
        "inert_roots": [int(r) for r in range(nR) if inert[r]],
        "phase_ref_changes": [{"root": int(r), "V": float(V[i]), "from": int(jref[r, i - 1]), "to": int(jref[r, i])}
                              for r in range(nR) for i in range(1, nV) if jref[r, i] != jref[r, i - 1] and osc[r, i] and osc[r, i - 1]],
        "crossings": [{"root": int(cr["crit_root"][c]), "V": float(cr["crit_V"][c]), "direction": str(cr["crit_direction"][c]),
                       "f_hz": float(cr["crit_p"][c].imag / (2 * np.pi)), "k": float(cr["crit_k"][c]),
                       "residual_recomputed": float(cr["crit_residual_recomputed"][c]),
                       "pairing": float(cr["crit_pairing"][c])} for c in range(len(cr["crit_V"]))],
        "warnings": list(sweep.warnings), "refinements": int(sweep.refinements),
    }
    return arrays, summary


def crossing_arrays(system, crossings: list, n: int) -> dict:
    """g = 0 crossings (pk_flutter_points) with their eigenvectors and the same re-evaluation checks."""
    nc = len(crossings)
    out = {"crit_V": np.zeros(nc), "crit_root": np.zeros(nc, np.int32), "crit_p": np.zeros(nc, complex),
           "crit_k": np.zeros(nc), "crit_x_raw": np.zeros((nc, n), complex), "crit_direction": np.empty(nc, "<U12"),
           "crit_residual_solver": np.zeros(nc), "crit_residual_recomputed": np.zeros(nc), "crit_consistency": np.zeros(nc),
           "crit_pairing": np.zeros(nc), "crit_converged": np.zeros(nc, bool), "crit_bracket_V": np.zeros((nc, 2)),
           "crit_phase_ref_index": np.zeros(nc, np.int32), "crit_phase_ref_factor": np.zeros(nc, complex)}
    M = np.asarray(system.M)
    for c, d in enumerate(crossings):
        pt = d["point"]
        x = np.asarray(pt.x)
        rc = recheck(system, d["V"], pt.k, pt.p, x)
        j, cf = phase_reference(x, M)
        out["crit_V"][c], out["crit_root"][c], out["crit_p"][c], out["crit_k"][c] = d["V"], d["branch"], pt.p, pt.k
        out["crit_x_raw"][c], out["crit_direction"][c] = x, d["direction"]
        out["crit_residual_solver"][c], out["crit_residual_recomputed"][c] = pt.residual, rc.residual
        out["crit_consistency"][c], out["crit_pairing"][c], out["crit_converged"][c] = rc.consistency, rc.pairing, pt.converged
        out["crit_bracket_V"][c] = d["bracket_V"]
        out["crit_phase_ref_index"][c], out["crit_phase_ref_factor"][c] = j, cf
    return out


def _mx(a, m):
    return float(np.max(a[m])) if np.any(m) else None


def _mn(a, m):
    return float(np.min(a[m])) if np.any(m) else None


def _f(v):
    return None if not np.isfinite(v) else float(v)


def npz_bytes(arrays: dict, meta: dict) -> bytes:
    """Deterministic NPZ: members in sorted key order, fixed zip timestamps, no pickled objects; ``meta`` stored as
    a JSON string array ``meta_json``."""
    buf = io.BytesIO()
    items = dict(arrays)
    items["meta_json"] = np.array(json.dumps(meta, sort_keys=True, separators=(",", ":")))
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(items):
            a = np.asarray(items[key])
            if a.dtype == object:
                raise TypeError(f"{key}: object arrays are not allowed")
            b = io.BytesIO()
            np.lib.format.write_array(b, a, allow_pickle=False)
            zi = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, b.getvalue())
    return buf.getvalue()


def load_npz(path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files if k != "meta_json"}
        meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
    return arrays, meta


def display_vector(x_raw: NDArray, factor: complex) -> NDArray:
    """x_disp = c x_raw (pure phase rotation, |c| = 1)."""
    return np.asarray(x_raw) * factor
