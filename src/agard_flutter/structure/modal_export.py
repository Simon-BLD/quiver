"""CalculiX modal results -> joint modal data, correlation with the published modes, export/import (M3, brief §6, §9).

Joint extraction: the 121 TM joints are mesh nodes at every level (geometry.py), so no spatial interpolation is needed
for shells. Solids: u, v, w at the mid-plane node (zeta = 0); slopes from the planform 8-node quads with
w = (w_bottom + w_top)/2 (fe_mass.nodal_slopes).

Normalisation: CalculiX eigenvectors are mass-normalised, phi^T M phi = 1 kg (checked from the .dat effective masses
and independently by fe_mass). With phi dimensionless (m per m of xi), this is the project convention (formulation §1.2):
the exported modes need no rescaling. The independent Python check factor is logged in the metadata.

MAC (formulation Eq. 1.5): real modes, MAC_ij = (a_i . b_j)^2 / ((a_i . a_i)(b_j . b_j)) -- independent of normalisation
and sign. Default vector: w at the free joints (joints 3-9 excluded, M1 §8). Pairing: Hungarian assignment on 1 - MAC.
Scale factor s_i = (phi_pub . phi_fe)/(phi_fe . phi_fe) on w at the free joints: for identical mass normalisation and
shapes |s| = 1; it is reported (sign aligned) and NEVER applied.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..coupling.modal import MODE_NAMES, ModalSet, load_weakened3
from .fe_mass import nodal_slopes
from .geometry import Mesh


def joint_modes(mesh: Mesh, frd: dict, n_modes: int | None = None) -> dict:
    """(121, n_modes) arrays u, v, w, dwdx, dwdy at the TM joints (joint order 1..121)."""
    pos = {int(n): k for k, n in enumerate(frd["node_ids"])}
    U = frd["U"] if n_modes is None else frd["U"][:n_modes]
    jn = np.array([pos[int(n)] for n in mesh.joint_nodes])
    slope_nodes = mesh.joint_nodes if mesh.kind == "S8R" else mesh.meta["joint_bottom"]
    out = {c: U[:, jn, k].T for k, c in enumerate("uvw")}
    sx, sy = [], []
    for m in range(U.shape[0]):
        dx, dy = nodal_slopes(mesh, U[m, :, 2], slope_nodes)
        sx.append(dx)
        sy.append(dy)
    out["dwdx"], out["dwdy"] = np.array(sx).T, np.array(sy).T
    return out


def mac_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """MAC between columns of A (n x p) and B (n x q)."""
    num = (A.T @ B) ** 2
    return num / np.outer(np.sum(A * A, axis=0), np.sum(B * B, axis=0))


def pair_modes(mac: np.ndarray) -> np.ndarray:
    """index[i] = column of mac paired with row i (maximum total MAC)."""
    r, c = linear_sum_assignment(1.0 - mac)
    idx = np.full(mac.shape[0], -1)
    idx[r] = c
    return idx


def correlate(jm: dict, freq_hz: np.ndarray, ref: ModalSet | None = None) -> dict:
    """Correlation of FE joint modes with the published Table 4 modes (frozen v1.0, CAL)."""
    ref = ref or load_weakened3((1, 2, 3, 4, 5, 6))
    free = ~ref.constrained
    A = ref.w[free]
    Bm = jm["w"][free]
    mac_w = mac_matrix(A, Bm)
    full_ref = np.vstack([ref.u[free], ref.v[free], ref.w[free]])
    full_fe = np.vstack([jm["u"][free], jm["v"][free], jm["w"][free]])
    mac_uvw = mac_matrix(full_ref, full_fe)
    # pairing on the full vector (mode 6 is in-plane); report both MACs for the pairs
    idx = pair_modes(mac_uvw)
    pairs = []
    for i, j in enumerate(idx):
        s = float(A[:, i] @ Bm[:, j] / (Bm[:, j] @ Bm[:, j]))
        su = float(full_ref[:, i] @ full_fe[:, j] / (full_fe[:, j] @ full_fe[:, j]))
        pairs.append({"ref_mode": i + 1, "fe_mode": int(j) + 1, "f_ref_hz": float(ref.freq_hz[i]),
                      "f_fe_hz": float(freq_hz[j]), "freq_err": float(freq_hz[j] / ref.freq_hz[i] - 1),
                      "mac_w": float(mac_w[i, j]), "mac_uvw": float(mac_uvw[i, j]), "scale_w": s, "scale_uvw": su})
    return {"mac_w": mac_w, "mac_uvw": mac_uvw, "pairs": pairs}


def motion_metrics(jm: dict, ref_constrained: np.ndarray, x: np.ndarray, y: np.ndarray) -> list[dict]:
    """Relative bending / torsion / in-plane content per mode at the free joints:
    in-plane = rms(u, v)/rms(w); torsion share = fraction of w variance explained by a chordwise-linear term about the
    local mid-chord at each span station beyond the station mean (bending share = 1 - torsion share - residual)."""
    out = []
    rows = np.unique(np.round(y, 9))
    for m in range(jm["w"].shape[1]):
        w = jm["w"][:, m]
        tot = mean_var = lin_var = 0.0
        for yy in rows[1:]:
            sel = np.isclose(y, yy) & ~ref_constrained
            ww, xx = w[sel], x[sel] - x[sel].mean()
            mu = ww.mean()
            slope = (xx @ (ww - mu)) / (xx @ xx)
            tot += ww @ ww
            mean_var += len(ww) * mu * mu
            lin_var += slope**2 * (xx @ xx)
        ip = float(np.sqrt(np.mean(jm["u"][:, m] ** 2 + jm["v"][:, m] ** 2)) / max(np.sqrt(np.mean(w**2)), 1e-300))
        out.append({"bending_share": mean_var / tot, "torsion_share": lin_var / tot,
                    "residual_share": 1 - (mean_var + lin_var) / tot, "inplane_over_outofplane": ip})
    return out


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def export_npz(path: Path, model_id: str, jm: dict, freq_hz: np.ndarray, joints_xy: tuple, constrained: np.ndarray,
               generalized_mass: np.ndarray, meta: dict) -> Path:
    """fem/modal_output/<model_id>.npz (arrays) + <model_id>.json (metadata incl. checksums of the npz and inputs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x, y = joints_xy
    w2 = (2 * np.pi * np.asarray(freq_hz)) ** 2
    np.savez(path.with_suffix(".npz"), joint=np.arange(1, 122), x=x, y=y, constrained=constrained,
             u=jm["u"], v=jm["v"], w=jm["w"], dwdx=jm["dwdx"], dwdy=jm["dwdy"], freq_hz=np.asarray(freq_hz),
             generalized_mass_kg=np.asarray(generalized_mass), generalized_stiffness_N_m=np.asarray(generalized_mass) * w2)
    m = dict(meta, model_id=model_id, npz_sha256=sha256_file(path.with_suffix(".npz")),
             units={"x, y": "m", "u, v, w": "m per m of modal coordinate (dimensionless)", "dwdx, dwdy": "1/m",
                    "freq_hz": "Hz", "generalized_mass_kg": "kg (phi^T M phi)", "generalized_stiffness_N_m": "N/m"},
             coordinate_system="x aft, y outboard, z up, origin root LE (project); joints = TM-100492 Table 2",
             normalisation="unit modal mass phi^T M phi = 1 kg (CalculiX mass normalisation), not rescaled",
             rotation_convention="dwdx = +dw/dx, dwdy = +dw/dy (NOT the TM printed columns)")
    path.with_suffix(".json").write_text(json.dumps(m, indent=1, default=float) + "\n", encoding="utf-8")
    return path.with_suffix(".npz")


def load_fem_modalset(path: Path, modes: tuple[int, ...] | None = None, verify: bool = True) -> ModalSet:
    """Import an exported FE modal set as a ModalSet (M5 coupling / M6 flutter interface). The checksum in the JSON
    metadata is verified. Mode ids are the FE mode numbers; names from the correlation stored in the metadata."""
    path = Path(path).with_suffix(".npz")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if verify and sha256_file(path) != meta["npz_sha256"]:
        raise ValueError(f"checksum mismatch for {path}")
    d = np.load(path)
    nm = d["w"].shape[1]
    modes = tuple(range(1, nm + 1)) if modes is None else tuple(modes)
    ix = np.array(modes) - 1
    names = meta.get("mode_names", [f"FE mode {i}" for i in range(1, nm + 1)])
    return ModalSet(joint=d["joint"], x=d["x"], y=d["y"], constrained=d["constrained"].astype(bool),
                    u=d["u"][:, ix], v=d["v"][:, ix], w=d["w"][:, ix], dwdx=d["dwdx"][:, ix], dwdy=d["dwdy"][:, ix],
                    mode_ids=modes, freq_hz=d["freq_hz"][ix], freq_label=f"CalculiX FE model {meta['model_id']}",
                    freq_class=tuple(meta.get("freq_class", "FE (M3)") for _ in modes),
                    mode_names=tuple(names[i] for i in ix),
                    meta={"source": str(path), "model_id": meta["model_id"], "npz_sha256": meta["npz_sha256"]})


__all__ = ["joint_modes", "mac_matrix", "pair_modes", "correlate", "motion_metrics", "export_npz", "load_fem_modalset",
           "MODE_NAMES"]
