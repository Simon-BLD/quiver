"""Compatibility boundary: generic interface field -> existing coupling input ``agard_flutter.coupling.modal.ModalSet``
(M9.2; docs/modal_import.md §7). No change to src/: the adapter only fills the verified data structure.

ModalSet is PLANAR (x, y only) and carries u, v, w, dw/dx, dw/dy per point, which the M5 operators consume:
  'ips'      acts on w at the points          -> needs w (always present)
  'ips_rot'  acts on [w; dw/dx; dw/dy] + AGARD edge augmentation -> needs slopes AND the AGARD planform (OI-52)
  'grid'     11 x 11 AGARD joint grid only
Readiness ladder (docs/modal_import.md §7; validator distinguishes all four):
  parsed -> structurally_validated -> coupling_ready -> flutter_executable (not reachable in M9.2)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .interface import InterfaceField, model_size
from .modaldata import ModalImportError, problem

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

LEVELS = ("parsed", "structurally_validated", "coupling_ready", "flutter_executable")


def coupling_readiness(f: InterfaceField, method: str, agard_planform: bool = False, planar_tol_rel: float = 1e-9) -> dict:
    """Level reached by an interface field for a coupling method, with the reasons for stopping."""
    reasons = []
    if not f.meta.get("normalization_production_eligible"):
        return {"level": "parsed", "reasons": ["normalisation not established or a normalisation check failed "
                                               f"(status {f.meta.get('normalization_status')})"]}
    if not np.all(f.freq_hz > 0):
        return {"level": "parsed", "reasons": ["non-positive frequency"]}
    if np.ptp(f.xyz[:, 2]) > planar_tol_rel * model_size(f.xyz) or np.abs(f.xyz[:, 2]).max() > planar_tol_rel * model_size(f.xyz):
        reasons.append("interface points are not in the plane z = 0 of the target frame (ModalSet and the DLM mesh are planar)")
    if f.constrained is None:
        reasons.append("no constrained-point flags (needed to exclude clamped points)")
    if method == "ips_rot":
        if f.slopes is None:
            reasons.append("ips_rot needs slopes dw/dx, dw/dy")
        if not agard_planform:
            reasons.append("ips_rot edge augmentation is AGARD-specific (OI-52): root LE at the origin, joint spacing 0.1")
    elif method == "grid":
        reasons.append("grid spline: 11 x 11 AGARD joint grid only")
    elif method != "ips":
        reasons.append(f"unknown coupling method {method!r}")
    level = "structurally_validated" if reasons else "coupling_ready"
    reasons.append("flutter_executable: the case-driven run path is not implemented (M9.3-M9.5)")
    return {"level": level, "reasons": reasons}


def to_modalset(f: InterfaceField, mode_ids=None, require_slopes: bool = True, freq_label: str | None = None,
                mode_names=None):
    """InterfaceField (target frame = aerodynamic frame, planar z = 0) -> ModalSet. Values are copied, never altered."""
    from agard_flutter.coupling.modal import ModalSet
    P = []
    if np.abs(f.xyz[:, 2]).max() > 1e-9 * model_size(f.xyz):
        P.append(problem("NOT_PLANAR", "adapter", f"interface z up to {np.abs(f.xyz[:, 2]).max():.3g} m",
                         "ModalSet is planar: choose the target frame with the surface in z = 0"))
    if require_slopes and f.slopes is None:
        P.append(problem("NO_SLOPES", "adapter", "the field has no slopes", "extract with a slope method, or require_slopes=False for plain IPS"))
    if f.constrained is None:
        P.append(problem("NO_CONSTRAINED_FLAGS", "adapter", "constrained flags missing"))
    if not f.meta.get("normalization_production_eligible"):
        P.append(problem("NORMALIZATION", "adapter", f"normalisation status {f.meta.get('normalization_status')!r} is not "
                         "production-eligible", "supply mass evidence (docs/modal_import.md §4)"))
    if P:
        raise ModalImportError(P)
    ids = f.mode_id.tolist()
    mode_ids = tuple(ids) if mode_ids is None else tuple(mode_ids)
    ix = [ids.index(m) for m in mode_ids]
    S = f.slopes if f.slopes is not None else np.full((len(f.point_id), 2, len(ids)), np.nan)
    names = mode_names or [f"mode {m}" for m in mode_ids]
    return ModalSet(joint=np.asarray(f.point_id), x=f.xyz[:, 0].copy(), y=f.xyz[:, 1].copy(),
                    constrained=np.asarray(f.constrained, bool), u=f.translation[:, 0, ix], v=f.translation[:, 1, ix],
                    w=f.translation[:, 2, ix], dwdx=S[:, 0, ix], dwdy=S[:, 1, ix], mode_ids=mode_ids,
                    freq_hz=f.freq_hz[ix], freq_label=freq_label or f"generic import {f.meta.get('dataset_id')}",
                    freq_class=tuple("imported" for _ in mode_ids), mode_names=tuple(names),
                    meta={"source": f"aerocase interface field {f.meta.get('dataset_id')}", "adapter": "tools/aerocase/adapter.py",
                          "normalization_status": f.meta.get("normalization_status")})
