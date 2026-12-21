"""Display classification of modal pressure fields (OI-51 method, docs/m9_1_oi51_assessment.md).

Problem: a field whose amplitude is round-off (e.g. Delta c_p of an in-plane mode, ~1e-11 of the other modes) looks like a
genuine pressure distribution when its colour scale is set by its own maximum.

Method (values are NEVER modified or zeroed):
  reference scale   S_ref = max over the fields of one comparison set (same model, Mach, k) of max_e |Delta c_p,e|
  amplitude ratio   r_j   = max_e |Delta c_p,e,j| / S_ref                         (dimensionless, 0 <= r_j <= 1)
  negligible        r_j < ratio_threshold   (default 1e-6, case key output.visualization.pressure_negligible_ratio)
  colour scale      'shared'      : symmetric limits +-S_ref for every field   (magnitudes comparable across fields)
                    'per_field'   : limits +-max|field| (shape only); the label must say "normalised per field"
                    a negligible field is drawn with a warning label in either mode, never silently.
Threshold rationale (M8.6 table): the largest negligible field has r = 2.0e-11, the smallest physical field r = 6.4e-3;
1e-6 lies more than four decades from both. The threshold is a display rule, not a physical statement.
"""
from __future__ import annotations

import numpy as np

DEFAULT_RATIO = 1e-6


def amplitude_ratios(fields) -> np.ndarray:
    """fields: (n_elements, n_fields) array (complex or real). Returns r_j (n_fields,). All-zero input -> zeros."""
    F = np.abs(np.asarray(fields))
    if F.ndim != 2:
        raise ValueError("fields must be a 2-D array (elements x fields)")
    if not np.all(np.isfinite(F)):
        raise ValueError("fields contain non-finite values")
    peak = F.max(axis=0) if F.shape[0] else np.zeros(F.shape[1])
    ref = peak.max() if peak.size else 0.0
    return peak / ref if ref > 0 else np.zeros_like(peak)


def classify(fields, ratio_threshold: float = DEFAULT_RATIO) -> list[dict]:
    """Per-field display record: ratio, negligible flag, label. A set whose reference scale is zero is all negligible."""
    if not 0 < ratio_threshold < 1:
        raise ValueError("ratio_threshold must lie in (0, 1)")
    F = np.abs(np.asarray(fields))
    r = amplitude_ratios(fields)
    all_zero = not np.any(F)
    out = []
    for j, rj in enumerate(r):
        neg = bool(all_zero or rj < ratio_threshold)
        out.append({"field": j, "ratio": float(rj), "negligible": neg,
                    "label": (f"numerically negligible (max |field| = {rj:.1e} of the set maximum < {ratio_threshold:g}); "
                              "shown for completeness, not a pressure distribution") if neg else ""})
    return out


def colour_limits(fields, mode: str = "shared") -> tuple[np.ndarray, str]:
    """Symmetric colour limits per field (n_fields,) and the label to show with them."""
    F = np.abs(np.asarray(fields))
    peak = F.max(axis=0)
    if mode == "shared":
        return np.full(peak.shape, peak.max()), "shared scale: +-max over all fields of the set"
    if mode == "per_field":
        return peak.copy(), "normalised per field: colours show shape only, not magnitude"
    raise ValueError(f"unknown colour mode {mode!r} (shared | per_field)")
