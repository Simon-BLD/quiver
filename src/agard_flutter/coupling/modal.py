"""Frozen TM-100492 modal reference data (weakened model 3) for coupling and GAF (M5).

Source: data/processed/modal_reference_v1.0 (frozen M1 dataset, read-only; SHA-256 manifest).
* Mode shapes: published reference FE eigenvectors (TM-100492 Table 4), class CAL, converted to
  SI unit modal mass (Phi^T M Phi = I [kg]); w [m per m of modal coordinate xi], dw/dx and dw/dy
  [1/m] with the verified rotation convention (OI-04: dw/dx = -theta_y, dw/dy = +theta_x).
* Frequencies (kept SEPARATE and labelled):
    - "fe"       : published FE eigenfrequencies (TM-100492 Table 4 headers), class CAL
    - "measured" : TN D-1616 Table I measured frequencies (modes 1-4 only), class EXP
  A model using FE modes with measured frequencies is a HYBRID (Yates' recommendation, OI-15);
  it is created only through ``frequency_set='hybrid_measured_1to4'`` and labelled as such.
The GAF matrices depend on the mode SHAPES only, never on the frequencies.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data" / "processed" / "modal_reference_v1.0"
MODES_FILE = DATASET / "tm100492_weakened3_modes_SI_unit_modal_mass.csv"
META_FILE = DATASET / "metadata.json"


@dataclass(frozen=True)
class ModalSet:
    """Modal data at the 121 structural joints. Arrays (n_joints, n_modes)."""

    joint: NDArray[np.int64]
    x: NDArray[np.float64]          # [m]
    y: NDArray[np.float64]          # [m]
    constrained: NDArray[np.bool_]
    u: NDArray[np.float64]          # in-plane x displacement [m/m]
    v: NDArray[np.float64]          # in-plane y displacement [m/m]
    w: NDArray[np.float64]          # normal displacement, +z [m/m]
    dwdx: NDArray[np.float64]       # [1/m]
    dwdy: NDArray[np.float64]       # [1/m]
    mode_ids: tuple[int, ...]
    freq_hz: NDArray[np.float64]
    freq_label: str
    freq_class: tuple[str, ...]
    mode_names: tuple[str, ...]
    meta: dict = field(default_factory=dict)

    @property
    def n_modes(self) -> int:
        return len(self.mode_ids)

    @property
    def omega(self) -> NDArray[np.float64]:
        return 2 * np.pi * self.freq_hz

    def stiffness_matrix(self) -> NDArray[np.float64]:
        """K_hh = diag(omega^2) [N/m per kg of modal mass], unit modal mass M_hh = I [kg]."""
        return np.diag(self.omega**2)

    def scaled(self, s: NDArray) -> "ModalSet":
        """Modes multiplied by s (per mode) -- for scaling-invariance tests (modal mass becomes s^2)."""
        s = np.asarray(s, dtype=float)
        return ModalSet(self.joint, self.x, self.y, self.constrained, self.u * s, self.v * s, self.w * s,
                        self.dwdx * s, self.dwdy * s, self.mode_ids, self.freq_hz, self.freq_label + " (scaled)",
                        self.freq_class, self.mode_names, dict(self.meta, scale=s.tolist()))


MODE_NAMES = ("1st bending", "1st torsion", "2nd bending", "2nd torsion", "3rd-bending type", "in-plane fore-aft")


def load_weakened3(modes: tuple[int, ...] = (1, 2, 3, 4), frequency_set: str = "fe") -> ModalSet:
    """Load modes (1-based ids) of weakened model 3.

    frequency_set: 'fe' (published FE, baseline) | 'hybrid_measured_1to4' (FE shapes + measured
    TN D-1616 frequencies for modes 1-4; modes > 4 keep FE frequencies and are flagged)."""
    with open(META_FILE, encoding="utf-8") as fh:
        meta = json.load(fh)
    m4 = meta["models"]["4"]
    fe = np.array(m4["fe_frequencies_Hz_as_printed"], dtype=float)
    meas = np.array(list(m4["measured_frequencies_Hz_TND1616_TableI"].values()), dtype=float)
    with open(MODES_FILE, encoding="utf-8") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    joint = np.array([int(r["joint"]) for r in rows])
    x = np.array([float(r["x_m"]) for r in rows])
    y = np.array([float(r["y_m"]) for r in rows])
    con = np.array([r["constrained"] in ("1", "True", "true") for r in rows])

    def col(q):
        return np.column_stack([[float(r[f"m{m}_{q}"]) for r in rows] for m in modes])
    idx = np.array(modes) - 1
    if frequency_set == "fe":
        f, cls, label = fe[idx], tuple("CAL (published FE)" for _ in modes), "published FE frequencies"
    elif frequency_set == "hybrid_measured_1to4":
        f = np.array([meas[i] if i < 4 else fe[i] for i in idx])
        cls = tuple("EXP (measured, TN D-1616 Table I)" if i < 4 else "CAL (published FE; no measured value)" for i in idx)
        label = "HYBRID: published FE mode shapes + measured frequencies (modes 1-4)"
    else:
        raise ValueError(f"unknown frequency set {frequency_set!r}")
    return ModalSet(joint=joint, x=x, y=y, constrained=con, u=col("u"), v=col("v"), w=col("w"), dwdx=col("dwdx"),
                    dwdy=col("dwdy"), mode_ids=tuple(modes), freq_hz=f, freq_label=label, freq_class=cls,
                    mode_names=tuple(MODE_NAMES[i] for i in idx),
                    meta={"source": str(MODES_FILE.relative_to(ROOT)).replace("\\", "/"), "frozen_version": meta["version"],
                          "frequency_set": frequency_set})


def mode_metrics(ms: ModalSet) -> list[dict]:
    """Identification metrics per mode (independent of frequencies): spanwise sign changes of w
    along the mid-chord row, chordwise sign change at the tip, in-plane/out-of-plane rms ratio."""
    out = []
    span_rows = np.unique(np.round(ms.y, 6))
    tip = np.isclose(ms.y, span_rows[-1])
    for i in range(ms.n_modes):
        w = ms.w[:, i]
        # mean w per span station (bending content) and its sign changes
        wm = np.array([w[np.isclose(ms.y, s)].mean() for s in span_rows[1:]])
        sc_span = int(np.sum(np.diff(np.sign(wm[np.abs(wm) > 1e-3 * np.abs(wm).max()])) != 0))
        wt = w[tip][np.argsort(ms.x[tip])]
        sc_tip = int(np.sum(np.diff(np.sign(wt[np.abs(wt) > 1e-3 * np.abs(wt).max()])) != 0))
        inplane = float(np.sqrt(np.mean(ms.u[:, i] ** 2 + ms.v[:, i] ** 2)) / np.sqrt(np.mean(w**2)))
        out.append({"mode": ms.mode_ids[i], "name": ms.mode_names[i], "span_sign_changes": sc_span,
                    "tip_chordwise_sign_changes": sc_tip, "inplane_over_outofplane_rms": inplane})
    return out
