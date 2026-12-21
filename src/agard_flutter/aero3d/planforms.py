"""Planforms: AGARD 445.6 (from the data register) and generic verification wings.

AGARD 445.6 2.5-ft wall-mounted semispan model (FE planform, register G02, G04, G06, G07, verified
in M1): root chord 0.557784 m at y = 0, tip chord 0.368198 m at y = 0.762 m, tip LE offset
0.809396 m; quarter-chord sweep 45 deg (G13). Planar (symmetric NACA 65A004, zero incidence,
G19/G27). The aerodynamic mesh is a flat trapezoid in z = 0 with a symmetry plane at y = 0
(wall mount, formulation §3.2). b_ref = 0.279349 m (register G29) for the reduced frequency.
Values are loaded from data/processed/aero/agard4456_planform.json (written by
tools/m4/build_agard_planform.py from the register) -- no hard-coded benchmark numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

from .mesh import AeroMesh, trapezoidal_wing

ROOT = Path(__file__).resolve().parents[3]
AGARD_PLANFORM = ROOT / "data" / "processed" / "aero" / "agard4456_planform.json"


def load_agard_planform(path: Path = AGARD_PLANFORM) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def agard_mesh(n_chord: int, n_span: int, chord_spacing: str = "uniform", span_spacing: str = "uniform",
               path: Path = AGARD_PLANFORM) -> AeroMesh:
    """Planar AGARD 445.6 half-wing mesh (y >= 0), n_chord x n_span trapezoidal boxes.
    Historical reference discretisation: 16 chordwise x 32 spanwise, equal spacing
    (Stanford & Jacobson, MSC/Nastran DLM)."""
    p = load_agard_planform(path)
    m = trapezoidal_wing(root_le=(0.0, 0.0, 0.0), root_chord=p["root_chord_m"],
                         tip_le=(p["tip_le_x_m"], p["semispan_m"], 0.0), tip_chord=p["tip_chord_m"],
                         n_chord=n_chord, n_span=n_span, chord_spacing=chord_spacing, span_spacing=span_spacing,
                         label=f"AGARD 445.6 {n_chord}x{n_span} ({chord_spacing}/{span_spacing})")
    m.meta.update({"b_ref_m": p["b_ref_m"], "half_area_m2": p["half_area_m2"], "register_ids": p["register_ids"]})
    return m


def rectangular_wing(semispan: float, chord: float, n_chord: int, n_span: int, chord_spacing: str = "uniform",
                     span_spacing: str = "uniform") -> AeroMesh:
    """Half rectangular wing, LE at x = 0, from y = 0 to y = semispan."""
    return trapezoidal_wing(root_le=(0, 0, 0), root_chord=chord, tip_le=(0, semispan, 0), tip_chord=chord,
                            n_chord=n_chord, n_span=n_span, chord_spacing=chord_spacing, span_spacing=span_spacing,
                            label=f"rectangular AR={2 * semispan / chord:g}")
