"""Units of the generic aeroelastic case format (schema aeroelastic-case/1.0; docs/case_schema.md §3).

Every dimensional number in a case file is a quantity object ``{"value": <number or list>, "unit": "<unit>"}``. The unit
must belong to the quantity KIND declared by the schema field; plain numbers are allowed only for dimensionless fields
whose meaning is fixed by name (Mach number, reduced frequency, damping g, tolerances).

Conversion factors come from the project's single constant set ``agard_flutter.units`` (read only). Conversions are
multiplicative except for frequency, where ``rad/s`` is converted to the canonical Hz by f = omega / (2 pi). Absolute
temperatures only (K, degR); offset scales (degC, degF) are rejected to avoid ambiguity.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from agard_flutter.units import FT, IN, LBF, SLUG  # noqa: E402  (single source of conversion constants)

#: kind -> canonical SI unit
SI = {"length": "m", "mass": "kg", "time": "s", "frequency": "Hz", "velocity": "m/s", "density": "kg/m^3",
      "temperature": "K", "pressure": "Pa", "angle": "rad", "gas_constant": "J/(kg*K)", "area": "m^2",
      "dimensionless": "1", "mass_length2": "kg*m^2", "force": "N"}

#: pound-mass, exact by definition (international avoirdupois pound); NOT the force unit lbf
LBM = 0.45359237

#: units that are commonly confused with a mass unit, with the correction to suggest
CONFUSED_AS_MASS = {"lbf": "lbf is a FORCE (weight) unit; for mass use lbm (0.45359 kg), slug (14.594 kg) or lbf*s^2/in "
                           "(175.13 kg, the inch-pound-second mass unit)",
                    "lb": "'lb' is ambiguous: write lbm (mass) or lbf (force)",
                    "kgf": "kgf is a force unit; use kg for mass"}

#: unit -> (kind, factor to the canonical SI unit)
UNITS: dict[str, tuple[str, float]] = {
    "m": ("length", 1.0), "mm": ("length", 1e-3), "cm": ("length", 1e-2), "in": ("length", IN), "ft": ("length", FT),
    "m^2": ("area", 1.0), "in^2": ("area", IN**2), "ft^2": ("area", FT**2),
    "kg": ("mass", 1.0), "g": ("mass", 1e-3), "t": ("mass", 1e3), "slug": ("mass", SLUG), "lbf*s^2/in": ("mass", LBF / IN),
    "lbm": ("mass", LBM),
    "kg*m^2": ("mass_length2", 1.0), "lbf*s^2*in": ("mass_length2", LBF * IN), "slug*ft^2": ("mass_length2", SLUG * FT**2),
    "N": ("force", 1.0), "kN": ("force", 1e3), "lbf": ("force", LBF),
    "s": ("time", 1.0),
    "Hz": ("frequency", 1.0), "rad/s": ("frequency", 1.0 / (2.0 * math.pi)),
    "m/s": ("velocity", 1.0), "ft/s": ("velocity", FT), "in/s": ("velocity", IN), "km/h": ("velocity", 1000.0 / 3600.0),
    "kn": ("velocity", 1852.0 / 3600.0),
    "kg/m^3": ("density", 1.0), "slug/ft^3": ("density", SLUG / FT**3), "lbf*s^2/in^4": ("density", LBF / IN / IN**3),
    "K": ("temperature", 1.0), "degR": ("temperature", 5.0 / 9.0),
    "Pa": ("pressure", 1.0), "psi": ("pressure", LBF / IN**2), "lbf/ft^2": ("pressure", LBF / FT**2),
    "rad": ("angle", 1.0), "deg": ("angle", math.pi / 180.0),
    "J/(kg*K)": ("gas_constant", 1.0), "ft*lbf/(slug*degR)": ("gas_constant", FT * LBF / SLUG / (5.0 / 9.0)),
    "1": ("dimensionless", 1.0),
}

#: unit systems accepted for modal datasets (length, mass, rotation)
MODAL_SYSTEMS = {"SI": {"length": "m", "mass": "kg"}, "IPS": {"length": "in", "mass": "lbf*s^2/in"},
                 "FSS": {"length": "ft", "mass": "slug"}}


class UnitError(ValueError):
    pass


def units_of(kind: str) -> list[str]:
    return sorted(u for u, (k, _f) in UNITS.items() if k == kind)


def factor(unit: str, kind: str | None = None) -> float:
    """Multiplicative factor from ``unit`` to the canonical SI unit of its kind."""
    if unit not in UNITS:
        if unit in CONFUSED_AS_MASS:
            raise UnitError(f"unit {unit!r} is not accepted: {CONFUSED_AS_MASS[unit]}")
        raise UnitError(f"unknown unit {unit!r}")
    k, f = UNITS[unit]
    if kind is not None and k != kind:
        if kind == "mass" and unit in CONFUSED_AS_MASS:
            raise UnitError(f"unit {unit!r} is not a mass unit: {CONFUSED_AS_MASS[unit]}")
        raise UnitError(f"unit {unit!r} is a {k} unit, expected {kind} (allowed: {', '.join(units_of(kind))})")
    return f


def to_si(q: dict, kind: str):
    """Quantity object -> value(s) in the canonical SI unit of ``kind`` (float or list of floats)."""
    if not isinstance(q, dict) or set(q) != {"value", "unit"}:
        raise UnitError(f"expected a quantity object {{'value', 'unit'}}, got {q!r}")
    f = factor(q["unit"], kind)
    v = q["value"]
    if isinstance(v, list):
        return [_scal(x) * f for x in v]
    return _scal(v) * f


def from_si(value, unit: str, kind: str) -> dict:
    f = factor(unit, kind)
    if isinstance(value, (list, tuple)):
        return {"value": [x / f for x in value], "unit": unit}
    return {"value": value / f, "unit": unit}


def _scal(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise UnitError(f"quantity value must be a number, got {x!r}")
    if not math.isfinite(x):
        raise UnitError(f"quantity value must be finite, got {x!r}")
    return float(x)


def modal_scale_to_si(length_unit: str, mass_unit: str, modal_mass_native: float = 1.0) -> dict:
    """Factors that convert a modal dataset normalised to ``modal_mass_native`` [mass_unit] (Phi^T M Phi = m_native I) to
    the project convention: unit modal mass in SI (Phi^T M Phi = I kg), translations DIMENSIONLESS (length of displacement
    per length of modal coordinate), rotations per metre of modal coordinate (formulation §1.2, eq. for TM-100492):

    phi_SI   = phi_native / sqrt(m_native * M)              (translations, dimensionless; M = mass factor)
    theta_SI = theta_native / (L * sqrt(m_native * M))      (rotations [rad per m]; theta_native in rad per length unit;
                                                              slopes dw/dx [1/length] convert identically)
    The modal coordinate carries the length unit (TM-100492: deflections in inches per inch of xi, 1 lbf s^2/in)."""
    L = factor(length_unit, "length")
    M = factor(mass_unit, "mass")
    if not modal_mass_native > 0:
        raise UnitError("modal mass must be positive")
    s = 1.0 / math.sqrt(modal_mass_native * M)
    return {"translation": s, "rotation": s / L, "length_factor": L, "mass_factor": M}
