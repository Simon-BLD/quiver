"""Unit conversion constants: the single source for the whole project.

All values are exact by definition (international foot/inch, standard gravity) or are
NIST-derived. Imperial values are converted to SI exactly once, on input, with these
factors. Original-unit values in ``data/raw`` are never edited.

Used by ``tools/build_benchmark_register.py``, ``tools/m2/build_typical_section_case.py``
and the package itself.
"""
from __future__ import annotations

IN: float = 0.0254                 # m per inch (exact)
FT: float = 0.3048                 # m per foot (exact)
SLUG: float = 14.5939029372        # kg per slug (= lbf s^2/ft)
LBF: float = 4.4482216152605       # N per pound-force (exact)
PSI: float = LBF / IN**2           # Pa per psi
PSF: float = LBF / FT**2           # Pa per lb/ft^2
SLUG_FT3: float = SLUG / FT**3     # kg/m^3 per slug/ft^3

#: unit string -> (factor to SI, SI unit string)
CONV: dict[str, tuple[float, str]] = {
    "in": (IN, "m"), "ft": (FT, "m"), "in^2": (IN**2, "m^2"), "in^3": (IN**3, "m^3"),
    "ft^3": (FT**3, "m^3"), "slug": (SLUG, "kg"), "slug/ft^3": (SLUG_FT3, "kg/m^3"),
    "psi": (PSI, "Pa"), "lb/ft^2": (PSF, "Pa"), "ft/s": (FT, "m/s"),
    "Hz": (1.0, "Hz"), "cps": (1.0, "Hz"), "rad/s": (1.0, "rad/s"), "deg": (1.0, "deg"),
    "-": (1.0, "-"), "lb*in^2": (LBF * IN**2, "N*m^2"), "lb*s^2/in": (LBF / IN, "kg"),
    "kg/m^3": (1.0, "kg/m^3"), "kg/m^2": (1.0, "kg/m^2"), "1/ft": (1 / FT, "1/m"),
}


def to_si(value: float, unit: str) -> tuple[float, str]:
    """Convert ``value`` given in ``unit`` to SI. Returns (value_SI, SI unit)."""
    factor, unit_si = CONV[unit]
    return value * factor, unit_si
