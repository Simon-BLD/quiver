"""Flight states and sweeps of a case for execution (M9.5 Task 3; docs/m9_5_preregistration.md §3.2, G2).

The relations used by the solver (formulation §4.3; ``AeroelasticSystem``):

    q_inf = rho V^2 / 2   [Pa]        k = omega b_ref / V   [-]        V = M a,  a = sqrt(gamma R T)   [m/s]

Conventions (case schema 1.x, ``flight_conditions.sweeps[*].convention``):

* ``fixed_mach_density_velocity_sweep`` (SUPPORTED): the GAF is that of the state's Mach number M, the density rho is
  the state's, V is swept. The implied speed of sound a = V / M therefore changes along the sweep: this is a V-g diagram
  at fixed aerodynamics, NOT a physically consistent atmospheric trajectory. Only V = M a is a matched point, and only
  if the state defines a (speed of sound, temperature with a gas model, or a velocity). It is reported, never used to
  change the solution. This is the M6 primary convention (historical AGARD calculation).
* ``matched_velocity_density_sweep`` (REJECTED in M9.5, ``UNSUPPORTED_SOLVER_OPTION``): V = M a fixed, rho swept. A
  density-tracking p-k path is not part of the verified chain.

No atmosphere model is ever inferred: a, T and V come only from the case. Contradictory states are rejected
(``FLIGHT_STATE_INCONSISTENT``) through the M9.1 relations (``validate.resolve_state``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import units
from .validate import TRANSONIC_LIMITATION, resolve_state

FIXED = "fixed_mach_density_velocity_sweep"
MATCHED = "matched_velocity_density_sweep"


class FlightStateError(ValueError):
    def __init__(self, problems: list[dict]):
        self.problems = problems
        super().__init__("; ".join(f"{p['code']}: {p['message']}" for p in problems))


def _p(code, where, msg):
    return {"code": code, "where": where, "message": msg}


@dataclass
class Sweep:
    id: str
    state_id: str
    convention: str
    mach: float
    rho: float                          # kg/m^3
    V_start: float | None               # m/s; None = 'auto' (margin * omega_max * b_ref / k_max)
    V_end: float                        # m/s
    dV: float                           # m/s
    speed_of_sound: float | None        # m/s, only if defined by the state
    matched_V: float | None             # V = M a, only if a is defined
    scope: str | None
    evidence_class: str
    source: str | None
    record: dict = field(default_factory=dict)


def resolve_sweeps(case: dict, sweep_ids: list[str]) -> list[Sweep]:
    """SI sweeps for the requested ids (raises FlightStateError with every problem found)."""
    fc = case["flight_conditions"]
    machs = case["aerodynamics"]["mach_numbers"]
    states = {s["id"]: s for s in fc["states"]}
    sweeps = {s["id"]: s for s in fc["sweeps"]}
    gas = fc.get("gas")
    out, P = [], []
    if not sweep_ids:
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/sweeps", "no sweep selected"))
    for sid in sweep_ids:
        where = f"/flight_conditions/sweeps[{sid}]"
        sw = sweeps.get(sid)
        if sw is None:
            P.append(_p("FLIGHT_STATE_INCONSISTENT", where, f"sweep {sid!r} is not defined in the case"))
            continue
        st = states.get(sw["state"])
        if st is None:
            P.append(_p("FLIGHT_STATE_INCONSISTENT", where, f"state {sw['state']!r} is not defined"))
            continue
        if sw["convention"] != FIXED:
            P.append(_p("UNSUPPORTED_SOLVER_OPTION", where, f"convention {sw['convention']!r}: only {FIXED!r} is executable "
                        "in M9.5 (a density-tracking matched-velocity path is not part of the verified chain)"))
            continue
        r = resolve_state(st, gas)
        for code, sub, msg, _hint in r["problems"]:
            P.append(_p("FLIGHT_STATE_INCONSISTENT", f"/flight_conditions/states[{st['id']}]{sub}", msg))
        M, rho = r["mach"], r["rho"]
        if not rho > 0:
            P.append(_p("FLIGHT_STATE_INCONSISTENT", where, f"density {rho} kg/m^3 is not positive"))
        if not M > 0:
            P.append(_p("FLIGHT_STATE_INCONSISTENT", where, f"Mach number {M} is not positive"))
        if M not in machs:
            P.append(_p("FLIGHT_STATE_INCONSISTENT", where, f"M = {M} is not in /aerodynamics/mach_numbers {machs}"))
        if M >= TRANSONIC_LIMITATION:
            P.append(_p("MACH_LIMITATION", where, f"M = {M} >= {TRANSONIC_LIMITATION}: linear subsonic DLM is limitation-only "
                        "(no transonic dip); not executed"))
        if sw.get("acknowledge_mach_velocity_decoupling") is not True:
            P.append(_p("FLIGHT_STATE_INCONSISTENT", where, "a fixed-Mach velocity sweep must acknowledge the Mach-velocity "
                        "decoupling explicitly (acknowledge_mach_velocity_decoupling: true)"))
        v = sw.get("velocity")
        if v is None:
            P.append(_p("FLIGHT_STATE_INCONSISTENT", where, "velocity sweep without /velocity"))
            continue
        end, step = units.to_si(v["end"], "velocity"), units.to_si(v["step"], "velocity")
        start = None if v["start"] == "auto" else units.to_si(v["start"], "velocity")
        if not (step > 0 and end > 0 and (start is None or 0 < start < end)):
            P.append(_p("FLIGHT_STATE_INCONSISTENT", where, "need 0 < start < end and step > 0"))
        a = r["a"]
        rec = {"convention": FIXED,
               "label": "fixed-Mach, fixed-density velocity sweep: V-g diagram at the aerodynamics of M (GAF of M) and the "
                        "density rho; NOT an atmospheric trajectory (the implied speed of sound V / M varies along the sweep)",
               "mach": M, "rho_kg_m3": rho, "V_start_m_s": "auto" if start is None else start, "V_end_m_s": end, "dV_m_s": step,
               "speed_of_sound_m_s": a, "speed_of_sound_from": r["a_from"],
               "matched_point_V_m_s": None if a is None else M * a,
               "matched_point_note": ("V = M a of the state; reported only, the solution is not changed" if a is not None else
                                      "the state defines no speed of sound, temperature or velocity: no matched point (no "
                                      "atmosphere model is inferred)"),
               "relations": {"q_inf": "rho V^2 / 2 [Pa]", "k": "omega b_ref / V [-]", "mach": "fixed (GAF of M)"},
               "state_class": st["class"], "state_source": st.get("source"), "scope": st.get("scope")}
        out.append(Sweep(id=sid, state_id=st["id"], convention=FIXED, mach=M, rho=rho, V_start=start, V_end=end, dV=step,
                         speed_of_sound=a, matched_V=None if a is None else M * a, scope=st.get("scope"),
                         evidence_class=st["class"], source=st.get("source"), record=rec))
    if P:
        raise FlightStateError(P)
    return out
