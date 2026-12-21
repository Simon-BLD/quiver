"""M10.1: write the two example GUI projects (AGARD 445.6 CalculiX models A0 and B0) to cases/gui_projects/.

The recipes are what a user enters in the FEM & Preprocessor workspace (docs/gui/user_guide.md, section "Example
workflow"); every number is READ from the repository, none is typed here:
  stations, segments, chordwise band, b_ref, reference surface   cases/aero_geometry/agard445_6_<M>_fem_guided.geometry.json (M9.3)
  interface nodes                                                  source_point_id of the M9.2 interface field (121 TM joints)
  flight state (M = 0.499, rho)                                    data/benchmark_register.csv X03a / X03b (TN D-1616 Table II)
  k grid, kernel, sweep (V end, step)                              cases/agard445_6/agard445_6_<A|B>.case.json
The projects are saved through tools/gui/prep.save (documents regenerated and checked by M9.2-M9.5). An existing
project folder is never replaced without --replace. No DLM / FE / flutter computation is run.

Run: .venv\\Scripts\\python tools\\gui\\make_examples.py [--replace]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

MODELS = {   # model -> (import spec, M9.3 geometry, M9.2 interface field, AGARD case, slope surface for solids)
    "A0": ("cases/agard445_6/modal_import/A0.calculix.json", "cases/aero_geometry/agard445_6_A0_fem_guided.geometry.json",
           "data/processed/modal_generic/agard445_6_A0_S8R_r8.interface.npz", "cases/agard445_6/agard445_6_A.case.json"),
    "B0": ("cases/agard445_6/modal_import/B0.calculix.json", "cases/aero_geometry/agard445_6_B0_fem_guided.geometry.json",
           "data/processed/modal_generic/agard445_6_B0_C3D20R_r4nz2.interface.npz", "cases/agard445_6/agard445_6_B.case.json"),
}
STATE_IDS = ("X03a", "X03b")      # TN D-1616 Table II point 3: Mach number, test-medium density


def _register(ids) -> dict:
    with open(ROOT / "data" / "benchmark_register.csv", encoding="utf-8", newline="") as fh:
        rows = {r["id"]: r for r in csv.DictReader(fh)}
    return {i: rows[i] for i in ids}


def _m92_plane() -> dict:
    """The mid-plane surface rule of tools/m9_2/build_modal_generic.py (PLANE_Z0), imported, not retyped."""
    import copy
    import importlib.util
    sp = importlib.util.spec_from_file_location("_m92_build", ROOT / "tools" / "m9_2" / "build_modal_generic.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return copy.deepcopy(mod.PLANE_Z0)


def _ref(r: dict) -> dict:
    if "node" in r:
        return {"node": int(r["node"])}
    if "node_group" in r:
        return {"node_group": [int(n) for n in r["node_group"]]}
    return {"coordinates": {"value": [float(v) for v in r["coordinates"]["value"]], "unit": r["coordinates"].get("unit", "m")},
            "frame": r.get("frame", "aero")}


def recipe(model: str) -> dict:
    from aerocase import interface
    from gui import prep
    spec, geo, field, case = MODELS[model]
    g = json.loads((ROOT / geo).read_text(encoding="utf-8"))
    a = g["aerodynamics"]
    srf = a["surfaces"][0]
    F = interface.load_field(ROOT / field)
    c = json.loads((ROOT / case).read_text(encoding="utf-8"))
    sw = c["flight_conditions"]["sweeps"][0]["velocity"]
    reg = _register(STATE_IDS)
    p = prep.new_project({"spec": spec}, f"agard445_6_{model.lower()}_gui_example",
                         f"AGARD 445.6 CalculiX model {model} - GUI preprocessor example (M10.1)")
    p["description"] = (f"Example of the M10.1 workflow on the full {model} FE mesh: LE/TE stations picked on deck nodes"
                        f"{' (through-thickness columns)' if model == 'B0' else ''}, the 121 TM-joint deck nodes as interface "
                        "points, M9.3 mesh, M9.4 IPS-R coupling, case and plan. NOT validated.")
    p["aerodynamics"].update({
        "surface_id": srf["id"], "reference_surface": {"definition": srf["reference_surface"]["definition"],
                                                       "note": srf["reference_surface"].get("note", "")},
        "stations": [{"id": s["id"], "le": _ref(s["le"]), "te": _ref(s["te"])} for s in srf["stations"]],
        "segments": [{"id": s["id"], "n_span": s["n_span"], "span_spacing": s["span_spacing"]} for s in srf["segments"]],
        "chordwise": dict(srf["chordwise"]["bands"][0]),
        "b_ref_m": float(a["reference"]["semichord_b_ref"]["value"]), "symmetry": a["formulation"]["symmetry"],
        "kernel": c["aerodynamics"]["formulation"]["kernel"], "k_values": c["aerodynamics"]["reduced_frequencies"]["values"]})
    p["interface"]["selection"] = {"point_ids": [int(v) for v in F.source_point_id]}
    if model == "B0":   # solid: slopes on the hex20 faces of the mid-plane, the same surface rule as the M9.2 B0 field
        p["interface"]["slope_surface"] = _m92_plane()
    p["analysis"] = {
        "states": [{"id": "tp3_M0p499", "mach": float(reg["X03a"]["value_SI"]), "density_kg_m3": float(reg["X03b"]["value_SI"]),
                    "class": "EXP", "source": "NASA TN D-1616 Table II point 3 (benchmark register X03a, X03b)"}],
        "sweeps": [{"id": "sweep_tp3_M0p499", "state": "tp3_M0p499", "v_start": "auto", "v_end": sw["end"]["value"],
                    "v_step": sw["step"]["value"]}],
        "damping_g": 0.0, "modes_retained": None, "acknowledge": {"unverified_dlm_geometry": True},
        "reuse_legacy_agard_cache": False}
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replace", action="store_true", help="replace existing example projects (GUI projects only)")
    a = ap.parse_args(argv)
    from gui import prep
    rc = 0
    for m in MODELS:
        p = recipe(m)
        try:
            r = prep.save(p, confirm_overwrite=a.replace)
        except prep.PrepError as e:
            print(f"{m}: NOT saved - {e}")
            rc = 2
            continue
        st = r["status"]
        print(f"{m}: {r['path']}  errors={len(st['errors'])} mesh={st['mesh_built']} coupling_ready={st['coupling_ready_for_gaf']} "
              f"case={st['case_status']} plan_accepted={st['plan_accepted']} executable={st['plan_executable']} validated=False")
        if st["errors"]:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
