"""M9.2: synthetic NON-AGARD modal dataset in CalculiX 2.22 file layout, imported through the generic path.

Purpose: acceptance criterion 2 ("a distinct non-AGARD modal dataset can be imported and structurally validated").
Architecture test data (class ASM), NOT a structural solution and never validation evidence: no solver is run.

Deliberate differences from AGARD 445.6 (nothing of the AGARD chain is reused):
  * swept tapered plate, root chord 400 mm, tip chord 250 mm, span 900 mm, LE sweep offset 200 mm, t = 3 mm,
    aluminium-like density 2.7e-9 t/mm^3; S8 shells, 6 x 10 elements (deck order)
  * consistent unit system mm - t - s (CalculiX mass unit tonne), deck coordinates in a ROTATED and TRANSLATED CAD frame
    (rotation 37 deg about the axis (1, 2, 3), origin offset (1200, -350, 80) mm); the import specification maps it back
  * mode shapes: analytic assumed shapes (bending eta^2, torsion eta^2 xi c, 2nd bending, bending-torsion, in-plane
    fore-aft), M-orthonormalised with the consistent shell mass (translational) of the deck, then scaled to max |phi| = 1
    as many FE codes print them, so the generalised masses PGM differ from 1 and the import must normalise explicitly
  * frequencies ASSIGNED (ASM); PGK = omega^2 PGM; .dat participation factors / effective masses consistent with them
  * root clamp NSET ROOT (*BOUNDARY 1-6); interface = element corner nodes (NSET AERO_POINTS), not a joint grid
The PGM values are computed here with the same consistent-mass routine the importer uses for its check
(tools/aerocase/femesh.py): for this synthetic set the deck-mass check is therefore NOT independent (stated in the
report); the AGARD A/B datasets carry the independent evidence (solver PGM vs deck mass).

    python tools/m9_2/build_synthetic_plate.py [--check]
Writes cases/synthetic_plate/{plate.inp, plate.frd, plate.dat, plate.calculix.json, plate_interface.npz,
synthetic_plate.case.json}.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from aerocase import canonical, ccx_fixtures as F, femesh, importers, interface, modal  # noqa: E402
from aerocase.frames import rotation_from_axes  # noqa: E402

OUT = ROOT / "cases" / "synthetic_plate"
C0, C1, SPAN, SWEEP, T, RHO = 400.0, 250.0, 900.0, 200.0, 3.0, 2.7e-9    # mm, t/mm^3 (ASM)
NX, NY = 6, 10
FREQ_HZ = [11.0, 38.5, 61.0, 120.0, 175.0]                                # assigned (ASM)
AXIS, ANGLE_DEG, ORIGIN_MM = np.array([1.0, 2.0, 3.0]), 37.0, np.array([1200.0, -350.0, 80.0])


def rot(axis, deg):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(deg)
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def shapes(X):
    """(n, 3, 5) assumed shapes in the local plate frame (x chordwise aft, y spanwise, z normal); dimensionless."""
    eta = X[:, 1] / SPAN
    c = C0 + eta * (C1 - C0)
    xi = (X[:, 0] - eta * SWEEP) / c - 0.4
    U = np.zeros((len(X), 3, 5))
    U[:, 2, 0] = eta**2
    U[:, 2, 1] = eta**2 * xi * c / C0
    U[:, 2, 2] = eta**2 * (eta - 0.75)
    U[:, 2, 3] = eta**3 * xi * c / C0
    U[:, 0, 4] = eta**2                                    # in-plane fore-aft
    return U


def model():
    ids, X, eids, conn = F.quad8_grid(0.0, C0, C1, SPAN, SWEEP, NX, NY)
    M = femesh.mass_matrix(ids, X, "quad8", conn, RHO, thickness_e=np.full(len(eids), T))          # [t]
    U = shapes(X)
    G = femesh.modal_mass_matrix(M, U)
    Lc = np.linalg.cholesky(G)
    U = np.einsum("ncm,mk->nck", U, np.linalg.inv(Lc).T)  # M-orthonormal (1 t)
    U = U / np.abs(U).max(axis=(0, 1))                    # max |phi| = 1 per mode (printed normalisation)
    pgm = np.diag(femesh.modal_mass_matrix(M, U))         # [t]
    R0 = rot(AXIS, ANGLE_DEG)
    Xn = X @ R0.T + ORIGIN_MM
    Un = np.einsum("ij,njm->nim", R0, U)
    root = ids[X[:, 1] == 0.0]
    aero_pts = np.unique(conn[:, :4])
    om2 = (2 * np.pi * np.array(FREQ_HZ)) ** 2
    gam = np.zeros((5, 6))
    for d in range(3):                                    # participation in the NATIVE translational directions
        r = np.zeros((len(ids), 3))
        r[:, d] = 1.0
        gam[:, d] = [np.sum(Un[:, :, j] * (M @ r)) for j in range(5)]
    meff = np.zeros((5, 6))
    meff[:, :3] = gam[:, :3] ** 2 / pgm[:, None]
    return dict(ids=ids, X=X, Xn=Xn, eids=eids, conn=conn, Un=Un, pgm=pgm, om2=om2, R0=R0, root=root, aero=aero_pts,
                gam=gam, meff=meff)


def write_sources(d: Path, mdl) -> None:
    F.write_inp(d / "plate.inp", mdl["ids"], mdl["Xn"], "quad8", mdl["eids"], mdl["conn"], RHO, T,
                {"ROOT": mdl["root"], "AERO_POINTS": mdl["aero"]}, [("ROOT", 1, 6)],
                heading="M9.2 synthetic swept plate (ASM): mm-t-s, rotated CAD frame; NOT a solver deck")
    F.write_frd(d / "plate.frd", mdl["ids"], mdl["Xn"], "quad8", mdl["eids"], mdl["conn"],
                [{"mode": j + 1, "freq_hz": FREQ_HZ[j], "pgm": mdl["pgm"][j], "pgk": mdl["om2"][j] * mdl["pgm"][j],
                  "disp": mdl["Un"][:, :, j]} for j in range(5)], version="synthetic fixture (tools/m9_2/build_synthetic_plate.py)")
    F.write_dat(d / "plate.dat", range(1, 6), mdl["om2"], mdl["gam"], mdl["meff"])


def spec(d: Path, mdl) -> dict:
    sha = lambda n: hashlib.sha256((d / n).read_bytes()).hexdigest()  # noqa: E731
    R0 = mdl["R0"]
    return {"schema": "aerocase-calculix-import/1",
            "dataset": {"id": "synthetic_swept_plate_m9_2", "structural_model_id": "synthetic swept S8 plate (ASM, M9.2)",
                        "description": "Assumed modes in CalculiX layout; mm-t-s; rotated CAD frame; PGM != 1."},
            "files": {k: {"path": f"plate.{k}", "sha256": sha(f"plate.{k}")} for k in ("frd", "inp", "dat")},
            "units": {"length": "mm", "mass": "t"},
            "frame": {"rotation": R0.T.tolist(), "origin": {"value": (-R0.T @ ORIGIN_MM).tolist(), "unit": "mm"}},
            "normalization": {"evidence": ["frd_generalized_mass", "dat_participation", "deck_mass"]},
            "sign_convention": "largest_component_positive"}


def case_json(field_name, field_b, f) -> dict:
    """Schema 1.1 case: the synthetic cantilever case of M9.1 as a template; every structural / geometric entry replaced."""
    c = canonical.load_strict((ROOT / "cases/synthetic_cantilever/synthetic_cantilever.case.json").read_text(encoding="utf-8"))
    c.pop("integrity")
    q = lambda v, u: {"value": v, "unit": u}  # noqa: E731
    c["schema_version"] = "aeroelastic-case/1.1"
    c["case"].update({"id": "synthetic_swept_plate_m9_2", "title": "Synthetic swept plate imported from CalculiX-layout files (architecture test)",
                      "description": "Non-AGARD modal dataset through the M9.2 generic import (assumed modes, assigned frequencies, ASM). "
                                     "Never validation evidence.",
                      "scope_notes": ["synthetic test data only", "assumed mode shapes; frequencies assigned, not computed"]})
    c["provenance"]["references"] = [{"id": "M9_2", "citation": "project milestone M9.2 synthetic import case", "locator": "tools/m9_2/build_synthetic_plate.py"}]
    c["provenance"]["inputs"] = [{"id": "modes", "path": field_name, "sha256": hashlib.sha256(field_b).hexdigest(),
                                  "role": f"interface field ({interface.SCHEMA}) of the imported synthetic plate", "class": "ASM", "reference": "M9_2"}]
    c["provenance"]["generated_by"] = {"tool": "tools/m9_2/build_synthetic_plate.py"}
    c["frames"] = [{"id": "aero", "origin": q([0.0, 0.0, 0.0], "m"), "x_axis": [1.0, 0.0, 0.0], "y_axis": [0.0, 1.0, 0.0],
                    "description": "aerodynamic frame = canonical structural frame of the import (plate in z = 0, root LE at the origin)"},
                   {"id": "struct", "parent": "aero", "origin": q([0.0, 0.0, 0.0], "m"), "x_axis": [1.0, 0.0, 0.0], "y_axis": [0.0, 1.0, 0.0],
                    "description": "interface-field frame (the CAD frame of the deck is mapped by the import specification)"}]
    st = c["structure"]
    con = [int(i) for i in f.point_id[f.constrained]]
    st["modal_dataset"] = {"input": "modes", "format": modal.INTERFACE, "units": {"length": "m", "mass": "kg", "rotation": "rad"},
                           "rotation_representation": "surface_slopes", "point_count": int(len(f.point_id)), "point_id_name": "deck node id"}
    st["modes"] = {"retained": [1, 2, 3, 4], "frequencies": q([float(v) for v in f.freq_hz[:4]], "Hz"), "frequency_class": "ASM",
                   "normalization": {"convention": "unit_modal_mass", "modal_mass": q(1.0, "kg"), "check": "dataset_metadata"},
                   "sign_convention": {"rule": "as_provided", "note": "display rule largest_component_positive applied at import"}}
    st["boundary_conditions"] = {"description": "clamped root (NSET ROOT, *BOUNDARY 1-6)", "constrained_point_ids": con}
    a = c["aerodynamics"]
    a["reference"] = {"semichord_b_ref": q(0.1625, "m"), "chord_ref": q(0.325, "m"), "semispan_ref": q(0.9, "m"), "area_ref": q(0.2925, "m^2"),
                      "note": "b_ref = half the mean geometric chord (a choice for this plate)"}
    a["surfaces"] = [{"id": "plate", "kind": "planar_trapezoid", "frame": "aero", "root_le": q([0.0, 0.0, 0.0], "mm"), "root_chord": q(C0, "mm"),
                      "tip_le": q([SWEEP, SPAN, 0.0], "mm"), "tip_chord": q(C1, "mm"),
                      "discretization": {"n_chord": 8, "n_span": 16, "chord_spacing": "uniform", "span_spacing": "uniform"}}]
    c["coupling"] = {"method": "ips", "load_transfer": "transpose_of_displacement_spline", "excluded_points": "constrained",
                     "edge_augmentation": {"enabled": False},
                     "quality_control": {"max_interface_to_surface_distance": q(1e-6, "m"), "rigid_body_reproduction_tolerance": 1e-8}}
    c["annotations"] = {"/structure": {"status": "synthetic", "source": "tools/m9_2/build_synthetic_plate.py (ASM)"},
                        "/aerodynamics": {"status": "synthetic", "source": "tools/m9_2/build_synthetic_plate.py (ASM)"},
                        "/flight_conditions": {"status": "synthetic", "source": "assumed atmosphere (M9.1 synthetic case)"}}
    return canonical.with_checksum(c)


def outputs() -> dict:
    mdl = model()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        write_sources(d, mdl)
        sp = spec(d, mdl)
        out = {n: (d / n).read_bytes() for n in ("plate.inp", "plate.frd", "plate.dat")}
        ds = importers.import_calculix(sp, d)
    f = interface.extract(ds, {"node_set": "AERO_POINTS"}, None, {"method": "mesh_surface_gradient"})
    out["plate.calculix.json"] = (json.dumps(sp, indent=1) + "\n").encode("utf-8")
    out["plate_interface.npz"] = interface.field_bytes(f)
    out["synthetic_plate.case.json"] = canonical.file_text(case_json("plate_interface.npz", out["plate_interface.npz"], f)).encode("utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    bad = 0
    for name, b in outputs().items():
        p = OUT / name
        if a.check:
            ok = p.is_file() and p.read_bytes() == b
            print(f"{'OK      ' if ok else 'MISMATCH'} {p.relative_to(ROOT).as_posix()}")
            bad += not ok
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            print(f"wrote {p.relative_to(ROOT).as_posix()}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
