"""Aerodynamic preprocessor pipeline and capability ladder (M9.3; docs/aero_geometry.md).

    python tools/aerocase/aeroprep.py build <case.json | geometry.json> [--out DIR] [--stem NAME] [--json]

case (aeroelastic-case/1.x) or geometry specification (aerocase-aero-geometry/1.0)
  -> resolve stations (aerogeom)  -> conforming panel mesh (aeromesh)  -> quality report (meshquality)
  -> planar-DLM suitability       -> structural-aerodynamic geometric diagnostics (coverage; read-only)
  -> capability ladder (levels 1-7) -> optional export: <stem>.aeromesh.npz, <stem>.summary.md, <stem>.preview.html

Read-only for every input. No aerodynamic (VLM/DLM) computation, no coupling, no flutter. Level 7 (flutter executable)
is unavailable for every generic case (OI-52).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerocase import aerogeom, aeromesh, canonical, coverage, meshio, meshquality, preview  # noqa: E402
from aerocase.schema import Validator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY_SCHEMA = "aerocase-aero-geometry/1.0"
LEVELS = ["case_valid", "structural_dataset_valid", "aero_geometry_valid", "mesh_generated_quality_checked",
          "suitable_for_current_planar_dlm", "structurally_aerodynamically_compatible", "flutter_executable"]
CONVENTIONS = {
    "axes": "x aft (free stream), y outboard, z up; aerodynamic frame of the source case",
    "corner_order": "1 inner LE, 2 inner TE, 3 outer TE, 4 outer LE (left to right, upward normal)",
    "panel_order": "surfaces in declaration order; per surface span (root -> tip) outer, chord (LE -> TE) inner",
    "panel_key": "<surface>/<segment>/j<strip in segment>/i<row>",
    "doublet_line": "P1 -> P3 on the 1/4-chord line (P1 = c1 + 0.25 (c2 - c1), P3 = c4 + 0.25 (c3 - c4))",
    "collocation_point": "3/4-chord mid-span point (aero3d.mesh.AeroMesh.point_j)",
    "doublet_point": "1/4-chord mid-span point (AeroMesh.point_l)",
    "normal": "(c3 - c1) x (c4 - c2), unit, upward",
    "chord": "x-component of the mean chord vector [m]",
    "span_width": "|P3 - P1| in the y-z plane [m]",
    "adjacency": "[upstream, downstream, inboard, outboard], -1 = boundary",
    "reduced_frequency": "k = omega b_ref / V with b_ref from the case (never derived from the mesh)",
    "control_surface_rotation": "positive = right-hand rule about the hinge axis directed inboard -> outboard (TE down)",
}
_SCHEMA_CACHE: dict = {}


def _schema(name: str) -> Validator:
    if name not in _SCHEMA_CACHE:
        _SCHEMA_CACHE[name] = Validator(json.loads((ROOT / "schemas" / name).read_text(encoding="utf-8")))
    return _SCHEMA_CACHE[name]


@dataclass
class Result:
    path: Path
    doc: dict
    kind: str                                   # case | geometry
    schema_errors: list = field(default_factory=list)
    validation: object = None
    geo: object = None
    mesh: object = None
    quality: dict | None = None
    dlm: dict | None = None
    coverage: dict | None = None
    points: np.ndarray | None = None
    point_ids: np.ndarray | None = None
    ladder: list = field(default_factory=list)
    control_capability: dict | None = None
    agard_equivalent: bool = False

    @property
    def id(self) -> str:
        return self.doc["case"]["id"] if self.kind == "case" else self.doc["id"]


def run(path, check_files: bool = True) -> Result:
    path = Path(path)
    doc = canonical.load_strict(path.read_text(encoding="utf-8"))
    ver = doc.get("schema_version", "")
    if ver == GEOMETRY_SCHEMA:
        res = Result(path, doc, "geometry")
        res.schema_errors = _schema("aerocase-aero-geometry-1.0.schema.json").errors(doc)
    else:
        from aerocase.validate import validate_file
        res = Result(path, doc, "case")
        res.validation = validate_file(path, check_files=check_files)
        res.schema_errors = [d for d in res.validation.diagnostics if d["code"].startswith("SCHEMA")]
    if res.schema_errors:
        _ladder(res)
        return res
    res.geo = aerogeom.resolve(doc["aerodynamics"], doc.get("frames"), path.parent)
    if not res.geo.fatal and res.geo.surfaces:
        res.mesh = aeromesh.build(res.geo)
        res.quality = meshquality.check(res.mesh, res.geo.b_ref_m, res.geo.k_max, res.geo.symmetry)
        res.dlm = meshquality.dlm_planar_suitability(res.mesh, res.geo.diagnostics, res.quality, res.geo.symmetry)
        res.agard_equivalent = _agard_equivalent(res)
        _points(res)
        if res.points is not None and res.quality["valid"]:
            res.coverage = coverage.diagnostics(res.mesh, res.points, res.point_ids)
    if any(s.control_surfaces for s in (res.geo.surfaces if res.geo else [])):
        res.control_capability = {
            "geometry_and_panel_topology": "implemented (M9.3; geometry tests H1-H7)",
            "unsteady_aerodynamics_of_assembled_surfaces": "unavailable: multi-surface DLM, flap gaps and deflected "
                                                           "control surfaces are not verified",
            "control_surface_dynamics_and_coupling": "unavailable: no hinge modes, actuator models or coupling"}
    _ladder(res)
    return res


def _agard_equivalent(res: Result) -> bool:
    m = res.mesh
    if len(m.surface_ids) != 1 or m.n != 2048 or not res.dlm["suitable"]:
        return False
    sys.path.insert(0, str(ROOT / "src"))
    from agard_flutter.aero3d.planforms import agard_mesh
    ref = agard_mesh(32, 64)
    am = m.to_aeromesh()
    return bool(np.array_equal(am.corners, ref.corners) and np.array_equal(am.strip, ref.strip) and np.array_equal(am.row, ref.row))


def _points(res: Result) -> None:
    if res.kind == "case":
        v = res.validation
        if v is not None and "interface_points_aero_m" in v.si:
            res.points = np.asarray(v.si["interface_points_aero_m"])
            res.point_ids = np.asarray(v.si["modal_data"].point_id)
        elif v is not None and v.si.get("modal_data") is not None and v.si.get("frames") is not None:
            d = v.si["modal_data"]
            res.points = v.si["frames"].points(d.xyz_m, res.doc["structure"]["frame"], res.doc["aerodynamics"]["frame"])
            res.point_ids = np.asarray(d.point_id)
        return
    sp = res.doc.get("structure_points")
    if sp is None:
        return
    src = res.geo.sources.get(sp["source"])
    if src is None:
        return
    if "node_set" in sp:
        ids = src.nsets.get(sp["node_set"].upper())
        if ids is None:
            return
        res.points, res.point_ids = src.lookup(ids), ids
    else:
        res.points, res.point_ids = src.xyz_aero, src.node_ids


def _ladder(res: Result) -> None:
    L = []

    def add(name, status, reasons=()):
        L.append({"level": len(L) + 1, "name": name, "status": status, "reasons": list(reasons)})

    if res.kind == "case":
        v = res.validation
        add(LEVELS[0], "fail" if v.status == "invalid" else "pass", sorted(set(v.codes("error"))))
        rd = (v.readiness or {}).get("level", "not_evaluated")
        add(LEVELS[1], "pass" if rd in ("structurally_validated", "coupling_ready") else "fail", [f"M9.2 readiness: {rd}"])
    else:
        add(LEVELS[0], "fail" if res.schema_errors else "pass", [d["code"] + " " + d["path"] for d in res.schema_errors[:10]])
        add(LEVELS[1], "not_applicable", ["geometry specification: no structural modal dataset (structure points, if any, "
                                          "are used for geometric diagnostics only)"])
    geo = res.geo
    if geo is None:
        add(LEVELS[2], "fail", ["not resolved (schema errors)"])
    else:
        add(LEVELS[2], "fail" if geo.fatal else "pass", [d["code"] for d in geo.diagnostics if d["level"] == "fatal"])
    if res.quality is None:
        add(LEVELS[3], "fail", ["no mesh (fatal geometry diagnostics)"])
    else:
        add(LEVELS[3], "pass" if res.quality["valid"] else "fail",
            [f["code"] for f in res.quality["findings"] if f["level"] == "fatal"] +
            [f"warning {f['code']}" for f in res.quality["findings"] if f["level"] == "warning"] +
            [f"convergence: {res.quality['convergence']}"])
    if res.dlm is None:
        add(LEVELS[4], "unsupported", ["no valid mesh"])
    elif not res.dlm["suitable"]:
        add(LEVELS[4], "unsupported", res.dlm["reasons"])
    elif res.agard_equivalent:
        add(LEVELS[4], "verified", ["bitwise equal to agard_mesh(32, 64), the verified M4/M6 baseline mesh"])
    else:
        add(LEVELS[4], "available_unverified", ["single planar horizontal surface accepted by AeroMesh.check(); no DLM "
                                                "verification for this geometry"])
    if res.coverage is None:
        add(LEVELS[5], "not_applicable", ["no structural points"] if res.points is None else ["no valid mesh"])
    else:
        st = {"compatible": "pass", "compatible_with_warnings": "pass_with_warnings", "incompatible": "fail"}[res.coverage["verdict"]]
        add(LEVELS[5], st, res.coverage["reasons"] + res.coverage["warnings"])
    add(LEVELS[6], "unavailable", ["no case-driven GAF / flutter execution path for generic cases (OI-52; planned M9.4-M9.5)"])
    res.ladder = L


# ----------------------------------------------------------------------------------------------------------- export
def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def _station_meta(s) -> list:
    return [{"id": st.id, "le_m": st.le.tolist(), "chord_vector_m": st.chord_vec.tolist(), "chord_m": st.chord,
             "chord_breaks": st.breaks.tolist(), "provenance": st.provenance} for st in s.stations]


def meta_of(res: Result) -> dict:
    m, geo = res.mesh, res.geo
    fr = aerogeom.frames_from_list(res.doc.get("frames"))
    R, o = fr.to_global(geo.aero_frame) if fr is not None else (np.eye(3), np.zeros(3))
    surfs = []
    for s in geo.surfaces:
        surfs.append({"id": s.id, "role": s.role, "source_kind": s.source_kind, "reference_surface": s.reference_surface,
                      "freestream_direction": s.freestream.tolist(), "n_chord": s.n_chord, "n_span": s.n_span,
                      "bands": s.bands, "stations": _station_meta(s),
                      "segments": [{"id": g.id, "stations": [s.stations[g.i0].id, s.stations[g.i1].id], "n_span": g.n_span,
                                    "span_spacing": g.span_spacing, "declared_reversed": g.declared_reversed} for g in s.segments],
                      "control_surfaces": [{"id": c.id, "type": c.type, "stations": [s.stations[c.st0].id, s.stations[c.st1].id],
                                            "hinge_break": c.hinge_break, "description": c.description} for c in s.control_surfaces]})
    meta = {
        "schema": meshio.SCHEMA, "generator": meshio.GENERATOR,
        "source": {"id": res.id, "path": _rel(res.path), "sha256": hashlib.sha256(res.path.read_bytes()).hexdigest(),
                   "schema_version": res.doc["schema_version"], "kind": res.kind},
        "aero_frame": {"id": geo.aero_frame, "rotation_to_global": R.tolist(), "origin_global_m": o.tolist()},
        "units": {"length": "m", "area": "m^2"}, "conventions": CONVENTIONS,
        "reference": {"b_ref_m": geo.b_ref_m, "k_max": geo.k_max, "symmetry": geo.symmetry,
                      "note": "b_ref is the case input of k = omega b_ref / V; never derived from the mesh"},
        "surfaces": surfs, "segment_keys": m.segment_keys, "control_keys": m.control_keys,
        "counts": {"panels": int(m.n), "nodes": int(len(m.nodes)), "surfaces": len(m.surface_ids)},
        "geometry_diagnostics": geo.diagnostics, "quality": meshquality.public(res.quality),
        "dlm_planar": res.dlm, "capability": res.ladder, "agard_equivalent": res.agard_equivalent,
        "geometry_sources": {k: {"format": s.format, "path": s.path, "sha256": s.sha256, "solid": s.solid}
                             for k, s in sorted(geo.sources.items())},
    }
    if res.coverage is not None:
        meta["coverage"] = {k: v for k, v in res.coverage.items() if not k.startswith("_")}
    if res.control_capability is not None:
        meta["control_surface_capability"] = res.control_capability
    if "expected" in res.doc:
        meta["expected_codes"] = res.doc["expected"].get("codes", [])
    return meta


def _ref_points(res: Result) -> list:
    pts = []
    for s in res.geo.surfaces:
        for st in s.stations:
            pts.append({"xyz": st.le, "label": f"{s.id}/{st.id} LE ({st.provenance['le'].get('method')})"})
            pts.append({"xyz": st.le + st.chord_vec, "label": f"{s.id}/{st.id} TE"})
    return pts


def summary_rows(res: Result) -> list:
    rows = [("source", f"{_rel(res.path)} ({res.doc['schema_version']})")]
    if res.mesh is not None:
        rows.append(("mesh", f"{res.mesh.n} panels, {len(res.mesh.nodes)} nodes, surfaces {', '.join(res.mesh.surface_ids)}"))
    if res.geo is not None and res.geo.b_ref_m:
        rows.append(("b_ref (case input)", f"{res.geo.b_ref_m:.6g} m"))
    for c in res.ladder:
        rows.append((f"level {c['level']} {c['name']}", c["status"] + (f" — {'; '.join(c['reasons'][:3])}" if c["reasons"] else "")))
    return rows


def summary_md(res: Result, meta: dict) -> str:
    q = meta["quality"]
    out = [f"# Aerodynamic mesh summary: {res.id}", "",
           "Geometry and panel topology only (M9.3). No aerodynamic, control-surface or coupling result is implied.", "",
           f"* Source: `{meta['source']['path']}` ({meta['source']['schema_version']}), sha256 `{meta['source']['sha256'][:16]}…`",
           f"* Aerodynamic frame: `{meta['aero_frame']['id']}`; units m, m²",
           f"* Panels: {meta['counts']['panels']}; nodes: {meta['counts']['nodes']}; surfaces: {meta['counts']['surfaces']}",
           f"* b_ref (case input): {meta['reference']['b_ref_m']} m; k_max: {meta['reference']['k_max']}; symmetry: {meta['reference']['symmetry']}",
           f"* Bitwise equal to `agard_mesh(32, 64)`: {meta['agard_equivalent']}", "", "## Surfaces", ""]
    for s in meta["surfaces"]:
        out.append(f"### {s['id']} ({s['role']}, {s['source_kind']}; reference surface: {s['reference_surface']['definition']})")
        out.append("")
        out.append(f"n_chord = {s['n_chord']} in bands {[(b['n'], b['spacing']) for b in s['bands']]}; n_span = {s['n_span']}")
        out.append("")
        out.append("| station | LE x, y, z [m] | chord [m] | breaks | LE from |")
        out.append("|---|---|---|---|---|")
        for st in s["stations"]:
            le = ", ".join(f"{v:.7g}" for v in st["le_m"])
            out.append(f"| {st['id']} | {le} | {st['chord_m']:.7g} | {', '.join(f'{b:.6g}' for b in st['chord_breaks']) or '–'} "
                       f"| {st['provenance']['le'].get('method')} |")
        out.append("")
        out.append("| segment | stations | n_span | spacing |")
        out.append("|---|---|---|---|")
        for g in s["segments"]:
            out.append(f"| {g['id']} | {' → '.join(g['stations'])} | {g['n_span']} | {g['span_spacing']} |")
        out.append("")
        for c in s["control_surfaces"]:
            info = q["control_surfaces"].get(f"{s['id']}/{c['id']}", {})
            out.append(f"* Control surface **{c['id']}** ({c['type']}): stations {' → '.join(c['stations'])}, hinge break "
                       f"{c['hinge_break']}, {info.get('n_panels')} panels; hinge straightness {info.get('hinge_straightness_rel_L', float('nan')):.2e} L")
        out.append("")
    out += ["## Quality", "", f"* Valid: {q['valid']} ({q['n_fatal']} fatal, {q['n_warning']} warnings)",
            f"* Convergence: {q['convergence']}", f"* Max shared-edge gap: {q['max_shared_edge_gap_rel_L']:.2e} L", ""]
    for f in q["findings"]:
        out.append(f"* [{f['level']}] {f['code']}: {f['message']} ({f['count']})")
    for sid, mm in q["metrics"].items():
        out.append(f"* {sid}: area {mm['area_total_m2']:.10g} m², aspect max {mm['aspect_max']:.4g}, skew max "
                   f"{mm['skew_max_deg']:.4g} deg, warp max {mm['warp_max_rel']:.2e}, V−E+F = {mm['topology']['euler']}")
    out += ["", "## Geometry diagnostics", ""]
    out += [f"* [{d['level']}] {d['code']}: {d['message']}" for d in meta["geometry_diagnostics"]] or ["* none"]
    out += ["", "## Planar-DLM suitability", "", f"* Suitable: {meta['dlm_planar']['suitable']}"]
    out += [f"* {r}" for r in meta["dlm_planar"]["reasons"]]
    if "coverage" in meta:
        c = meta["coverage"]
        out += ["", "## Structural–aerodynamic geometric diagnostics", "", f"* Verdict: **{c['verdict']}** ({c['n_points']} points)"]
        for sid, s in c["surfaces"].items():
            if "max_normal_distance_m" in s:
                out.append(f"* {sid}: max normal distance {s['max_normal_distance_m']:.3g} m, max outside planform "
                           f"{s['max_inplane_outside_m']:.3g} m, collocation outside hull {s.get('collocation_outside_hull_fraction', float('nan')):.3g}, "
                           f"edge coverage {s['edge_coverage_rel_mean_chord']}")
        out += [f"* {w}" for w in c["reasons"] + c["warnings"]]
    if "control_surface_capability" in meta:
        out += ["", "## Control-surface capability (three separate levels)", ""]
        out += [f"* {k}: {v}" for k, v in meta["control_surface_capability"].items()]
    out += ["", "## Capability ladder", "", "| level | name | status | reasons |", "|---|---|---|---|"]
    for c in meta["capability"]:
        out.append(f"| {c['level']} | {c['name']} | {c['status']} | {'; '.join(c['reasons']).replace('|', '/')} |")
    return "\n".join(out) + "\n"


def export(res: Result, out_dir, stem: str | None = None) -> dict:
    """Write <stem>.aeromesh.npz, <stem>.summary.md, <stem>.preview.html. Returns {name: bytes}."""
    stem = stem or res.id
    out_dir = Path(out_dir)
    files = {}
    if res.mesh is not None:
        meta = meta_of(res)
        files[f"{stem}.aeromesh.npz"] = meshio.to_bytes(meshio.arrays_of(res.mesh), meta)
        files[f"{stem}.summary.md"] = summary_md(res, meta).encode("utf-8")
        files[f"{stem}.preview.html"] = render_preview(res).encode("utf-8")
    for name, b in files.items():
        (out_dir / name).write_bytes(b)
    return files


def render_preview(res: Result) -> str:
    cov = res.coverage
    return preview.render(res.mesh, f"{res.id}: aerodynamic panel mesh", summary_rows(res), points=res.points,
                          point_ok=None if cov is None else cov["_point_ok"],
                          fatal_mask=res.quality.get("_fatal_mask"), reference_points=_ref_points(res))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("spec")
    b.add_argument("--out")
    b.add_argument("--stem")
    b.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.spec)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for n in export(res, a.out, a.stem):
            print(f"wrote {Path(a.out) / n}")
    if a.json:
        print(json.dumps({"ladder": res.ladder, "geometry_diagnostics": res.geo.diagnostics if res.geo else None}, indent=1))
    else:
        for c in res.ladder:
            print(f"level {c['level']} {c['name']:42s} {c['status']}")
            for r in c["reasons"][:6]:
                print(f"    - {r}")
    return 1 if res.ladder[2]["status"] == "fail" or res.ladder[3]["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
