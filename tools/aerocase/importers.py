"""Modal-data importers (M9.2; docs/modal_import.md §3-4): CalculiX .frd/.inp/.dat and CSV with a mapping file.

Both build a RAW record in native units and frame and pass it, with explicit normalisation evidence, to
``modaldata.build``. Specifications are JSON documents validated against
  schemas/aerocase-calculix-import-1.0.schema.json   (CalculiX)
  schemas/aerocase-csv-mapping-1.0.schema.json       (CSV)
with the M9.1 subset interpreter; paths are relative to the specification file, every source file is checked against
its declared SHA-256 before it is read.
"""
from __future__ import annotations

import csv
import difflib
import json
from pathlib import Path, PurePosixPath

import numpy as np

from . import calculix_io as C
from . import femesh, modaldata, units
from .modaldata import ModalImportError, problem
from .schema import Validator

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
SPEC_SCHEMAS = {"aerocase-calculix-import/1": "aerocase-calculix-import-1.0.schema.json",
                "aerocase-csv-mapping/1": "aerocase-csv-mapping-1.0.schema.json"}
FRD_COORD_REL = 5.5e-6        # E12.5: 6 significant digits -> |rounding| <= 5e-6 |x|
FREQ_REL = 1e-6               # .dat / PGK print 7 digits


def _schema_check(spec, where):
    s = spec.get("schema")
    if s not in SPEC_SCHEMAS:
        raise ModalImportError([problem("UNSUPPORTED_SPEC", where, f"unknown specification schema {s!r}",
                                        f"use one of {sorted(SPEC_SCHEMAS)}")])
    errs = Validator(json.loads((SCHEMA_DIR / SPEC_SCHEMAS[s]).read_text(encoding="utf-8"))).errors(spec)
    if errs:
        raise ModalImportError([problem(e["code"], f"{where}{e['path']}", e["message"], e["hint"]) for e in errs])


def _source(base, rec, role):
    p = (Path(base) / PurePosixPath(rec["path"])).resolve()
    if not p.is_file():
        raise ModalImportError([problem("SOURCE_NOT_FOUND", role, f"{rec['path']} does not exist (resolved {p})",
                                        "paths are relative to the specification file")])
    h = modaldata.sha256_file(p)
    if h != rec["sha256"]:
        raise ModalImportError([problem("SOURCE_CHECKSUM", role, f"{p.name}: SHA-256 {h[:16]}... differs from the declared "
                                        f"{rec['sha256'][:16]}...", "the file changed: verify it, then declare the new checksum")])
    return p, {"role": role, "path": rec["path"], "sha256": h, "bytes": p.stat().st_size}


def load_spec(path):
    path = Path(path)
    from .canonical import load_strict
    return load_strict(path.read_text(encoding="utf-8")), path.parent


# ------------------------------------------------------------------------------------------------------- CalculiX
def import_calculix(spec: dict, base_dir) -> modaldata.ModalDataset:
    _schema_check(spec, "calculix import")
    files = {}
    frd_p, files["frd"] = _source(base_dir, spec["files"]["frd"], "frd")
    inp_p = dat_p = None
    if "inp" in spec["files"]:
        inp_p, files["inp"] = _source(base_dir, spec["files"]["inp"], "inp")
    if "dat" in spec["files"]:
        dat_p, files["dat"] = _source(base_dir, spec["files"]["dat"], "dat")
    try:
        frd = C.read_frd(frd_p)
        inp = C.read_inp(inp_p) if inp_p else None
        dat = C.read_dat(dat_p) if dat_p else None
    except C.CalculixFormatError as e:
        raise ModalImportError([problem("FORMAT", "calculix", str(e), "check the file; only the documented subset is read")]) from None
    P = []
    modal = [m for m in frd.modes if m.mode is not None]
    if not modal:
        raise ModalImportError([problem("NO_MODES", frd_p.name, "no modal result blocks (PMODE) in the .frd",
                                        "run a *FREQUENCY step with *NODE FILE U")])
    want = spec.get("modes") or [m.mode for m in modal]
    by_mode = {}
    for m in modal:
        if m.mode in by_mode:
            P.append(problem("DUPLICATE_MODE", f"{frd_p.name}:{m.line}", f"mode {m.mode} appears twice"))
        by_mode[m.mode] = m
    for k in want:
        if k not in by_mode:
            P.append(problem("MODE_NOT_FOUND", frd_p.name, f"mode {k} not in the .frd (modes {sorted(by_mode)})"))
        elif "DISP" not in by_mode[k].fields:
            P.append(problem("MISSING_DISPLACEMENT", f"{frd_p.name}:{by_mode[k].line}", f"mode {k} has no DISP field",
                             "write the eigenvectors with *NODE FILE U"))
    if P:
        raise ModalImportError(P)
    sel = [by_mode[k] for k in want]
    ids0 = sel[0].fields["DISP"]["node_ids"]
    for m in sel:
        f = m.fields["DISP"]
        if f["components"][:3] != ["D1", "D2", "D3"]:
            P.append(problem("MISSING_COMPONENT", f"{frd_p.name}:{m.line}", f"mode {m.mode}: DISP components {f['components']}"))
        if not np.array_equal(f["node_ids"], ids0):
            P.append(problem("INCONSISTENT_NODES", f"{frd_p.name}:{m.line}",
                             f"mode {m.mode}: {len(f['node_ids'])} nodes, mode {sel[0].mode}: {len(ids0)} nodes or different ids",
                             "every mode must cover the same node set"))
    if P:
        raise ModalImportError(P)
    order = np.argsort(ids0)
    ids = ids0[order]
    T = np.stack([m.fields["DISP"]["values"][order, :3] for m in sel], 2)
    rot_fields = sorted({k for m in sel for k in m.fields if k != "DISP"})
    fpos = {int(n): k for k, n in enumerate(frd.node_ids)}
    miss = [int(n) for n in ids if int(n) not in fpos]
    if miss:
        raise ModalImportError([problem("UNKNOWN_NODE", frd_p.name, f"result nodes without coordinates, e.g. {miss[:5]}")])
    xyz_frd = frd.coords[[fpos[int(n)] for n in ids]]
    xyz, elements, constrained, bc = xyz_frd, frd.elements, None, []
    if inp is not None:
        ipos = {int(n): k for k, n in enumerate(inp.node_ids)}
        miss = [int(n) for n in ids if int(n) not in ipos]
        if miss:
            raise ModalImportError([problem("DECK_MISMATCH", inp_p.name, f"{len(miss)} result nodes are not in the deck, e.g. {miss[:5]}",
                                            "the .inp must be the deck that produced the .frd")])
        xyz = inp.coords[[ipos[int(n)] for n in ids]]
        dev = np.abs(xyz - xyz_frd)
        lim = FRD_COORD_REL * np.maximum(np.abs(xyz), np.abs(xyz_frd)) + 1e-300
        if np.any(dev > lim):
            k = np.unravel_index(np.argmax(dev / lim), dev.shape)
            raise ModalImportError([problem("DECK_MISMATCH", inp_p.name,
                                            f"node {ids[k[0]]}: deck coordinate {xyz[k]} vs .frd {xyz_frd[k]} beyond the .frd precision",
                                            "the .inp must be the deck that produced the .frd")])
        for fam, e in frd.elements.items():
            d = inp.elements.get(fam)
            if d is None or not (np.array_equal(d["ids"], e["ids"]) and np.array_equal(d["conn"], e["conn"])):
                raise ModalImportError([problem("DECK_MISMATCH", inp_p.name, f"{fam} connectivity differs between deck and .frd",
                                                "the .inp must be the deck that produced the .frd")])
        elements = {fam: {"ids": d["ids"], "conn": d["conn"], "types": sorted(d["types"])} for fam, d in inp.elements.items()}
        con_ids = set(C.constrained_nodes(inp).tolist())
        constrained = np.array([int(n) in con_ids for n in ids])
        bc = [{"target": t, "first_dof": a, "last_dof": b} for t, a, b in inp.boundary]
    f_hz = np.array([m.freq_hz for m in sel])
    checks = []
    pgk = np.array([np.nan if m.pgk is None else m.pgk for m in sel])
    pgm = np.array([np.nan if m.pgm is None else m.pgm for m in sel])
    if np.all(np.isfinite(pgk)) and np.all(np.isfinite(pgm)):
        fk = np.sqrt(np.maximum(pgk / pgm, 0)) / (2 * np.pi)
        d = np.abs(fk / f_hz - 1)
        checks.append({"name": "frequency: .frd header vs sqrt(PGK/PGM)/2pi", "max_rel_deviation": float(d.max()), "tolerance": FREQ_REL,
                       "pass": bool(d.max() <= FREQ_REL)})
    if dat is not None:
        dm = list(dat["mode"])
        miss = [k for k in want if k not in dm]
        if miss:
            raise ModalImportError([problem("DAT_MISMATCH", dat_p.name, f"modes {miss} not in the .dat eigenvalue table")])
        fd = np.array([dat["freq_hz"][dm.index(k)] for k in want])
        d = np.abs(fd / f_hz - 1)
        checks.append({"name": "frequency: .frd header vs .dat table", "max_rel_deviation": float(d.max()), "tolerance": FREQ_REL,
                       "pass": bool(d.max() <= FREQ_REL)})
        ev = np.array([dat["eigenvalue"][dm.index(k)] for k in want])
        if np.any(ev <= 0):
            raise ModalImportError([problem("NONPHYSICAL_FREQUENCY", dat_p.name, f"non-positive eigenvalues {ev[ev <= 0].tolist()}",
                                            "rigid-body or unstable modes cannot be imported")])
    bad = [c["name"] for c in checks if not c["pass"]]
    if bad:
        raise ModalImportError([problem("FREQUENCY_INCONSISTENT", "calculix", f"failed: {bad}", "the files do not belong to one run")])
    unit = spec["units"]
    nopt = spec.get("normalization", {})
    use = nopt.get("evidence", ["frd_generalized_mass", "dat_participation", "deck_mass"])
    evidence, notes = [], []
    if "frd_generalized_mass" in use:
        if np.all(np.isfinite(pgm)):
            evidence.append({"kind": "generalized_mass", "values": pgm.tolist(), "unit": unit["mass"],
                             "label": ".frd PGM (CalculiX phi^T M phi)"})
        else:
            notes.append(".frd has no PGM record for every mode")
    if "dat_participation" in use and dat is not None and "modal_mass_from_participation" in dat:
        dm = list(dat["mode"])
        v = np.array([dat["modal_mass_from_participation"][dm.index(k)] for k in want])
        if np.all(np.isfinite(v) & (v > 0)):
            evidence.append({"kind": "generalized_mass", "values": v.tolist(), "unit": unit["mass"],
                             "label": ".dat participation^2 / effective modal mass"})
        else:
            notes.append(".dat participation / effective mass do not determine every modal mass")
    if "deck_mass" in use:
        if inp is None:
            notes.append("independent deck mass: no .inp supplied")
        else:
            try:
                M, complete, label = _deck_mass(inp, ids, nopt.get("deck_mass_quadrature", "reduced"))
                evidence.append({"kind": "mass_matrix", "matrix": M, "unit": unit["mass"], "complete": complete, "label": label})
            except (femesh.MeshError, ValueError, KeyError) as e:
                notes.append(f"independent deck mass not available: {e}")
    if "declared" in nopt:
        evidence.append({"kind": "declared", **nopt["declared"]})
    raw = {"point_id": ids, "xyz": xyz, "translation": T, "rotation": None, "mode_id": want,
           "frequencies": {"value": f_hz.tolist(), "unit": "Hz"}, "constrained": constrained, "elements": elements,
           "mass_unit": unit["mass"], "source_label": frd_p.name,
           "frequency_record": {"source": ".frd 100C header (10 significant digits)", "checks": checks}}
    ds = modaldata.build(raw, length_unit=unit["length"], frame=spec.get("frame"), evidence=evidence,
                         sign_rule=spec.get("sign_convention", "as_provided"), tolerances=nopt.get("tolerances"),
                         meta={"id": spec["dataset"]["id"], "structural_model_id": spec["dataset"]["structural_model_id"],
                               "description": spec["dataset"].get("description", ""),
                               "provenance": {"importer": "tools/aerocase/importers.import_calculix", "spec_schema": spec["schema"],
                                              "source_files": list(files.values()),
                                              "solver": {"name": "CalculiX", "version": frd.header.get("VERSION", "unknown")}},
                               "source_format": {"frd": "ASCII, E12.5 (6 significant digits)", "coordinates": "deck (.inp)" if inp else
                                                 ".frd (6 significant digits)", "rotation_fields": rot_fields,
                                                 "rotations": "not available: the .frd holds translations only (DISP); no "
                                                              "rotational DOF is created"},
                               "boundary_conditions": {"records": bc, "constrained_rule": "translations 1-3 fixed by *BOUNDARY"},
                               "generalized_stiffness_record": {"frd_PGK": None if not np.all(np.isfinite(pgk)) else pgk.tolist()},
                               "normalization_notes": notes})
    ds.node_sets = {} if inp is None else {k: v for k, v in inp.nsets.items() if len(v) < len(ids)}
    return ds


def _deck_mass(inp, ids, quadrature):
    """Independent consistent translational mass from the deck (densities, sections, thickness)."""
    fams = list(inp.elements)
    if len(fams) != 1 or fams[0] not in femesh.SUPPORTED:
        raise femesh.MeshError(f"element families {fams}: deck mass implemented for a single family of {femesh.SUPPORTED}")
    fam = fams[0]
    E = inp.elements[fam]
    eid = E["ids"]
    rho = np.full(len(eid), np.nan)
    thick_e = np.full(len(eid), np.nan)
    nodal = False
    pos = {int(e): k for k, e in enumerate(eid.tolist())}
    for s in inp.sections:
        if s["elset"] not in inp.elsets:
            raise KeyError(f"section elset {s['elset']}")
        dens = inp.materials.get(s["material"], {}).get("density")
        if dens is None:
            raise ValueError(f"material {s['material']} has no *DENSITY")
        for e in inp.elsets[s["elset"]].tolist():
            rho[pos[e]] = dens
            if s["thickness"] is not None:
                thick_e[pos[e]] = s["thickness"]
        nodal |= s["nodal_thickness"]
    if np.isnan(rho).any():
        raise ValueError(f"{int(np.isnan(rho).sum())} elements without a section / density")
    ipos = {int(n): k for k, n in enumerate(inp.node_ids)}
    if fam == "quad8":
        tn = None
        if nodal:
            tn = np.array([inp.nodal_thickness.get(int(n), np.nan) for n in inp.node_ids])
            if np.isnan(tn[np.unique([ipos[int(v)] for v in E["conn"].ravel()])]).any():
                raise ValueError("NODAL THICKNESS missing for element nodes")
        M = femesh.mass_matrix(inp.node_ids, inp.coords, fam, E["conn"], rho, thickness_nodal=tn,
                               thickness_e=None if nodal else thick_e)
        complete, label = False, "deck consistent mass (S8 translational; rotary inertia neglected)"
    else:
        M = femesh.mass_matrix(inp.node_ids, inp.coords, fam, E["conn"], rho, quadrature=quadrature)
        complete, label = True, f"deck consistent mass (C3D20, {quadrature} integration)"
    sel = np.array([ipos[int(n)] for n in ids])
    if len(sel) != M.shape[0]:
        M = M[sel][:, sel]
    else:
        M = M[sel][:, sel]
    return M, complete, label


# ------------------------------------------------------------------------------------------------------------- CSV
def _read_csv(path, prefix, delimiter):
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = []
    for ln, line in enumerate(text.splitlines(), 1):
        if not line.strip() or (prefix and line.startswith(prefix)):
            continue
        rows.append((ln, line))
    if not rows:
        raise ModalImportError([problem("EMPTY", Path(path).name, "no data rows")])
    rd = list(csv.reader([r[1] for r in rows], delimiter=delimiter))
    header = [h.strip() for h in rd[0]]
    if len(set(header)) != len(header):
        dup = sorted({h for h in header if header.count(h) > 1})
        raise ModalImportError([problem("DUPLICATE_COLUMN", f"{Path(path).name}:{rows[0][0]}", f"duplicate columns {dup}")])
    return header, [(rows[i][0], r) for i, r in enumerate(rd[1:], 1)]


def import_csv(mapping: dict, base_dir) -> modaldata.ModalDataset:
    _schema_check(mapping, "csv mapping")
    src_p, src_rec = _source(base_dir, mapping["source"], "csv")
    files = [src_rec]
    name = src_p.name
    header, rows = _read_csv(src_p, mapping["source"].get("comment_prefix", "#"), mapping["source"].get("delimiter", ","))
    col = {h: k for k, h in enumerate(header)}
    P = []
    modes = mapping["modes"]["ids"]

    def need(c, what, mode=None):
        if c not in col:
            close = difflib.get_close_matches(c, header, n=2)
            P.append(problem("MISSING_COLUMN", f"{name}, column {c!r}" + (f", mode {mode}" if mode is not None else ""),
                             f"{what}: column not found", f"did you mean {close}?" if close else f"columns: {header[:12]}..."))
        return c

    cm = mapping["columns"]
    need(cm["point_id"], "point id")
    for a in "xyz":
        if isinstance(cm[a], str):
            need(cm[a], f"coordinate {a}")
    tr = mapping["modes"]["translation"]
    rot = mapping["modes"].get("rotation")
    for m in modes:
        for a in "xyz":
            if tr.get(a):
                need(tr[a].format(mode=m), f"translation {a}", m)
            if rot and rot.get(a):
                need(rot[a].format(mode=m), f"rotation {a}", m)
    if cm.get("constrained"):
        need(cm["constrained"], "constrained flag")
    if P:
        raise ModalImportError(P)

    def num(ln, r, c, what, mode=None):
        try:
            v = float(r[col[c]])
        except (ValueError, IndexError):
            got = r[col[c]] if col[c] < len(r) else "<missing>"
            P.append(problem("BAD_VALUE", f"{name}:{ln}, column {c!r}" + (f", mode {mode}" if mode is not None else ""),
                             f"{what}: cannot read {got!r} as a number", "fix the value or the column mapping"))
            return np.nan
        return v

    n, nm = len(rows), len(modes)
    pid = np.zeros(n, int)
    xyz = np.zeros((n, 3))
    T = np.full((n, 3, nm), np.nan)
    Rt = None if not rot else np.full((n, 3, nm), np.nan)
    con = np.zeros(n, bool) if cm.get("constrained") else None
    for i, (ln, r) in enumerate(rows):
        if len(r) != len(header):
            P.append(problem("ROW_LENGTH", f"{name}:{ln}", f"{len(r)} fields, header has {len(header)}"))
            continue
        v = num(ln, r, cm["point_id"], "point id")
        if np.isfinite(v) and v != int(v):
            P.append(problem("BAD_VALUE", f"{name}:{ln}, column {cm['point_id']!r}", f"point id {v} is not an integer"))
        pid[i] = int(v) if np.isfinite(v) else -1
        for k, a in enumerate("xyz"):
            xyz[i, k] = num(ln, r, cm[a], f"coordinate {a}") if isinstance(cm[a], str) else float(cm[a]["value"])
        for j, m in enumerate(modes):
            for k, a in enumerate("xyz"):
                if tr.get(a):
                    T[i, k, j] = num(ln, r, tr[a].format(mode=m), f"translation {a}", m)
                if rot and rot.get(a):
                    Rt[i, k, j] = num(ln, r, rot[a].format(mode=m), f"rotation {a}", m)
        if con is not None:
            s = r[col[cm["constrained"]]].strip().lower()
            if s not in ("0", "1", "true", "false", "yes", "no"):
                P.append(problem("BAD_VALUE", f"{name}:{ln}, column {cm['constrained']!r}", f"constrained flag {s!r}",
                                 "use 0/1, true/false or yes/no"))
            con[i] = s in ("1", "true", "yes")
    if P:
        raise ModalImportError(P)
    absent = [a for a in "xyz" if not tr.get(a)]
    if absent:
        raise ModalImportError([problem("MISSING_COMPONENT", f"{name}: translation", f"components {absent} not mapped",
                                        "M9.2 requires all three translations (map a column of zeros only if the source states them as zero)")])
    fr = mapping["frequencies"]
    if "values" in fr:
        fv = fr["values"]
    else:
        jp, rec = _source(base_dir, fr["json_file"], "frequencies")
        files.append(rec)
        node = json.loads(jp.read_text(encoding="utf-8"))
        for part in fr["json_file"]["pointer"].strip("/").split("/"):
            node = node[int(part)] if isinstance(node, list) else node[part]
        sel = fr["json_file"].get("select_modes", True)
        fv = [node[m - 1] for m in modes] if sel else node
    nrm = mapping["normalization"]
    evidence = []
    if nrm["kind"] == "declared":
        evidence.append({"kind": "declared", "modal_mass": nrm["modal_mass"], "reference": nrm.get("reference", "")})
        mass_unit = nrm["modal_mass"]["unit"]
    elif nrm["kind"] == "generalized_mass":
        evidence.append({"kind": "generalized_mass", "values": nrm["values"], "unit": nrm["unit"], "label": nrm.get("label", "mapping")})
        mass_unit = nrm["unit"]
    else:
        mass_unit = None
    raw = {"point_id": pid, "xyz": xyz, "translation": T, "rotation": Rt, "mode_id": modes,
           "frequencies": {"value": fv, "unit": fr["unit"]}, "constrained": con, "source_label": name,
           "rotation_representation": None if not rot else rot["representation"], "mass_unit": mass_unit,
           "frequency_record": {"source": "mapping values" if "values" in fr else f"{fr['json_file']['path']}#{fr['json_file']['pointer']}"}}
    ds = modaldata.build(raw, length_unit=mapping["units"]["length"], frame=mapping.get("frame"), evidence=evidence,
                         sign_rule=mapping.get("sign_convention", "as_provided"),
                         meta={"id": mapping["dataset"]["id"], "structural_model_id": mapping["dataset"]["structural_model_id"],
                               "description": mapping["dataset"].get("description", ""),
                               "provenance": {"importer": "tools/aerocase/importers.import_csv", "spec_schema": mapping["schema"],
                                              "source_files": files},
                               "source_format": {"csv": "wide layout (one row per point, columns per mode)",
                                                 "rotations": "from the mapped columns" if rot else "not available",
                                                 "rotation_representation": None if not rot else rot["representation"],
                                                 "constant_columns": {a: cm[a] for a in "xyz" if not isinstance(cm[a], str)}},
                               "boundary_conditions": {"constrained_rule": f"column {cm.get('constrained')!r}" if con is not None else "none"}})
    ds.node_sets = {}
    return ds
