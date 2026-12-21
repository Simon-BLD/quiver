"""Case validation and diagnostics (docs/case_schema.md §6-7).

Levels:
  1 schema       structure, types, required fields, units of each quantity kind, unknown options, schema version
  2 integrity    canonical checksum, unique identifiers, cross references, frames, input paths and SHA-256
  3 physical     positive reference dimensions, Mach validity for the method, flight-state consistency
                 (V = M a, a = sqrt(gamma R T)), sweep conventions, reduced-frequency grid, modal metadata
                 (counts, ids, frequencies, normalisation, boundary conditions) against the referenced dataset
  4 capability   every requested feature is classified against the numerical code that exists today

Result status:
  ``invalid``            at least one error (levels 1-3)
  ``valid_unsupported``  correctly defined, but needs a feature that is not implemented, or not verified, in the
                         numerical code
  ``valid_supported``    correctly defined, and every feature exists in the verified numerical code
"Supported" never means "executable from the case file": the case-driven execution path does not exist in M9.1
(planned M9.2-M9.5). Each diagnostic has: level, code, JSON pointer, message, and a recommended correction (hint).

Readiness ladder of the structural input (M9.2, docs/modal_import.md §7), reported separately from the status:
  parsed                  the modal dataset was read
  structurally_validated  no error; ids unique; frequencies positive; normalisation established and checked
  coupling_ready          interface points on the aerodynamic surface; the coupling method (and edge augmentation) is
                          implemented for this case; slopes present when the method needs them
  flutter_executable      the case-driven run path exists: NOT reachable in M9.2
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np

from . import canonical, modal, units
from .frames import FrameError, Frames
from .schema import SCHEMAS, Validator, load_schema

TOL_CONSISTENCY = 1e-6        # relative tolerance of V = M a, a = sqrt(gamma R T) and of duplicated values
TOL_FREQ = 1e-9               # case frequencies vs dataset frequencies (relative)
TOL_MASS = 1e-6               # unit-modal-mass check
TOL_GEOMETRY = 1e-5           # interface point inside the planform, relative to the planform size
DLM_MACH_LIMIT = 1.0          # DLM: subsonic only
TRANSONIC_LIMITATION = 0.95   # CLAUDE.md §4: M >= 0.95 limitation-only

# capability levels
VERIFIED, AGARD_ONLY, UNVERIFIED, MISSING = "verified", "agard_specific", "available_unverified", "not_implemented"


@dataclass
class Report:
    path: str
    status: str = "invalid"
    diagnostics: list = field(default_factory=list)
    capabilities: list = field(default_factory=list)
    readiness: dict = field(default_factory=dict)
    checksum: str | None = None
    si: dict = field(default_factory=dict)

    def add(self, level, code, path, message, hint=""):
        self.diagnostics.append({"level": level, "code": code, "path": path, "message": message, "hint": hint})

    @property
    def errors(self):
        return [d for d in self.diagnostics if d["level"] == "error"]

    def codes(self, level=None):
        return [d["code"] for d in self.diagnostics if level is None or d["level"] == level]

    def as_dict(self):
        return {"path": self.path, "status": self.status, "checksum": self.checksum, "diagnostics": self.diagnostics,
                "capabilities": self.capabilities, "readiness": self.readiness}


def validate_file(path, check_files: bool = True) -> Report:
    path = Path(path)
    try:
        case = canonical.load_strict(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        r = Report(str(path))
        r.add("error", "JSON_PARSE", "/", f"cannot read case: {e}", "fix the JSON syntax (no duplicate keys, no NaN)")
        return r
    return validate(case, base_dir=path.parent, check_files=check_files, name=str(path))


def validate(case, base_dir=None, check_files: bool = True, name: str = "<case>") -> Report:
    r = Report(name)
    if not isinstance(case, dict):
        r.add("error", "SCHEMA_TYPE", "/", "case must be a JSON object")
        return r
    ver = case.get("schema_version")
    if ver is None:
        r.add("error", "MISSING_FIELD", "/schema_version", "schema_version is missing", f"add one of {sorted(SCHEMAS)}")
        return r
    if ver not in SCHEMAS:
        r.add("error", "UNSUPPORTED_SCHEMA_VERSION", "/schema_version", f"schema version {ver!r} is not supported",
              f"supported: {sorted(SCHEMAS)}; convert the case or upgrade the validator")
        return r
    for e in Validator(load_schema(ver)).errors(case):
        r.diagnostics.append(e)
    if r.errors:
        return r
    r.checksum = canonical.case_checksum(case)
    if case["integrity"]["canonical_sha256"] != r.checksum:
        r.add("error", "CASE_CHECKSUM_MISMATCH", "/integrity/canonical_sha256",
              f"declared {case['integrity']['canonical_sha256'][:16]}…, computed {r.checksum[:16]}…",
              "the case was edited after its checksum was set: review the change, then update the checksum "
              "(tools/aerocase/cli.py checksum --write)")
    _integrity(case, r, base_dir, check_files)
    if r.errors:
        return r
    _physical(case, r, base_dir, check_files)
    _capabilities(case, r)
    _readiness(case, r, check_files)
    if r.errors:
        r.status = "invalid"
    elif any(c["level"] in (MISSING, UNVERIFIED) for c in r.capabilities):
        r.status = "valid_unsupported"
    else:
        r.status = "valid_supported"
    return r


# ---------------------------------------------------------------------------------------------------------------- level 2
def _unique(r, items, where, what):
    seen = {}
    for i, it in enumerate(items):
        if it["id"] in seen:
            r.add("error", "DUPLICATE_ID", f"{where}/{i}/id", f"duplicate {what} id {it['id']!r} (also at index {seen[it['id']]})",
                  f"give every {what} a unique id")
        seen.setdefault(it["id"], i)
    return set(seen)


def resolve_input(base_dir, rel: str) -> Path:
    return (Path(base_dir) / PurePosixPath(rel)).resolve()


def _integrity(case, r, base_dir, check_files):
    prov = case["provenance"]
    refs = _unique(r, prov["references"], "/provenance/references", "reference")
    inputs = _unique(r, prov["inputs"], "/provenance/inputs", "input")
    frames = _unique(r, case["frames"], "/frames", "frame") | {"global"}
    _unique(r, case["aerodynamics"]["surfaces"], "/aerodynamics/surfaces", "surface")
    states = _unique(r, case["flight_conditions"]["states"], "/flight_conditions/states", "flight state")
    _unique(r, case["flight_conditions"]["sweeps"], "/flight_conditions/sweeps", "sweep")
    for i, inp in enumerate(prov["inputs"]):
        if "reference" in inp and inp["reference"] not in refs:
            r.add("error", "UNKNOWN_REFERENCE", f"/provenance/inputs/{i}/reference", f"reference {inp['reference']!r} not defined",
                  f"define it in /provenance/references (known: {sorted(refs)})")
    try:
        fr = Frames([{"id": f["id"], "parent": f.get("parent", "global"), "x_axis": f["x_axis"], "y_axis": f["y_axis"],
                      "origin_m": units.to_si(f["origin"], "length")} for f in case["frames"]])
        r.si["frames"] = fr
    except FrameError as e:
        r.add("error", "FRAME_INVALID", "/frames", str(e), "axes must be orthonormal unit vectors; parents must exist and not form a cycle")
    for ptr_, fid in [("/structure/frame", case["structure"]["frame"]), ("/aerodynamics/frame", case["aerodynamics"]["frame"])] + \
            [(f"/aerodynamics/surfaces/{i}/frame", s["frame"]) for i, s in enumerate(case["aerodynamics"]["surfaces"]) if "frame" in s]:
        if fid not in frames:
            r.add("error", "FRAME_UNKNOWN", ptr_, f"frame {fid!r} is not defined", f"define it in /frames (known: {sorted(frames)})")
    md = case["structure"]["modal_dataset"]
    if md["input"] not in inputs:
        r.add("error", "UNKNOWN_INPUT", "/structure/modal_dataset/input", f"input {md['input']!r} not defined",
              f"add it to /provenance/inputs (known: {sorted(inputs)})")
    sc = case["structure"]["modes"]["sign_convention"]
    if sc["rule"] == "aligned_to_reference_dataset" and sc.get("reference_input") not in inputs:
        r.add("error", "UNKNOWN_INPUT", "/structure/modes/sign_convention/reference_input",
              "sign alignment needs an existing reference input", "set reference_input to the id of the reference modal dataset")
    for i, s in enumerate(case["flight_conditions"]["sweeps"]):
        if s["state"] not in states:
            r.add("error", "UNKNOWN_STATE", f"/flight_conditions/sweeps/{i}/state", f"state {s['state']!r} not defined",
                  f"known states: {sorted(states)}")
    for p, ann in case.get("annotations", {}).items():
        if not _pointer_exists(case, p):
            r.add("error", "ANNOTATION_POINTER", f"/annotations/{p.replace('~', '~0').replace('/', '~1')}",
                  f"annotation pointer {p!r} does not resolve", "use a JSON pointer to an existing value, e.g. /aerodynamics/reference/semichord_b_ref")
    for i, inp in enumerate(prov["inputs"]):
        p = inp["path"]
        if PureWindowsPath(p).is_absolute() or PurePosixPath(p).is_absolute() or (len(p) > 1 and p[1] == ":"):
            r.add("error", "PATH_ABSOLUTE", f"/provenance/inputs/{i}/path", f"absolute path {p!r} is not portable",
                  "give the path relative to the directory of the case file")
            continue
        if "\\" in p:
            r.add("error", "PATH_STYLE", f"/provenance/inputs/{i}/path", f"backslash in {p!r}", "use forward slashes")
            continue
        if not check_files:
            continue
        if base_dir is None:
            r.add("error", "PATH_UNRESOLVED", f"/provenance/inputs/{i}/path", "no case directory to resolve relative paths",
                  "validate the case from its file (validate_file) or pass base_dir")
            continue
        f = resolve_input(base_dir, p)
        if not f.is_file():
            r.add("error", "PATH_NOT_FOUND", f"/provenance/inputs/{i}/path", f"{p!r} does not exist (resolved: {f})",
                  "paths are relative to the case file's directory; check the path or restore the file")
            continue
        h =hashlib.sha256(f.read_bytes()).hexdigest()
        if h != inp["sha256"]:
            r.add("error", "CHECKSUM_MISMATCH", f"/provenance/inputs/{i}/sha256",
                  f"{p}: file SHA-256 {h[:16]}… differs from the declared {inp['sha256'][:16]}…",
                  "the input changed: restore the recorded version, or review and re-declare it (new case revision)")


def _pointer_exists(doc, pointer: str) -> bool:
    if not pointer.startswith("/"):
        return False
    node = doc
    for raw in pointer[1:].split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------- level 3
def resolve_state(state: dict, gas: dict | None) -> dict:
    """SI flight state and the consistency problems found: returns {mach, rho, a, V, problems}."""
    M = float(state["mach"])
    rho = units.to_si(state["density"], "density")
    cand, problems = {}, []
    if "speed_of_sound" in state:
        cand["speed_of_sound"] = units.to_si(state["speed_of_sound"], "velocity")
    if "temperature" in state:
        if gas is None:
            problems.append(("MISSING_GAS_MODEL", "/temperature", "temperature given but no gas model",
                             "add /flight_conditions/gas (gamma, gas_constant) or give speed_of_sound instead"))
        else:
            T = units.to_si(state["temperature"], "temperature")
            Rg = units.to_si(gas["gas_constant"], "gas_constant")
            if T > 0 and Rg > 0:
                cand["temperature"] = math.sqrt(float(gas["gamma"]) * Rg * T)
    if "velocity" in state and M > 0:
        cand["velocity / mach"] = units.to_si(state["velocity"], "velocity") / M
    vals = list(cand.items())
    for (n1, a1), (n2, a2) in zip(vals, vals[1:]):
        if abs(a1 - a2) > TOL_CONSISTENCY * max(abs(a1), abs(a2)):
            problems.append(("FLIGHT_INCONSISTENT", "", f"speed of sound from {n1} ({a1:.6g} m/s) differs from {n2} ({a2:.6g} m/s)",
                             "Mach, velocity, speed of sound and temperature must satisfy V = M a and a = sqrt(gamma R T); "
                             "give only the independent quantities"))
    a = vals[0][1] if vals else None
    return {"mach": M, "rho": rho, "a": a, "V": None if a is None else M * a, "problems": problems,
            "a_from": [n for n, _ in vals]}


def _physical(case, r, base_dir, check_files):
    aero, st, fc, fl = case["aerodynamics"], case["structure"], case["flight_conditions"], case["flutter"]
    ref = aero["reference"]
    for k in ("semichord_b_ref", "chord_ref", "semispan_ref", "area_ref"):
        if k in ref:
            kind = "area" if k == "area_ref" else "length"
            if not units.to_si(ref[k], kind) > 0:
                r.add("error", "NONPOSITIVE_DIMENSION", f"/aerodynamics/reference/{k}", f"{k} must be positive",
                      "give the reference dimension of the planform (b_ref: the semichord used in k = omega b_ref / V)")
    r.si["b_ref_m"] = units.to_si(ref["semichord_b_ref"], "length")
    fr: Frames | None = r.si.get("frames")
    surfs = []
    if any(s["kind"] == "segmented" for s in aero["surfaces"]) or aero.get("geometry_sources"):
        _segmented(case, r, base_dir, check_files)
    for i, s in enumerate(aero["surfaces"]):
        P = f"/aerodynamics/surfaces/{i}"
        if s["kind"] == "segmented":
            surfs.append({"id": s["id"], "kind": "segmented"})
            continue
        for k in ("root_chord", "tip_chord"):
            if not units.to_si(s[k], "length") > 0:
                r.add("error", "NONPOSITIVE_DIMENSION", f"{P}/{k}", f"{k} must be positive", "chords are positive lengths")
        pts = np.array([units.to_si(s["root_le"], "length"), units.to_si(s["tip_le"], "length")])
        if fr is not None:
            pts = fr.points(pts, s.get("frame", aero["frame"]), aero["frame"])
        span = pts[1, 1] - pts[0, 1]
        if not span > 0:
            r.add("error", "GEOMETRY_INVALID", P, "tip must be outboard of the root (+y of the aerodynamic frame)",
                  "check root_le / tip_le and the surface frame")
        if abs(pts[1, 2] - pts[0, 2]) > 1e-9 * max(1.0, abs(span)):
            r.add("error", "GEOMETRY_INVALID", P, "planar_trapezoid needs root and tip at the same z (aerodynamic frame)",
                  "dihedral is not part of kind planar_trapezoid")
        surfs.append({"id": s["id"], "kind": "planar_trapezoid", "root_le_m": pts[0].tolist(), "tip_le_m": pts[1].tolist(),
                      "root_chord_m": units.to_si(s["root_chord"], "length"), "tip_chord_m": units.to_si(s["tip_chord"], "length"),
                      **s["discretization"]})
    r.si["surfaces"] = surfs
    machs = aero["mach_numbers"]
    if len(set(machs)) != len(machs):
        r.add("error", "DUPLICATE_VALUE", "/aerodynamics/mach_numbers", "duplicate Mach numbers", "list each Mach number once")
    for i, M in enumerate(machs):
        if M >= DLM_MACH_LIMIT:
            r.add("error", "MACH_INVALID_FOR_METHOD", f"/aerodynamics/mach_numbers/{i}", f"M = {M} is not subsonic",
                  "the DLM is a subsonic method (M < 1); remove the Mach number or choose another formulation")
        elif M >= TRANSONIC_LIMITATION:
            r.add("warning", "MACH_LIMITATION", f"/aerodynamics/mach_numbers/{i}", f"M = {M}: transonic, linear DLM is limitation-only",
                  "results at M >= 0.95 are not predictions (no transonic dip)")
    kv = aero["reduced_frequencies"]["values"]
    if any(b <= a for a, b in zip(kv, kv[1:])):
        r.add("error", "GRID_NOT_INCREASING", "/aerodynamics/reduced_frequencies/values", "k values must be strictly increasing",
              "sort the reduced frequencies and remove duplicates")
    r.si["k_values"] = kv
    gas = fc.get("gas")
    states = {}
    for i, s in enumerate(fc["states"]):
        P = f"/flight_conditions/states/{i}"
        for k, kind in (("density", "density"), ("speed_of_sound", "velocity"), ("temperature", "temperature"), ("velocity", "velocity")):
            if k in s and not units.to_si(s[k], kind) > 0:
                r.add("error", "INVALID_FLIGHT_STATE", f"{P}/{k}", f"{k} must be positive", "give a positive physical value")
        if s["mach"] not in machs:
            r.add("error", "MACH_NOT_TABULATED", f"{P}/mach", f"M = {s['mach']} is not in /aerodynamics/mach_numbers",
                  "add the Mach number to the aerodynamic model (GAFs are computed per Mach number)")
        if not s["mach"] > 0:
            r.add("error", "INVALID_FLIGHT_STATE", f"{P}/mach", "Mach number must be positive", "give the free-stream Mach number (> 0)")
        st_ = resolve_state(s, gas)
        for code, sub, msg, hint in st_["problems"]:
            r.add("error", code, P + sub, msg, hint)
        states[s["id"]] = st_
    r.si["states"] = states
    for i, sw in enumerate(fc["sweeps"]):
        P = f"/flight_conditions/sweeps/{i}"
        s = states.get(sw["state"])
        if s is None:
            continue
        if sw["convention"] == "fixed_mach_density_velocity_sweep":
            if "velocity" not in sw:
                r.add("error", "MISSING_FIELD", f"{P}/velocity", "a velocity sweep needs start, end, step", "add /velocity")
            if "density_range" in sw:
                r.add("error", "INCOMPATIBLE_OPTION", f"{P}/density_range", "density is fixed in this convention", "remove density_range")
            if sw.get("acknowledge_mach_velocity_decoupling") is not True:
                r.add("error", "MACH_VELOCITY_DECOUPLING", P,
                      "this convention varies V at fixed M and rho: the implied speed of sound a = V / M changes along the sweep, "
                      "so only one point (if any) is a physical atmospheric state",
                      "set acknowledge_mach_velocity_decoupling: true to adopt it deliberately (V-g diagram at fixed aerodynamics), "
                      "or use matched_velocity_density_sweep")
            elif s["V"] is not None:
                r.add("info", "MATCHED_POINT", P, f"the physically matched point is V = M a = {s['V']:.6g} m/s", "")
            if "velocity" in sw:
                v = sw["velocity"]
                end, step = units.to_si(v["end"], "velocity"), units.to_si(v["step"], "velocity")
                start = None if v["start"] == "auto" else units.to_si(v["start"], "velocity")
                if not step > 0 or not end > 0 or (start is not None and not (0 < start < end)):
                    r.add("error", "INVALID_SWEEP", f"{P}/velocity", "need 0 < start < end and step > 0", "give a positive step and 0 < start < end (or start 'auto')")
        else:
            if s["V"] is None:
                r.add("error", "FLIGHT_UNDERDETERMINED", f"/flight_conditions/states/{[x['id'] for x in fc['states']].index(sw['state'])}",
                      "a matched-velocity sweep needs V = M a: the state has no speed of sound, temperature or velocity",
                      "add speed_of_sound (or temperature with a gas model, or velocity)")
            if "velocity" in sw:
                r.add("error", "INCOMPATIBLE_OPTION", f"{P}/velocity", "velocity is fixed (V = M a) in this convention", "remove /velocity")
            if "density_range" not in sw:
                r.add("error", "MISSING_FIELD", f"{P}/density_range", "a density sweep needs density_range", "add start and end density")
            else:
                d0 = units.to_si(sw["density_range"]["start"], "density")
                d1 = units.to_si(sw["density_range"]["end"], "density")
                if not 0 < d0 < d1:
                    r.add("error", "INVALID_SWEEP", f"{P}/density_range", "need 0 < start < end", "give increasing positive densities")
    _modal(case, r, base_dir, check_files)
    tr = fl["tracking"]
    if any(sw.get("velocity", {}).get("start") == "auto" for sw in fc["sweeps"]) and "v_start_margin" not in tr:
        r.add("error", "MISSING_FIELD", "/flutter/tracking/v_start_margin", "start 'auto' needs v_start_margin",
              "V_start = margin * omega_max * b_ref / k_max (formulation; M6: margin 1.15)")


def _modal(case, r, base_dir, check_files):
    st = case["structure"]
    md, mo = st["modal_dataset"], st["modes"]
    ret = mo["retained"]
    if len(set(ret)) != len(ret):
        r.add("error", "DUPLICATE_MODE", "/structure/modes/retained", "a mode id is retained twice", "list each mode once")
    f_case = units.to_si(mo["frequencies"], "frequency")
    if len(f_case) != len(ret):
        r.add("error", "MODAL_COUNT_MISMATCH", "/structure/modes/frequencies",
              f"{len(f_case)} frequencies for {len(ret)} retained modes", "give one frequency per retained mode, same order")
    for i, f in enumerate(f_case):
        if not (math.isfinite(f) and f > 0):
            r.add("error", "MODAL_FREQUENCY_INVALID", f"/structure/modes/frequencies/value/{i}", f"frequency {f} Hz is not positive",
                  "elastic modes need positive natural frequencies (rigid-body modes are not supported)")
    if not units.to_si(mo["normalization"]["modal_mass"], "mass") > 0:
        r.add("error", "NONPOSITIVE_DIMENSION", "/structure/modes/normalization/modal_mass", "modal mass must be positive", "declare the positive modal mass of the dataset normalisation")
    if mo["normalization"]["check"] == "not_available":
        r.add("warning", "NORMALIZATION_UNVERIFIED", "/structure/modes/normalization/check",
              "the modal normalisation cannot be verified from the dataset", "provide lumped masses or a generalised-mass record")
    if st["damping"]["model"] == "hysteretic_uniform" and "g" not in st["damping"]:
        r.add("error", "MISSING_FIELD", "/structure/damping/g", "hysteretic damping needs g", "add g (e.g. 0.0)")
    r.si["modes"] = {"retained": ret, "freq_hz": f_case}
    if not check_files or base_dir is None or r.errors:
        return
    inp = {i["id"]: i for i in case["provenance"]["inputs"]}[md["input"]]
    try:
        data = modal.read(resolve_input(base_dir, inp["path"]), md["format"])
    except Exception as e:                                    # noqa: BLE001 - reported as a diagnostic
        r.add("error", "MODAL_READ_FAILED", "/structure/modal_dataset", f"cannot read the modal dataset: {e}",
              "check format and file")
        return
    r.si["modal_data"] = data
    if md["format"] == modal.INTERFACE and not data.meta["production_eligible"]:
        r.add("error", "MODAL_NORMALIZATION_UNESTABLISHED", "/structure/modal_dataset",
              f"the interface field's normalisation is {data.meta['normalization_status']!r} or failed a check: not usable for flutter",
              "re-import with mass evidence (FRD PGM, generalised masses, mass matrix or a referenced declaration)")
    if data.n_points != md["point_count"]:
        r.add("error", "MODAL_POINT_COUNT", "/structure/modal_dataset/point_count",
              f"dataset has {data.n_points} points, case declares {md['point_count']}", "correct point_count")
    if len(set(data.point_id.tolist())) != data.n_points:
        r.add("error", "DUPLICATE_POINT_ID", "/structure/modal_dataset", "duplicate interface point ids in the dataset",
              "point ids must be unique")
    if md["format"] == modal.GENERIC:
        u = data.meta["native_units"]
        if u.get("length") != md["units"]["length"] or u.get("mass") != md["units"]["mass"]:
            r.add("error", "MODAL_UNITS_MISMATCH", "/structure/modal_dataset/units",
                  f"dataset units {u} differ from the case {md['units']}", "declare the units recorded in the dataset")
        mm = units.to_si({"value": data.meta["modal_mass_native"], "unit": u["mass"]}, "mass")
        if abs(mm - units.to_si(mo["normalization"]["modal_mass"], "mass")) > TOL_CONSISTENCY * mm:
            r.add("error", "MODAL_NORMALIZATION_MISMATCH", "/structure/modes/normalization/modal_mass",
                  "case modal mass differs from the dataset record", "declare the dataset's modal mass")
    elif md["units"] != {"length": "m", "mass": "kg", "rotation": "rad"}:
        r.add("error", "MODAL_UNITS_MISMATCH", "/structure/modal_dataset/units", f"{md['format']} is stored in SI",
              'declare {"length": "m", "mass": "kg", "rotation": "rad"}')
    ids = data.mode_id.tolist()
    for j, m in enumerate(ret):
        if m not in ids:
            r.add("error", "MODE_NOT_IN_DATASET", f"/structure/modes/retained/{j}", f"mode {m} not in the dataset (modes {ids[0]}..{ids[-1]})",
                  "retain existing mode ids only")
        elif j < len(f_case):
            fd = float(data.freq_hz[ids.index(m)])
            if abs(fd - f_case[j]) > TOL_FREQ * fd:
                r.add("error", "MODAL_FREQUENCY_MISMATCH", f"/structure/modes/frequencies/value/{j}",
                      f"mode {m}: case {f_case[j]:.9g} Hz, dataset {fd:.9g} Hz", "copy the dataset frequency (or select another frequency set)")
    chk = mo["normalization"]["check"]
    sel = [ids.index(m) for m in ret if m in ids]
    if chk == "lumped_mass_in_dataset":
        if data.lumped_mass_kg is None:
            r.add("error", "NORMALIZATION_CHECK_UNAVAILABLE", "/structure/modes/normalization/check", "the dataset has no lumped mass",
                  "use check 'dataset_metadata' or 'not_available'")
        else:
            G = modal.generalized_mass_lumped(data)[np.ix_(sel, sel)]
            e = float(np.max(np.abs(G - np.eye(len(sel)))))
            r.si["normalization_error"] = e
            if e > TOL_MASS:
                r.add("error", "MODAL_NORMALIZATION_FAILED", "/structure/modes/normalization",
                      f"Phi^T M Phi deviates from I kg by {e:.3e} (after SI conversion)", "re-normalise the modes or correct modal_mass")
    elif chk == "dataset_metadata":
        if data.generalized_mass_kg is not None:
            e = float(np.max(np.abs(data.generalized_mass_kg[sel] - 1.0)))
            r.si["normalization_error"] = e
            if e > TOL_MASS:
                r.add("error", "MODAL_NORMALIZATION_FAILED", "/structure/modes/normalization", f"generalised mass deviates by {e:.3e} kg", "re-normalise the modes to unit modal mass")
        elif "unit" not in str(data.meta.get("normalisation_record", "")).lower() and "Phi^T M Phi" not in str(data.meta.get("normalisation_record", "")):
            r.add("error", "NORMALIZATION_RECORD_MISSING", "/structure/modes/normalization", "the dataset metadata has no normalisation record", "use check 'lumped_mass_in_dataset' or 'not_available'")
    _interface_geometry(case, r, data)
    bc = st["boundary_conditions"].get("constrained_point_ids")
    if bc is not None:
        ds = sorted(data.point_id[data.constrained].tolist())
        if sorted(bc) != ds:
            r.add("error", "BC_MISMATCH", "/structure/boundary_conditions/constrained_point_ids",
                  f"case {sorted(bc)} vs dataset {ds}", "declare the constrained points of the dataset")
    if case["coupling"]["excluded_points"] == "constrained" and not data.constrained.any():
        r.add("warning", "NO_CONSTRAINED_POINTS", "/coupling/excluded_points", "no constrained points in the dataset", "set excluded_points to 'none' or mark the constrained points")


def _interface_geometry(case, r, data):
    """Interface points transformed structural frame -> aerodynamic frame; distance to the (single) planar surface."""
    fr: Frames | None = r.si.get("frames")
    surfs = r.si.get("surfaces", [])
    if fr is None or len(surfs) != 1:
        return
    if surfs[0].get("kind") == "segmented":
        _interface_segmented(case, r, data, fr)
        return
    p = fr.points(data.xyz_m, case["structure"]["frame"], case["aerodynamics"]["frame"])
    r.si["interface_points_aero_m"] = p
    s = surfs[0]
    rl, tl = np.array(s["root_le_m"]), np.array(s["tip_le_m"])
    eta = (p[:, 1] - rl[1]) / (tl[1] - rl[1])
    x_le = rl[0] + eta * (tl[0] - rl[0])
    c = s["root_chord_m"] + eta * (s["tip_chord_m"] - s["root_chord_m"])
    size = max(s["root_chord_m"], s["tip_chord_m"], float(tl[1] - rl[1]))
    tol = TOL_GEOMETRY * size                                # coordinate rounding (AGARD joints: 7 digits, <= 0.8 um)
    outside = (eta < -tol / size) | (eta > 1 + tol / size) | (p[:, 0] < x_le - tol) | (p[:, 0] > x_le + c + tol)
    dz = float(np.max(np.abs(p[:, 2] - rl[2])))
    r.si["interface_max_out_of_plane_m"] = dz
    if outside.any():
        ids = data.point_id[outside][:5].tolist()
        r.add("warning", "INTERFACE_OUTSIDE_SURFACE", "/structure/frame",
              f"{int(outside.sum())} interface points lie outside the lifting surface in the aerodynamic frame (e.g. ids {ids})",
              "check the structural frame (origin, axes) and the length unit of the modal dataset")
    qc = case["coupling"]["quality_control"].get("max_interface_to_surface_distance")
    if qc is not None and dz > units.to_si(qc, "length"):
        r.add("error", "INTERFACE_OFF_SURFACE", "/coupling/quality_control/max_interface_to_surface_distance",
              f"interface points are up to {dz:.4g} m from the surface plane", "check frames and units, or justify a larger tolerance")


def _segmented(case, r, base_dir, check_files):
    """M9.3 segmented surfaces / geometry sources: resolution diagnostics (docs/aero_geometry.md). Fatal -> error,
    unsupported -> capability (reported in _capabilities), warning -> warning."""
    from . import aerogeom
    if base_dir is None or not check_files:
        if case["aerodynamics"].get("geometry_sources"):
            r.add("warning", "GEOMETRY_NOT_RESOLVED", "/aerodynamics/geometry_sources",
                  "geometry sources were not read (check_files=False)", "validate from the case file")
            return
    geo = aerogeom.resolve(case["aerodynamics"], case["frames"], base_dir or ".")
    r.si["aero_geometry"] = geo
    for d in geo.diagnostics:
        if d["level"] == "fatal":
            r.add("error", d["code"], d["path"], d["message"], d["hint"])
        elif d["level"] == "warning":
            r.add("warning", d["code"], d["path"], d["message"], d["hint"])


def _interface_segmented(case, r, data, fr):
    """Interface points vs a segmented surface: M9.3 coverage diagnostics (geometric only)."""
    from . import aeromesh, coverage
    geo = r.si.get("aero_geometry")
    if geo is None or geo.fatal or len(geo.surfaces) != 1:
        return
    p = fr.points(data.xyz_m, case["structure"]["frame"], case["aerodynamics"]["frame"])
    r.si["interface_points_aero_m"] = p
    cov = coverage.diagnostics(aeromesh.build(geo), p, data.point_id)
    r.si["coverage"] = cov
    s = next(iter(cov["surfaces"].values()))
    r.si["interface_max_out_of_plane_m"] = s.get("max_normal_distance_m", 0.0)
    if cov["verdict"] == "incompatible":
        r.add("warning", "INTERFACE_OUTSIDE_SURFACE", "/structure/frame", "; ".join(cov["reasons"]),
              "check the structural frame (origin, axes) and the length unit of the modal dataset")
    qc = case["coupling"]["quality_control"].get("max_interface_to_surface_distance")
    dz = s.get("max_normal_distance_m", 0.0)
    if qc is not None and dz > units.to_si(qc, "length"):
        r.add("error", "INTERFACE_OFF_SURFACE", "/coupling/quality_control/max_interface_to_surface_distance",
              f"interface points are up to {dz:.4g} m from the surface", "check frames and units, or justify a larger tolerance")


# ---------------------------------------------------------------------------------------------------------------- level 4
def _cap(r, feature, level, ptr_, msg):
    r.capabilities.append({"feature": feature, "level": level, "path": ptr_, "message": msg})


def _capabilities(case, r):
    aero, st, cp, fc = case["aerodynamics"], case["structure"], case["coupling"], case["flight_conditions"]
    agard_fmt = st["modal_dataset"]["format"].startswith("agard-")
    _cap(r, "case_execution", MISSING, "/", "no case-driven execution path exists yet (M9.2-M9.5); the numerical chain is run "
         "by the historical milestone tools")
    r.capabilities.pop()                                      # reported in the summary, not counted against the case
    fmt = st["modal_dataset"]["format"]
    if agard_fmt:
        _cap(r, f"modal format {fmt}", AGARD_ONLY, "/structure/modal_dataset/format", "reader and verified chain for the AGARD 121-joint datasets")
    elif fmt == modal.INTERFACE:
        _cap(r, f"modal format {fmt}", UNVERIFIED, "/structure/modal_dataset/format",
             "generic import (M9.2) -> tools/aerocase/adapter.to_modalset -> verified coupling input; the GAF / flutter chain has "
             "not been executed from an imported field (no production DLM run in M9.2)")
    else:
        _cap(r, f"modal format {fmt}", MISSING, "/structure/modal_dataset/format",
             "reader implemented (tools/aerocase/modal.py); not connected to coupling / GAF / flutter (M9.2)")
    n = len(aero["surfaces"])
    seg = any(s["kind"] == "segmented" for s in aero["surfaces"])
    if seg and n == 1:
        _cap(r, "lifting surfaces", UNVERIFIED, "/aerodynamics/surfaces",
             "segmented surface (M9.3 mesher, geometry and topology verified); no DLM result has been computed from it")
    else:
        _cap(r, "lifting surfaces", VERIFIED if n == 1 else MISSING, "/aerodynamics/surfaces",
             "single planar trapezoid (aero3d.mesh.trapezoidal_wing)" if n == 1 else f"{n} surfaces: multi-surface DLM and interference not implemented")
    geo = r.si.get("aero_geometry")
    for d in (geo.diagnostics if geo is not None else []):
        if d["level"] == "unsupported":
            _cap(r, f"geometry {d['code']}", MISSING, d["path"], d["message"])
    for i, s in enumerate(aero["surfaces"]):
        if s.get("control_surfaces"):
            _cap(r, "control surfaces", MISSING, f"/aerodynamics/surfaces/{i}/control_surfaces",
                 "geometry and panel topology only (M9.3); control-surface aerodynamics, hinge dynamics and coupling are not implemented")
    for i, s in enumerate(r.si.get("surfaces", [])):
        if s.get("kind") == "segmented":
            continue
        if s["chord_spacing"] == "cosine" or s["span_spacing"] == "cosine":
            _cap(r, "cosine panel spacing", UNVERIFIED, f"/aerodynamics/surfaces/{i}/discretization",
                 "implemented in the mesh generator, not used in a verified flutter chain")
    f = aero["formulation"]
    _cap(r, f"DLM kernel {f['kernel']}", VERIFIED, "/aerodynamics/formulation/kernel", "M4 verification (quartic = baseline, parabolic = cross-check)")
    _cap(r, f"symmetry {f['symmetry']}", VERIFIED if f["symmetry"] == "symmetric" else UNVERIFIED, "/aerodynamics/formulation/symmetry",
         "y = 0 mirror used by the verified chain" if f["symmetry"] == "symmetric" else "AIC option exists; no verified flutter chain uses it")
    ip = aero["reduced_frequencies"]["interpolation"]
    _cap(r, f"GAF interpolation {ip['method']}/{ip['low_k']}", VERIFIED, "/aerodynamics/reduced_frequencies/interpolation",
         "coupling.gaf_interp.GAFInterpolator (M6 pre-registered selection: cubic, none)")
    if aero["reduced_frequencies"]["values"][0] != 0.0:
        _cap(r, "k grid not starting at 0", MISSING, "/aerodynamics/reduced_frequencies/values",
             "GAFInterpolator needs k nodes starting at 0")
    m = cp["method"]
    if m == "grid":
        _cap(r, "coupling grid", AGARD_ONLY if agard_fmt else MISSING, "/coupling/method", "two-stage cubic on the 11 x 11 TM joint grid only")
    else:
        _cap(r, f"coupling {m}", VERIFIED, "/coupling/method", "coupling.operators (M5); IPS-R is the baseline")
    if cp["edge_augmentation"]["enabled"]:
        problems = []
        if cp["edge_augmentation"].get("spacing_fraction", 0.1) != 0.1:
            problems.append("spacing fraction is hard-wired to 0.1 (11 x 11 joint grid)")
        s0 = r.si.get("surfaces", [{}])[0]
        le = np.asarray(s0.get("root_le_m", [0.0, 0.0, 0.0]))
        if s0.get("kind") == "segmented":
            problems.append("edge augmentation is defined for a planar_trapezoid only (segmented surfaces: M9.4)")
        elif n != 1 or np.max(np.abs(le)) > 1e-12 * max(1.0, s0.get("root_chord_m", 1.0)):    # round-off of frame transforms
            problems.append("needs a single trapezoid with its root LE at the aerodynamic-frame origin (chord fraction "
                            "f = (x - eta x_tip) / c is computed from the origin)")
        fr = r.si.get("frames")
        if fr is not None:
            R, o = fr.between(st["frame"], aero["frame"])
            if not (np.allclose(R, np.eye(3), atol=1e-14, rtol=0) and np.allclose(o, 0.0, atol=1e-12, rtol=0)):
                problems.append("structural points are used in aerodynamic coordinates without transformation; the "
                                "structural and aerodynamic frames must coincide")
        _cap(r, "edge augmentation (IPS-R)", MISSING if problems else VERIFIED, "/coupling/edge_augmentation",
             "; ".join(problems) if problems else "operators.edge_augmentation (M5)")
    elif m == "ips_rot":
        _cap(r, "ips_rot without edge augmentation", MISSING, "/coupling/edge_augmentation", "ips_rot always augments edges")
    sc = st["modes"]["sign_convention"]["rule"]
    if sc == "aligned_to_reference_dataset":
        _cap(r, "sign alignment to a reference dataset", AGARD_ONLY, "/structure/modes/sign_convention",
             "tools/m3b/m3b_common.align_to (AGARD chain); flutter results are sign-invariant, so it is never required")
    conv = {sw["convention"] for sw in fc["sweeps"]}
    for c in sorted(conv):
        _cap(r, f"flight convention {c}", VERIFIED, "/flight_conditions/sweeps",
             "flutter3d.analyse (fixed M, rho: M6 primary)" if c.startswith("fixed") else "flutter3d.solve_density_at_speed (M6 secondary)")
    if st["damping"]["model"] == "hysteretic_uniform" and st["damping"].get("g", 0.0) != 0.0:
        _cap(r, "structural damping g > 0", UNVERIFIED, "/structure/damping", "supported by agard_system, not exercised in a verified 3-D chain")
    if st["preload"]["included"]:
        _cap(r, "preload / geometric stiffness", MISSING, "/structure/preload", "not implemented")


def _readiness(case, r, check_files):
    """Readiness ladder (module docstring); the reasons name what stops the next level."""
    if not check_files:
        r.readiness = {"level": "not_evaluated", "reasons": ["the modal dataset was not read (check_files=False)"]}
        return
    data = r.si.get("modal_data")
    if data is None:
        r.readiness = {"level": "not_parsed", "reasons": sorted(set(r.codes("error"))) or ["the modal dataset was not read"]}
        return
    reasons = []
    if r.errors:
        r.readiness = {"level": "parsed", "reasons": sorted(set(r.codes("error")))}
        return
    if case["structure"]["modes"]["normalization"]["check"] == "not_available":
        r.readiness = {"level": "parsed", "reasons": ["normalisation not verifiable from the dataset (check 'not_available')"]}
        return
    level = "structurally_validated"
    cp = case["coupling"]
    if "interface_points_aero_m" not in r.si:
        reasons.append("interface geometry not checked: needs one planar surface and resolvable frames")
    if "INTERFACE_OUTSIDE_SURFACE" in r.codes():
        reasons.append("interface points outside the lifting surface")
    for c in r.capabilities:
        if c["level"] == MISSING and (c["feature"].startswith("coupling") or c["feature"].startswith("edge augmentation")
                                      or c["feature"].startswith("ips_rot")):
            reasons.append(f"{c['feature']}: {c['message']}")
    if cp["method"] == "ips_rot":
        ids = data.mode_id.tolist()
        sel = [ids.index(m) for m in case["structure"]["modes"]["retained"] if m in ids]
        if not np.all(np.isfinite(data.rotation[:, :2, sel])):
            reasons.append("ips_rot needs slopes (theta_x, theta_y) at every interface point")
    if cp["excluded_points"] == "constrained" and data.meta.get("has_constrained") is False:
        reasons.append("constrained points are excluded but the dataset has no constrained flags")
    if not reasons:
        level = "coupling_ready"
    reasons.append("flutter_executable: no case-driven run path (M9.3-M9.5)")
    r.readiness = {"level": level, "reasons": reasons}
