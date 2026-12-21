"""Generic case-driven GAF and p-k flutter execution (M9.5; docs/m9_5_preregistration.md §3, docs/flutter_execution.md).

    run file (aerocase-flutter-run/1) -> case (aeroelastic-case/1.x) + coupling (M9.4) + aero-matrix sources
      1 validation     case (M9.1), coupling (M9.4, level 7), mesh rebuilt from the case (M9.3) == coupling mesh,
                       identities case <-> field <-> coupling, modes / frequencies / normalisation, flight states,
                       solver options, capability gates                                       (no numerical work)
      2 preparation    Q_ss(M) per Mach from the sources (legacy caches with explicit equivalence, content-addressed
                       store) or a cost estimate for what is missing                            (no AIC assembly)
      3 execution      missing Q_ss (only if allowed and within budget); Q_hh = Phi^T Q_ss Phi; GAFInterpolator;
                       modal system; flutter3d.analyse (verified p-k, crossings, k-method cross-check, stability)
      4 postprocessing candidates, classification, M8.5 eigensolution export, results dataset + summary

Every physical input comes from the case (no driver defaults). Modal system (formulation Eq. 1.4; identical to
``flutter3d.agard_system`` for unit modal masses):

    M = diag(m),  K = diag(m omega^2),  B = diag(g m omega)  (p-k: viscous equivalent of the hysteretic g),
    K_hyst = diag(m omega^2 (1 + i g))  (k-method),   q_inf Q(k) [N/m],  k = omega b_ref / V,  e^{+i omega t}.

Nothing here contains an AGARD constant; the only AGARD knowledge is the labelled legacy registry (aeromatrix).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "tools" / "pk_export"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from . import aeromatrix as am  # noqa: E402
from . import canonical, flutterio, outcome, units  # noqa: E402
from .coupling_geom import CouplingError  # noqa: E402
from .flightstate import FlightStateError, Sweep, resolve_sweeps  # noqa: E402

RUN_SCHEMA = "aerocase-flutter-run/1"
RUN_SCHEMA_11 = "aerocase-flutter-run/1.1"         # M18.1: adds structural_damping {"model": "from_dataset"}
RUN_SCHEMA_FILES = {RUN_SCHEMA: "aerocase-flutter-run-1.0.schema.json", RUN_SCHEMA_11: "aerocase-flutter-run-1.1.schema.json"}
GENERATOR = "tools/aerocase/flutterrun.py (M9.5; M11.2 assessment)"
# options that flutter3d.analyse / density_continuation / pk_flutter_points apply internally (cannot be configured)
FIXED_SOLVER = {"max_iter": 200, "oscillatory_tol": 1e-9, "mac_min": 0.9, "max_refine": 10, "continuation_steps": 20,
                "inert_g_noise": 1e-9, "refinement": "brent", "initialisation": "density_continuation",
                "label_order": "ascending_in_vacuo_frequency"}
FREQ_TOL = 1e-9
DISCLAIMER = ("Linear subsonic DLM with p-k at fixed (M, rho). A numerical prediction of the stated model; agreement "
              "with another computation (cache reuse, regression) is not physical validation.")
NOT_MODELLED = ["several lifting surfaces / aerodynamic interference", "control surfaces and hinge dynamics",
                "nonplanar or dihedral DLM", "transonic aerodynamics (M >= 0.95 limitation-only)",
                "in-plane (u, v) aerodynamic coupling", "matched-velocity density sweeps", "preload / geometric stiffness"]


class RunError(ValueError):
    def __init__(self, problems: list[dict], partial: dict | None = None):
        self.problems = problems
        self.partial = partial or {}
        super().__init__("; ".join(f"{p['code']}: {p['message']}" for p in problems))

    @property
    def codes(self):
        return [p["code"] for p in self.problems]


def _p(code, where, msg):
    return {"code": code, "where": where, "message": msg}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).resolve().as_posix()


def src_tree_sha256() -> str:
    """M7a definition (tools/verify_all.py): concatenated posix path + SHA-256 in path order, src/agard_flutter/**.py."""
    files = {p.relative_to(ROOT).as_posix(): _sha(p) for p in sorted((ROOT / "src" / "agard_flutter").rglob("*.py"))}
    keys = sorted(files, key=lambda k: tuple(k.lower().split("/")))
    return hashlib.sha256("".join(k + files[k] for k in keys).encode()).hexdigest()


def tools_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "tools" / "aerocase").glob("*.py")) + [ROOT / "tools/pk_export/pk_eigen_export.py"]:
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def run_environment() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:                                    # noqa: BLE001  (informational only)
            return None
    st = git("status", "--porcelain")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": None if st is None else bool(st),
            "python": sys.version.split()[0], "note": "informational; excluded from reproducibility comparisons"}


# ------------------------------------------------------------------------------------------------- coupling view
@dataclass
class CouplingView:
    """What the driver needs from an M9.4 coupling, built in memory (spec) or loaded (file, fully verified)."""
    source: str
    id: str
    method: str                     # ips | ips_r
    H_j: np.ndarray
    H_xj: np.ndarray
    H_l: np.ndarray
    phi_s: np.ndarray
    mode_id: list
    freq_hz: np.ndarray
    xy: np.ndarray                  # interface points in the aero frame (n, 2)
    constrained: np.ndarray
    aeromesh: object
    panelmesh: object
    spec: dict
    inputs: dict
    ladder: list
    quality: dict
    warnings: list
    damping: dict | None = None      # M18.1: per-mode g of the coupling's interface field {"g": {mode_id: g}, "record": ...}


def _field_damping(inputs: dict) -> dict | None:
    """Per-mode hysteretic g carried by the coupling's interface field (M18.1), or None. The field file must be the
    coupling input (same SHA-256); the convention is converted in modaldata.g_from_record only."""
    from .interface import load_field
    from .modaldata import g_from_record
    rec = (inputs or {}).get("interface_field") or {}
    p = ROOT / rec["path"] if rec.get("path") else None
    if p is None or not p.is_file() or _sha(p) != rec.get("sha256"):
        return None
    F = load_field(p)
    if F.modal_damping is None:
        return None
    g = g_from_record(F.modal_damping, F.meta["damping"]["convention"])
    return {"g": {int(m): float(v) for m, v in zip(F.mode_id, g)}, "record": F.meta["damping"]}


def _g_json(g):
    """g for JSON records: a number (uniform, unchanged) or a list per retained mode (M18.1)."""
    return float(g) if np.ndim(g) == 0 else [float(v) for v in np.asarray(g, float)]


def coupling_view(path: Path) -> CouplingView:
    from . import coupling as cpl
    from . import couplingio, meshio
    path = Path(path)
    if path.suffix == ".json":
        spec, base = cpl.load_spec(path)
        c = cpl.build(spec, base)
        return CouplingView(source=f"built from spec {_rel(path)} (sha256 {_sha(path)})", id=spec["id"], method=c.spline.method,
                            H_j=c.H_j, H_xj=c.H_xj, H_l=c.H_l, phi_s=c.phi_s, mode_id=[int(m) for m in c.mode_id],
                            freq_hz=np.asarray(c.freq_hz, float), xy=c.field.xyz[:, :2].copy(), constrained=c.field.constrained,
                            aeromesh=c.aeromesh, panelmesh=c.panelmesh, spec=spec, inputs=c.inputs, ladder=c.ladder,
                            quality=c.quality, warnings=list(c.warnings), damping=_field_damping(c.inputs))
    ops, phi, meta = couplingio.load_operators(path)
    a, _ = couplingio.read(path)
    mp = (ROOT / meta["inputs"]["aero_mesh"]["path"])
    ma, mmeta = meshio.read(mp)
    pm = meshio.to_panelmesh(ma, mmeta)
    n = meta["n_real_points"]
    return CouplingView(source=f"loaded {_rel(path)} (sha256 {_sha(path)})", id=meta["id"], method=meta["method"],
                        H_j=ops.H_j, H_xj=ops.H_xj, H_l=ops.H_l, phi_s=phi, mode_id=[int(m) for m in a["mode_id"]],
                        freq_hz=a["freq_hz"], xy=a["spline_points"][:n], constrained=a["constrained"],
                        aeromesh=pm.to_aeromesh(label=meta["inputs"]["aero_mesh"]["id"] or ""), panelmesh=pm, spec=meta["spec"],
                        inputs=meta["inputs"], ladder=meta["capability"], quality=meta["quality"],
                        warnings=list(meta["quality"].get("warnings", [])), damping=_field_damping(meta["inputs"]))


# -------------------------------------------------------------------------------------------------- modal system
def modal_system(freq_hz, Qk, rho: float, g: float = 0.0, modal_mass=None, mode_ids=None, meta: dict | None = None):
    """AeroelasticSystem of a modal model (formulation Eq. 1.4). freq_hz [Hz]; modal_mass [kg] (default 1);
    g hysteretic structural damping (p-k: viscous equivalent B = g m omega). Equal to flutter3d.agard_system for m = 1."""
    from agard_flutter.aeroelastic_system import AeroelasticSystem
    w = 2 * np.pi * np.asarray(freq_hz, float)
    n = len(w)
    m = np.ones(n) if modal_mass is None else np.asarray(modal_mass, float)
    ids = tuple(range(1, n + 1)) if mode_ids is None else tuple(mode_ids)
    if tuple(Qk.mode_ids) != ids:
        raise ValueError(f"mode sets differ: structure {ids} vs GAF {Qk.mode_ids}")
    if modal_mass is None:
        M, K, B, Kh = np.eye(n), np.diag(w**2), np.diag(g * w), np.diag(w**2 * (1 + 1j * g)).astype(complex)
    else:
        M, K, B, Kh = np.diag(m), np.diag(m * w**2), np.diag(g * m * w), np.diag(m * w**2 * (1 + 1j * g)).astype(complex)
    return AeroelasticSystem(M=M, B=B, K=K, K_hyst=Kh, Q=Qk, b_ref=Qk.b_ref, rho=float(rho),
                             dof_names=tuple(f"xi{i}" for i in ids), dof_units=tuple("m" for _ in range(n)), W=M.copy(),
                             metadata=dict(meta or {}, modes=list(ids), freq_hz=list(map(float, freq_hz)),
                                           g_struct=g if np.ndim(g) == 0 else _g_json(g), rho=float(rho)))


def analyse_modal(table, freq_hz, rho: float, g: float, settings: dict, sweep_V: tuple, modal_mass=None, progress=None):
    """Execution core (stage 3) for one GAF table and one fixed-(M, rho) sweep. Returns (system, analysis, status, error).

    table: GAFTable (k nodes from 0, Q [m], mode_ids in the retained order); settings: from ``solver_settings``;
    sweep_V: (V_start or None for 'auto', V_end, dV) [m/s]. A k-range exit (interpolator) or any solver exception is
    returned as an error status, never as 'stable'.

    M17: an interpolator that cannot be built (e.g. a non-finite GAF) is an error status as well (it previously raised
    out of the driver); ``progress`` (optional callable(dict)) is passed to the analysis (phase and step counts, no
    numerical effect)."""
    from agard_flutter.coupling.gaf_interp import GAFInterpolator
    from agard_flutter.flutter3d import analyse, v_start
    try:
        Qk = GAFInterpolator(table, settings["interpolation"], settings["low_k"], tuple(table.mode_ids))
    except Exception as e:                      # noqa: BLE001 - never 'stable', never an unhandled crash
        return None, None, "aborted_error", f"GAF interpolation not available: {type(e).__name__}: {e}"
    s = modal_system(freq_hz, Qk, rho, g, modal_mass, table.mode_ids, {"gaf": Qk.describe()})
    V_start, V_end, dV = sweep_V
    if V_start is None:
        # flutter3d.v_start takes omega_max = sqrt(max diag K), valid for unit modal mass only; the in-vacuo frequencies
        # of the diagonal modal system are sqrt(K_ii / M_ii) (identical, bitwise, for M = I)
        V0 = v_start(s, Qk.k_max, settings["v_start_margin"]) if modal_mass is None else \
            settings["v_start_margin"] * float(np.sqrt(np.max(np.diag(s.K) / np.diag(s.M)))) * s.b_ref / Qk.k_max
    else:
        V0 = float(V_start)
    k_start = float(np.max(2 * np.pi * np.asarray(freq_hz))) * s.b_ref / V0
    if k_start > Qk.k_max:
        return s, None, "rejected_k_range", (f"the highest in-vacuo root needs k = {k_start:.4g} > k_max = {Qk.k_max} at "
                                             f"V_start = {V0:.4g} m/s (no extrapolation)")
    try:
        fa = analyse(s, V_end=V_end, dV=dV, V0=V0, k_min=settings["k_min"], n_k=settings["n_k"],
                     pk_kw={"tol_abs": settings["tol_abs"], "tol_rel": settings["tol_rel"]}, progress=progress)
    except ValueError as e:
        st = "aborted_k_range" if "outside the tabulated range" in str(e) else "aborted_error"
        return s, None, st, f"{type(e).__name__}: {e}"
    except Exception as e:                      # noqa: BLE001 - any solver failure is an error status, never 'stable'
        return s, None, "aborted_error", f"{type(e).__name__}: {e}"
    return s, fa, ("flutter_onset_found" if fa.critical is not None else "no_onset_in_sweep"), None


# --------------------------------------------------------------------------------------------------- settings gate
def solver_settings(case: dict) -> tuple[dict, list]:
    P = []
    fl, aero = case["flutter"], case["aerodynamics"]
    pk, tr, cr, km = fl["pk"], fl["tracking"], fl["crossings"], fl.get("k_method")
    given = {"max_iter": pk["max_iter"], "oscillatory_tol": pk["oscillatory_tol"], "mac_min": tr["mac_min"],
             "max_refine": tr["max_refine"], "continuation_steps": tr.get("continuation_steps", FIXED_SOLVER["continuation_steps"]),
             "inert_g_noise": cr["inert_g_noise"], "refinement": cr["refinement"], "initialisation": tr["initialisation"],
             "label_order": tr["label_order"]}
    for k, v in given.items():
        if v != FIXED_SOLVER[k]:
            P.append(_p("UNSUPPORTED_SOLVER_OPTION", f"/flutter/*/{k}", f"{k} = {v!r}: the verified analysis applies "
                        f"{FIXED_SOLVER[k]!r} internally and cannot honour another value"))
    if fl["method"] != "pk":
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/flutter/method", f"method {fl['method']!r}"))
    if km is None:
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/flutter/k_method", "k_method settings (k_min, n_k) are required: the "
                    "verified analysis always runs the k-method cross-check (no driver default)"))
    ip = aero["reduced_frequencies"]["interpolation"]
    from agard_flutter.coupling.gaf_interp import LOWK, METHODS
    if ip["method"] not in METHODS or ip["low_k"] not in LOWK:
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/aerodynamics/reduced_frequencies/interpolation", f"{ip} not available"))
    if ip.get("extrapolation") != "forbidden":
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/aerodynamics/reduced_frequencies/interpolation/extrapolation",
                    "GAF extrapolation beyond the tabulated k range is never allowed"))
    kv = aero["reduced_frequencies"]["values"]
    if kv[0] != 0.0:
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/aerodynamics/reduced_frequencies/values", "k nodes must start at 0"))
    f = aero["formulation"]
    if f["symmetry"] != "symmetric":
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/aerodynamics/formulation/symmetry", f"symmetry {f['symmetry']!r}: only "
                    "the y = 0 symmetric half model is verified in a flutter chain"))
    if f["steady_part"] != "vlm" or f["method"] != "dlm":
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/aerodynamics/formulation", f"{f}"))
    st = {"tol_abs": pk["tol_abs_k"], "tol_rel": pk["tol_rel_k"], "interpolation": ip["method"], "low_k": ip["low_k"],
          "v_start_margin": tr.get("v_start_margin"), "k_min": None if km is None else km["k_min"],
          "n_k": None if km is None else km["n_k"], "fixed": dict(FIXED_SOLVER), "kernel": f["kernel"],
          "symmetry": f["symmetry"], "steady": f["steady_part"], "k_nodes": [float(k) for k in kv]}
    return st, P


# ------------------------------------------------------------------------------------------------------- prepared
@dataclass
class Prepared:
    run: dict
    run_path: Path
    case: dict
    case_path: Path
    validation: dict
    cv: CouplingView
    retained: list
    sel: list
    freq_hz: np.ndarray
    g: float                       # uniform hysteretic g, or (M18.1) an array per retained mode
    b_ref: float
    settings: dict
    sweeps: list
    resolutions: dict
    ladder: list
    warnings: list
    acks: dict
    plan: dict = field(default_factory=dict)
    computed: list = field(default_factory=list)          # aero-matrix computations of this run (run environment only)


def load_run(path) -> tuple[dict, Path]:
    from .schema import Validator
    path = Path(path)
    run = json.loads(path.read_text(encoding="utf-8"))
    sch = run.get("schema")
    sv = Validator(json.loads((ROOT / "schemas" / RUN_SCHEMA_FILES.get(sch, RUN_SCHEMA_FILES[RUN_SCHEMA])).read_text(encoding="utf-8")))
    errs = sv.errors(run)
    if errs or sch not in RUN_SCHEMA_FILES:
        raise RunError([_p("RUN_INVALID", e.get("path", ""), e.get("message", "")) for e in errs] or
                       [_p("RUN_INVALID", "/schema", f"expected one of {sorted(RUN_SCHEMA_FILES)}")])
    return run, path.parent


def _resolve(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (base / q).resolve()


FRAME_TOL = 1e-12


def frame_consistency(case: dict, spec: dict) -> list:
    """The case declares where its structural (interface) frame lies relative to the aerodynamic frame (validator, M9.3
    interface coverage); the M9.4 coupling applies its own explicit transform. They must be the same rigid map:
    |R_case - R_coupling| <= 1e-12 and |t_case - t_coupling| <= 1e-12 max(1, |t|) m. Otherwise COUPLING_CASE_MISMATCH."""
    from .frames import FrameError, Frames
    try:
        fr = Frames([{"id": f["id"], "parent": f.get("parent", "global"), "x_axis": f["x_axis"], "y_axis": f["y_axis"],
                      "origin_m": units.to_si(f["origin"], "length")} for f in case["frames"]])
        Rc, tc = fr.between(case["structure"]["frame"], case["aerodynamics"]["frame"])
    except (FrameError, KeyError) as e:
        return [_p("COUPLING_CASE_MISMATCH", "/frames", f"structural -> aerodynamic frame not resolvable: {e}")]
    tr = spec.get("transform") or {}
    try:
        Rs, ts = np.asarray(tr["rotation"], float), np.asarray(tr["translation_m"], float)
    except (KeyError, TypeError, ValueError):
        return [_p("COUPLING_CASE_MISMATCH", "/coupling", "the coupling has no explicit transform")]
    dR, dt = float(np.abs(Rc - Rs).max()), float(np.abs(tc - ts).max())
    if dR > FRAME_TOL or dt > FRAME_TOL * max(1.0, float(np.abs(ts).max())):
        return [_p("COUPLING_CASE_MISMATCH", "/structure/frame", f"case frame {case['structure']['frame']!r} -> "
                   f"{case['aerodynamics']['frame']!r} differs from the coupling transform (max |dR| {dR:.3g}, max |dt| "
                   f"{dt:.3g} m); the validator and the coupling would place the structure differently")]
    return []


def prepare(run_path, resolve_matrices: bool = True) -> Prepared:
    """Stages 1 and 2. Raises RunError with every fatal problem found (no numerical work is done)."""
    from . import aeroprep
    from .validate import resolve_input, validate_file
    run, base = load_run(run_path)
    P, W = [], []
    case_path = _resolve(base, run["case"])
    rep = validate_file(case_path)
    case = canonical.load_strict(case_path.read_text(encoding="utf-8"))
    val = {"status": rep.status, "checksum": rep.checksum, "errors": rep.errors,
           "capabilities": rep.capabilities, "readiness": rep.readiness}
    if rep.status == "invalid":
        raise RunError([_p("CASE_INVALID", d["path"], f"{d['code']}: {d['message']}") for d in rep.errors],
                       {"validation": val})
    acks = dict(run.get("acknowledgements", {}))
    settings, sp = solver_settings(case)
    P += sp
    # ---- coupling (M9.4)
    try:
        cv = coupling_view(_resolve(base, run["coupling"]))
    except CouplingError as e:
        raise RunError([_p("COUPLING_NOT_READY", pr.get("where", ""), f"{pr['code']}: {pr['message']}") for pr in e.problems] + P,
                       {"validation": val}) from None
    except ValueError as e:                     # couplingio format / binding errors
        raise RunError([_p("COUPLING_NOT_READY", "coupling", str(e))] + P, {"validation": val}) from None
    lad = {l["level"]: l for l in cv.ladder}
    if lad.get(7, {}).get("status") not in ("pass", "pass_with_warnings"):
        P.append(_p("COUPLING_NOT_READY", "coupling", f"coupling level 7: {lad.get(7, {}).get('status')} "
                    f"{lad.get(7, {}).get('reasons')}"))
    dlm5 = lad.get(5, {}).get("status")
    if dlm5 == "available_unverified" and not acks.get("unverified_dlm_geometry"):
        P.append(_p("DLM_GEOMETRY_UNVERIFIED", "/acknowledgements/unverified_dlm_geometry", "the planar DLM is available but "
                    "not verified for this geometry (aero mesh level 5); execution needs an explicit acknowledgement and the "
                    "results are an integration demonstration, not validated"))
    elif dlm5 not in ("verified", "available_unverified"):
        P.append(_p("COUPLING_NOT_READY", "aero_mesh", f"aero mesh level 5 status {dlm5!r}"))
    # ---- identity: case structural input == coupling interface field
    st = case["structure"]
    inp = {i["id"]: i for i in case["provenance"]["inputs"]}
    mi = inp.get(st["modal_dataset"]["input"])
    if st["modal_dataset"]["format"] != "aerocase-interface-field/1" or mi is None:
        P.append(_p("STRUCTURE_MISMATCH", "/structure/modal_dataset", "the case must reference an aerocase-interface-field/1 "
                    "dataset (M9.2 import) that the coupling uses"))
    else:
        case_field = resolve_input(case_path.parent, mi["path"])
        cf = cv.inputs["interface_field"]
        if mi["sha256"] != cf["sha256"] or _rel(case_field) != cf["path"]:
            P.append(_p("STRUCTURE_MISMATCH", "/structure/modal_dataset", f"case modal input {_rel(case_field)} "
                        f"({mi['sha256'][:12]}…) is not the coupling interface field {cf['path']} ({cf['sha256'][:12]}…)"))
    # ---- mesh rebuilt from the case == coupling mesh; reference values
    b_ref = units.to_si(case["aerodynamics"]["reference"]["semichord_b_ref"], "length")
    try:
        res = aeroprep.run(case_path)
        same = res.mesh is not None and all(np.array_equal(getattr(res.mesh, a), getattr(cv.panelmesh, a))
                                            for a in ("nodes", "panel_nodes"))
    except Exception as e:                      # noqa: BLE001
        same, res = False, None
        W.append(f"aero mesh could not be rebuilt from the case: {e}")
    if not same:
        P.append(_p("MESH_MISMATCH", "/aerodynamics", "the coupling's aero mesh is not the mesh the case defines (M9.3 "
                    "rebuild differs)"))
    mref = (cv.inputs.get("aero_mesh", {}).get("reference") or {})
    if mref.get("b_ref_m") is not None and float(mref["b_ref_m"]) != b_ref:
        P.append(_p("MESH_MISMATCH", "/aerodynamics/reference/semichord_b_ref", f"b_ref {b_ref} != aero mesh {mref['b_ref_m']}"))
    # ---- case structural frame -> aerodynamic frame == the coupling's explicit transform (p_a = R p_i + t)
    P += frame_consistency(case, cv.spec)
    # ---- case coupling block <-> M9.4 spec
    cc, spec = case["coupling"], cv.spec
    want = {"ips_rot": "ips_r", "ips": "ips"}.get(cc["method"])
    if want != cv.method:
        P.append(_p("COUPLING_CASE_MISMATCH", "/coupling/method", f"case {cc['method']!r} vs coupling {cv.method!r} "
                    "(ips_rot <-> ips_r, ips <-> ips; the grid spline is not generic)"))
    if cc["load_transfer"] != "transpose_of_displacement_spline" or spec.get("load_model") != "quarter_chord_point":
        P.append(_p("COUPLING_CASE_MISMATCH", "/coupling/load_transfer", "the case load transfer (transpose of the "
                    "load-point displacement spline) needs the M9.4 load model quarter_chord_point"))
    if cv.method == "ips_r":
        ea, aug = cc["edge_augmentation"], spec.get("augmentation", {})
        off = ea.get("delta_fraction", 0) * ea.get("spacing_fraction", 0)
        ok = (ea.get("enabled") and aug.get("offset_chord_frac") == off and aug.get("offset_span_frac") == off
              and aug.get("augment_constrained") is (cc["excluded_points"] != "constrained"))
        if not ok:
            P.append(_p("COUPLING_CASE_MISMATCH", "/coupling/edge_augmentation", f"case delta x spacing = {off} and excluded "
                        f"points {cc['excluded_points']!r} vs coupling augmentation {aug}"))
    # ---- modes, frequencies, normalisation, damping
    retained = list(st["modes"]["retained"])
    sel = []
    if len(set(retained)) != len(retained) or any(m not in cv.mode_id for m in retained):
        P.append(_p("MODES_MISMATCH", "/structure/modes/retained", f"retained {retained} vs coupling modes {cv.mode_id}"))
    else:
        sel = [cv.mode_id.index(m) for m in retained]
        fc_ = units.to_si(st["modes"]["frequencies"], "frequency") if "frequencies" in st["modes"] else None
        if fc_ is None or len(fc_) != len(sel) or np.max(np.abs(np.asarray(fc_) / cv.freq_hz[sel] - 1)) > FREQ_TOL:
            P.append(_p("MODES_MISMATCH", "/structure/modes/frequencies", "case frequencies differ from the coupled modal "
                        f"data by more than {FREQ_TOL} (relative)"))
    nm = cv.quality.get("normalisation", {})
    if (not nm.get("production_eligible") or st["modes"]["normalization"]["convention"] != "unit_modal_mass"
            or st["modes"]["normalization"].get("check") == "not_available"):
        P.append(_p("MODAL_MASS_UNVERIFIED", "/structure/modes/normalization", f"unit modal mass not established "
                    f"(coupling normalisation {nm.get('status')!r}, production eligible {nm.get('production_eligible')})"))
    dm = st["damping"]
    g = float(dm.get("g", 0.0)) if dm["model"] == "hysteretic_uniform" else 0.0
    if dm["model"] != "hysteretic_uniform" and float(dm.get("g", 0.0)) != 0.0:
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/structure/damping", f"damping model {dm['model']!r} with g = {dm['g']}: "
                    "a damping value is given but the model applies none (ambiguous; never silently ignored)"))
    if g != 0.0 and not acks.get("structural_damping"):
        P.append(_p("STRUCTURAL_DAMPING_UNVERIFIED", "/structure/damping", f"g = {g}: structural damping is implemented "
                    "(p-k viscous equivalent g omega) but not exercised in a verified 3-D chain; acknowledge it explicitly"))
    sd = run.get("structural_damping")
    if sd is not None and sd.get("model") == "from_dataset":        # M18.1, Amendment A.6
        missing = [m for m in retained if cv.damping is None or m not in cv.damping["g"]]
        if dm["model"] != "none":                    # review B F14: any uniform model conflicts, g = 0 included
            P.append(_p("DAMPING_CONFLICT", "/structural_damping", f"the case selects the damping model {dm['model']!r} "
                        f"(g = {dm.get('g', 0.0)}) and the run selects the modal dataset's damping; the case model must "
                        "be 'none' (never combined, never silently overridden)"))
        elif cv.damping is None or missing:
            P.append(_p("DAMPING_UNAVAILABLE", "/structural_damping", "the run selects the modal dataset's damping, but the "
                        "coupling's interface field carries none" + (f" for modes {missing}" if cv.damping else "")
                        + " (or its file is not the coupling input)"))
        elif sel:
            if not acks.get("structural_damping"):
                P.append(_p("STRUCTURAL_DAMPING_UNVERIFIED", "/structural_damping", "per-mode structural damping from the "
                            "modal dataset is not exercised in a verified 3-D chain; acknowledge it explicitly"))
            g = np.array([cv.damping["g"][m] for m in retained], float)
            rec = cv.damping["record"]
            W.append(f"structural damping from the modal dataset ({rec['convention']}; source: {rec.get('source')}): per-mode "
                     f"g = {_g_json(g)} for modes {retained}; constant zeta and constant g are equivalent (g = 2 zeta) only at "
                     "each mode's natural frequency (e^{+i omega t}; B = g m omega, K_hyst = m omega^2 (1 + i g))")
    if st["preload"]["included"]:
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/structure/preload", "preload / geometric stiffness not implemented"))
    # ---- flight states
    try:
        sweeps = resolve_sweeps(case, run["sweeps"])
    except FlightStateError as e:
        sweeps = []
        P += e.problems
    if any(sw.V_start is None for sw in sweeps) and settings["v_start_margin"] is None:
        P.append(_p("UNSUPPORTED_SOLVER_OPTION", "/flutter/tracking/v_start_margin", "start 'auto' needs v_start_margin"))
    # ---- ladder levels 1-7 (coupling) + 8
    ladder = [dict(l) for l in cv.ladder if l["level"] <= 7]
    W += [f"coupling: {w}" for w in cv.warnings]
    fatal_partial = {"validation": val, "ladder": ladder}
    if P:
        raise RunError(P, fatal_partial)
    prep = Prepared(run=run, run_path=Path(run_path), case=case, case_path=case_path, validation=val, cv=cv, retained=retained,
                    sel=sel, freq_hz=cv.freq_hz[sel], g=g, b_ref=b_ref, settings=settings, sweeps=sweeps, resolutions={},
                    ladder=ladder, warnings=W, acks=acks)
    if resolve_matrices:
        resolve_aero_matrices(prep, base)
    prep.plan = plan_record(prep)
    return prep


# ------------------------------------------------------------------------------------------------ aero matrices
def _identity(prep: Prepared, mach: float) -> tuple[str, dict]:
    s, cv = prep.settings, prep.cv
    rec = am.identity_record(cv.aeromesh.corners, cv.H_j, cv.H_xj, cv.H_l, mach, s["k_nodes"], prep.b_ref, s["kernel"],
                             s["symmetry"], s["steady"])
    return am.identifier(rec), rec


def resolve_aero_matrices(prep: Prepared, base: Path) -> None:
    s, cv = prep.settings, prep.cv
    srcs = prep.run["aero_matrices"]["sources"]
    P = []
    for mach in sorted({sw.mach for sw in prep.sweeps}):
        mid, rec = _identity(prep, mach)
        got = None
        for src in srcs:
            try:
                if src["kind"] == "legacy_registry":
                    r = am.LegacyRegistry(_resolve(base, src["path"])).resolve(cv, mach, s["k_nodes"], prep.b_ref, s["kernel"],
                                                                               s["symmetry"], s["steady"])
                    if r is not None:
                        got = am.Resolution(mach, r[0], "legacy_cache_operator_equivalent", dict(r[1], identifier=mid))
                elif src["kind"] == "store":
                    got = _from_store(am.Store(_resolve(base, src["path"])), mach, mid, rec)
            except am.AeroMatrixError as e:
                P += e.problems
                break
            if got is not None:
                break
        if got is None:
            est = am.estimate(cv.aeromesh.n, len(s["k_nodes"]))
            got = am.Resolution(mach, None, "missing", {"provider": "missing", "identifier": mid, "record": rec, "estimate": est})
        prep.resolutions[mach] = got
    if P:
        raise RunError(P, {"validation": prep.validation, "ladder": prep.ladder})


def compute_policy(prep: Prepared) -> dict:
    c = prep.run["aero_matrices"]["compute"]
    miss = [r for r in prep.resolutions.values() if r.provider == "missing"]
    wall = sum(r.record["estimate"]["wall_s"] for r in miss)
    return {"missing": [r.mach for r in miss], "estimated_wall_s": wall, "allowed": bool(c["allowed"]),
            "budget_s": float(c["max_estimated_wall_s"]), "within_budget": wall <= float(c["max_estimated_wall_s"]),
            "store": next((s["path"] for s in prep.run["aero_matrices"]["sources"] if s["kind"] == "store"), None)}


def flutter_level(prep: Prepared) -> dict:
    lad = {l["level"]: l for l in prep.ladder}
    unverified = []
    if lad.get(5, {}).get("status") == "available_unverified":
        unverified.append("DLM geometry not verified (acknowledged)")
    if np.any(np.asarray(prep.g) != 0.0):
        unverified.append(f"structural damping g = {_g_json(prep.g)} not exercised in a verified 3-D chain (acknowledged)")
    return {"level": 8, "name": "flutter_executable", "status": "available_unverified" if unverified else "verified",
            "reasons": unverified or ["every numerical dependency is verified for this case"]}


def plan_record(prep: Prepared) -> dict:
    cp = compute_policy(prep)
    mats = []
    for M, r in sorted(prep.resolutions.items()):
        d = {"mach": M, "provider": r.provider, "identifier": r.record.get("identifier")}
        if r.provider == "legacy_cache_operator_equivalent":
            d.update({"path": r.record["path"], "sha256": r.record["sha256"], "equivalence": r.record["equivalence"]})
        elif r.provider == "store":
            d["path"] = r.record["path"]
            if "legacy" in r.record:                     # CP-009 read-only legacy lookup
                d["legacy"] = {"semantic_identifier": r.record["legacy"]["semantic_identifier"],
                               "generator_commit": r.record["legacy"]["generator"]["commit"]}
        else:
            d["estimate"] = r.record["estimate"]
        mats.append(d)
    cv = prep.cv
    return {"run": prep.run["id"], "case": _rel(prep.case_path), "case_status": prep.validation["status"],
            "coupling": {"source": cv.source, "method": cv.method, "level7": next(l["status"] for l in prep.ladder if l["level"] == 7)},
            "retained_modes": prep.retained, "freq_hz": prep.freq_hz.tolist(), "g_struct": _g_json(prep.g), "b_ref_m": prep.b_ref,
            "sweeps": [{"id": s.id, "mach": s.mach, "rho_kg_m3": s.rho, "V": [s.V_start or "auto", s.V_end, s.dV],
                        "matched_point_V_m_s": s.matched_V, "convention": s.convention} for s in prep.sweeps],
            "aero_matrices": mats, "compute": cp, "flutter_executable": flutter_level(prep),
            "stages": ["1 validation: done", "2 preparation: done",
                       f"3 execution: {len(prep.sweeps)} p-k sweep(s)" + (f"; DLM for M {cp['missing']} (estimated "
                                                                         f"{cp['estimated_wall_s']:.0f} s)" if cp["missing"] else "; no DLM")
                       + "; p-k cost not estimated (reported by phase while running)",
                       "4 postprocessing: candidates, stability, eigensolutions, results files"],
            "warnings": prep.warnings}


def plan_text(prep: Prepared) -> str:
    p = prep.plan
    L = [f"run {p['run']}  case {p['case']} ({p['case_status']})", f"coupling: {p['coupling']['source']} [{p['coupling']['method']}; "
         f"level 7 {p['coupling']['level7']}]", f"modes {p['retained_modes']}  g = {p['g_struct']}  b_ref = {p['b_ref_m']} m",
         f"flutter_executable: {p['flutter_executable']['status']} ({'; '.join(p['flutter_executable']['reasons'])})", "sweeps:"]
    for s in p["sweeps"]:
        L.append(f"  {s['id']}: M {s['mach']} rho {s['rho_kg_m3']:.6g} kg/m^3 V {s['V']} ({s['convention']}; matched V "
                 f"{s['matched_point_V_m_s']})")
    L.append("aerodynamic matrices Q_ss(M, k):")
    for m in p["aero_matrices"]:
        if m["provider"] == "missing":
            e = m["estimate"]
            L.append(f"  M {m['mach']}: MISSING -> DLM {e['n_cases']} x AIC n = {e['n_panels']} ({e['wall_s']:.0f} s estimated, "
                     f"AIC {e['aic_bytes'] / 2**20:.1f} MiB); id {m['identifier'][:16]}…")
        else:
            L.append(f"  M {m['mach']}: REUSE {m['provider']} {m.get('path')}" +
                     (f" (operators max rel diff {max(m['equivalence']['operator_max_rel_diff'].values()):.2e})"
                      if "equivalence" in m else "") +
                     (f" (legacy kind-/1 entry, operator-identical writer {m['legacy']['generator_commit'][:7]}; read-only)"
                      if "legacy" in m else ""))
    c = p["compute"]
    L.append(f"computation: allowed {c['allowed']}, budget {c['budget_s']:.0f} s, estimated {c['estimated_wall_s']:.0f} s"
             + ("" if c["within_budget"] or not c["missing"] else "  -> OVER BUDGET: explicit authorisation required"))
    L += ["stages:"] + [f"  {s}" for s in p["stages"]]
    if p["warnings"]:
        L += ["warnings:"] + [f"  {w}" for w in p["warnings"]]
    return "\n".join(L)


def _from_store(store, mach: float, mid: str, rec: dict, legacy: bool = True):
    """Verified store resolution (identifier, record and array checksums re-checked) or None if absent.

    CP-009 (M11.3): the semantic (kind /2) entry is tried first; if absent, the READ-ONLY legacy lookup
    (``Store.load_legacy``) may resolve a kind-/1 entry of a registered, operator-identical committed writer. The
    resolution then reports the legacy entry's own identifier, record and path (the bytes actually used) plus a
    ``legacy`` block naming the semantic identifier and the compatibility rule; nothing is written."""
    r = store.load_with_check(mid, rec)
    if r is not None:
        return am.Resolution(mach, r[0], "store", {"provider": "store", "identifier": mid, "record": rec,
                                                   "path": _rel(store.path(mid)), "generation_check": r[1]})
    if not legacy:
        return None
    lg = store.load_legacy(rec)
    if lg is None:
        return None
    Q, chk, blk = lg
    return am.Resolution(mach, Q, "store", {"provider": "store", "identifier": blk["identifier"], "record": blk["record"],
                                            "path": _rel(Path(blk["path"])), "generation_check": chk,
                                            "legacy": {"semantic_identifier": mid, "semantic_record": rec,
                                                       "generator": blk["generator"],
                                                       "equivalent_entries": blk["equivalent_entries"],
                                                       "qss_sha256": blk["qss_sha256"], "rule": blk["rule"]}})


def ensure_matrices(prep: Prepared, authorize: bool = False) -> None:
    """Compute missing Q_ss if the run allows it and the estimate is within budget (or ``authorize`` is set).

    With a store, the computed matrices are written once and then re-read through the verified store path, so a first
    run and a rerun report the same provider ("store") and record (F1); the computation itself is logged in
    ``prep.computed`` and reported in the run-environment block. Without a store the provider is "computed"."""
    cp = compute_policy(prep)
    if not cp["missing"]:
        return
    if not (cp["allowed"] and (cp["within_budget"] or authorize)):
        raise RunError([_p("AERO_MATRIX_MISSING", "/aero_matrices", f"Q_ss missing for M {cp['missing']} (estimated "
                           f"{cp['estimated_wall_s']:.0f} s; computation allowed {cp['allowed']}, budget {cp['budget_s']:.0f} s); "
                           "authorise explicitly or provide a verified cache")])
    store = None if cp["store"] is None else am.Store(_resolve(prep.run_path.parent, cp["store"]))
    cv = prep.cv
    for M in cp["missing"]:
        r = prep.resolutions[M]
        Q, chk, wall = am.compute(cv.aeromesh, cv.H_j, cv.H_xj, cv.H_l, M, prep.settings["k_nodes"], prep.b_ref,
                                  prep.settings["kernel"], prep.settings["symmetry"], cv.phi_s[:, prep.sel],
                                  prep.settings["steady"])
        prep.computed.append({"mach": M, "identifier": r.record["identifier"], "wall_s": wall})
        if store is not None:
            store.save(r.record["identifier"], r.record["record"], Q, chk)
            prep.resolutions[M] = _from_store(store, M, r.record["identifier"], r.record["record"], legacy=False)
            continue
        rec = dict(r.record, provider="computed", generation_check=chk)
        rec.pop("estimate", None)
        prep.resolutions[M] = am.Resolution(M, Q, "computed", rec)


# -------------------------------------------------------------------------------------------------- execution
def gaf_table(prep: Prepared, mach: float):
    from agard_flutter.coupling.gaf import GAFTable
    Phi = prep.cv.phi_s[:, prep.sel]
    Q = np.einsum("ai,kab,bj->kij", Phi, prep.resolutions[mach].Qss, Phi)
    return GAFTable(mach=float(mach), k=np.asarray(prep.settings["k_nodes"], float), Q=Q, b_ref=prep.b_ref,
                    mode_ids=tuple(prep.retained), meta={"units": "Q [m]", "provider": prep.resolutions[mach].provider})


def execute(prep: Prepared, out_dir: Path | None = None, authorize: bool = False, write: bool = True,
            progress=None) -> list[dict]:
    """Stage 3 + 4 for every sweep. ``progress`` (M17, OI-87; optional callable(dict)): phase events (DLM start / end,
    sweep start, the analysis phases and step counts of flutter3d.analyse); no numerical effect."""
    def emit(**kw):
        if progress is not None:
            progress(kw)
    if compute_policy(prep)["missing"]:
        emit(phase="dlm_start", mach=compute_policy(prep)["missing"])
    t0 = time.perf_counter()
    ensure_matrices(prep, authorize)
    if prep.computed:
        emit(phase="dlm_done", wall_s=time.perf_counter() - t0)
    out = []
    for i_sw, sw in enumerate(prep.sweeps, start=1):
        emit(phase="sweep_start", sweep=sw.id, index=i_sw, of=len(prep.sweeps))
        t0 = time.perf_counter()
        tab = gaf_table(prep, sw.mach)
        s, fa, status, err = analyse_modal(tab, prep.freq_hz, sw.rho, prep.g, prep.settings, (sw.V_start, sw.V_end, sw.dV),
                                           progress=None if progress is None else (lambda d, _id=sw.id: progress(dict(d, sweep=_id))))
        emit(phase="assessment", sweep=sw.id)            # review C F11 (A9): the assessment phase is reported too
        arrays, meta = postprocess(prep, sw, tab, s, fa, status, err, time.perf_counter() - t0)
        emit(phase="sweep_done", sweep=sw.id, outcome=outcome.headline(meta["flutter"]["outcome"]))
        rec = {"sweep": sw.id, "status": status, "arrays": arrays, "meta": meta, "system": s, "analysis": fa, "table": tab}
        if write:
            od = Path(out_dir) if out_dir is not None else _resolve(prep.run_path.parent, prep.run["output"]["dir"])
            rec["files"] = flutterio.write(od, f"{prep.run['id']}__{sw.id}", arrays, meta)
        out.append(rec)
    return out


def _gaf_norms(tab) -> list[dict]:
    Q = np.abs(tab.Q)
    mx = Q.max() if Q.size else 1.0
    return [{"mode_id": int(m), "row_max_rel": float(Q[:, i, :].max() / mx), "col_max_rel": float(Q[:, :, i].max() / mx)}
            for i, m in enumerate(tab.mode_ids)]


ABORTED = ("rejected_k_range", "aborted_k_range", "aborted_error")
G_NOISE = 1e-9                # = flutter3d.analyse G_NOISE (M3b; formulation section 4.5): |g| <= 1e-9 is numerically neutral
UNRESOLVED_LISTED = 100       # listing cap of flutter.assessment.unresolved (a collapsed sweep can bisect 1e5 sub-steps);
                              # the total n_unresolved and the V range are always reported (reporting only, no decision)


def assess_instability(fa, status: str, V_grid: tuple[float, float] | None) -> dict:
    """M11.2 (CP-008 section 5, SR-002 companion; OI-58 / OI-59): the EARLIEST demonstrated instability of a sweep and
    whether the evidence below it is complete. Additive block ``flutter.assessment``; the legacy ``flutter.status``
    enum (frozen schema aerocase-flutter-results-1.0) is unchanged and keeps its meaning (a p-k g = 0 onset found or
    not).

    Evidence, all label-free or exact:
      divergence  first sign change of det(K - q Q(0)) (exact static criterion, stability.divergence_speeds);
      flutter     first p-k g = 0 onset (fa.critical);
      record      first velocity whose stability record is unstable: an oscillatory root with g > G_NOISE (the project's
                  neutrality rule, formulation section 4.5) or the exact static count > 0; a SET of eigenvalues, hence
                  independent of branch labels; it catches an instability already present at V_start or one whose
                  crossing was not bracketed by a label.
    first_instability = the smallest of the three (a record only gives an upper bound: the onset lies between the
    previous record and it).
    Unresolved evidence (each listed with its velocity and reason): oscillatory points not converged; sweep steps the
    bisection AND the joint re-solve left unresolved (pk_sweep.steps, status 'unresolved:'); stability records whose
    real-root count disagrees with the exact static count; unresolved density-continuation steps at V_start.
    Joint steps with AMBIGUOUS_IDENTITY are listed separately: their eigenvalues are converged and distinct (the
    label-free record is valid), only the branch LABELS are conventions there.
    classification:
      aborted                 legacy status rejected / aborted: no stability statement at all;
      inconclusive            unresolved evidence at a velocity <= the first instability (or anywhere, if none): an
                              earlier instability cannot be excluded; never read as stable;
      divergence / flutter    kind of the first instability, the evidence below it complete;
      no_instability_in_sweep no instability and no unresolved evidence in the whole sweep (NOT a stability statement
                              beyond the sweep)."""
    if status in ABORTED or fa is None:
        return {"classification": "aborted", "first_instability": None, "unresolved": [], "n_unresolved": 0,
                "ambiguous_identity_V": [], "note": f"{status}: no stability statement"}
    recs = fa.stability
    cands = []
    if fa.divergence:
        cands.append({"kind": "divergence", "V_m_s": float(fa.divergence[0]), "evidence": "exact static criterion "
                      "det(K - q Q(0)) sign change (Brent-refined)", "upper_bound_only": False})
    if fa.critical is not None:
        cands.append({"kind": "flutter", "V_m_s": float(fa.critical["V"]), "evidence": "p-k g = 0 onset (refined)",
                      "upper_bound_only": False})
    def rec_unstable(i, r):
        """Label-free instability of record i with the project's neutrality rule (formulation section 4.5, flutter3d
        G_NOISE): an oscillatory root counts only with g > G_NOISE (a root with |g| <= 1e-9 is numerically neutral, e.g.
        the inert in-plane mode with g = +1.4e-14), a non-oscillatory one only through the exact static criterion."""
        osc = any(col[i].oscillatory and col[i].g > G_NOISE for col in fa.pk.points)
        return ("flutter" if osc else None), ("divergence" if r.static_unstable > 0 else None)

    first_rec = next((i for i, r in enumerate(recs) if any(rec_unstable(i, r))), None)
    if first_rec is not None:
        r = recs[first_rec]
        fl_, dv_ = rec_unstable(first_rec, r)
        kind = dv_ or fl_                                   # divergence named first when both hold at that record
        mech = [m for m in (dv_, fl_) if m]
        if not any(c["V_m_s"] <= r.V for c in cands):
            cands.append({"kind": kind, "V_m_s": float(r.V), "evidence": "first unstable stability record (label-free "
                          f"root set: {', '.join(mech)})", "upper_bound_only": True,
                          "previous_stable_record_V_m_s": float(recs[first_rec - 1].V) if first_rec > 0 else None})
    # SR-003 (M11.3, OI-59/66): when the certified continuation engaged, the label-free consistent-root CENSUS of every
    # row is evidence in its own right. A root of the census that no column follows (e.g. a column ended at a p-k
    # fold) is never treated as stable: the first complete census row with an oscillatory consistent root of g > G_NOISE
    # (g = 2 Re p / Im p, the neutrality rule above) is an upper-bound flutter candidate, and every INCOMPLETE census row
    # is unresolved evidence. Sweeps resolved by the frozen tracking carry no census (unchanged behaviour).
    census = list(getattr(fa.pk, "census", None) or [])
    cen_unres = []
    first_cen = None
    for i, cs in enumerate(census):
        if not cs.get("complete"):
            cen_unres.append({"V_m_s": float(cs["V"]), "reason": "consistent-root census incomplete (SR-003: "
                              f"{'; '.join(cs.get('reasons') or []) or 'no reason recorded'})"})
            continue
        if first_cen is None and any(im > 0 and 2.0 * re / im > G_NOISE for re, im in (cs.get("roots_p") or [])):
            first_cen = i
    if first_cen is not None:
        Vc = float(census[first_cen]["V"])
        if not any(c["V_m_s"] <= Vc for c in cands):
            cands.append({"kind": "flutter", "V_m_s": Vc, "evidence": "first census row with an unstable consistent root "
                          "(label-free, SR-003 continuation)", "upper_bound_only": True,
                          "previous_stable_record_V_m_s": float(census[first_cen - 1]["V"]) if first_cen > 0 else None})
    first = min(cands, key=lambda c: c["V_m_s"]) if cands else None
    unres = list(cen_unres)
    for col in fa.pk.points:
        for pt in col:
            if pt.oscillatory and not pt.converged:
                unres.append({"V_m_s": float(pt.V), "reason": f"oscillatory point not converged ({pt.method})"})
    amb = []
    for st in getattr(fa.pk, "steps", None) or []:
        if st["status"].startswith("unresolved"):
            unres.append({"V_m_s": float(st["V"]), "reason": f"tracking step unresolved: {st['status']}"})
        elif st["status"] == "joint:AMBIGUOUS_IDENTITY":
            amb.append(float(st["V"]))
    for r in recs:
        if not r.consistent:
            unres.append({"V_m_s": float(r.V), "reason": "real-root count of the k -> 0 problem disagrees with the exact "
                          "static count (candidate set not confirmed)"})
    cu = fa.continuation.get("unresolved") or []
    if cu:                                      # M17 (OI-86/87): aggregated; the full list stays in convergence.continuation
        unres.append({"V_m_s": float(fa.pk.V[0]), "reason": f"density continuation unresolved steps: {len(cu)} in rho/rho_sweep "
                      f"[{min(cu):.6g}, {max(cu):.6g}] at V_start (list in convergence.continuation.unresolved)"})
    ec = (fa.continuation.get("endpoint_census") or {}).get("census")
    if ec is not None and recs:                 # M17 Amendment A-5: endpoint census vs the stability record at V_start
        r0 = recs[0]
        n_real_rec = sum(1 for c in r0.real_classes if c.unstable)
        if ec["static_unstable"] != r0.static_unstable or ec["n_real_unstable"] != n_real_rec:
            unres.append({"V_m_s": float(fa.pk.V[0]), "reason": "real-root count at V_start: the endpoint census of the "
                          f"density continuation (static {ec['static_unstable']}, unstable real {ec['n_real_unstable']}) "
                          f"disagrees with the stability record (static {r0.static_unstable}, unstable real {n_real_rec})"})
    unres.sort(key=lambda d: d["V_m_s"])
    limit = first["V_m_s"] if first is not None else np.inf
    if first is not None and V_grid:            # Codex review B F6: evidence at the first speed always counts (an exact
        limit = max(limit, float(V_grid[0]))    # threshold below the sweep does not certify the start record)
    before = [d for d in unres if d["V_m_s"] <= limit]
    if before:
        cls = "inconclusive"
        note = (f"unresolved evidence at {before[0]['V_m_s']:.6g} m/s ({before[0]['reason']})"
                + (f", below the first demonstrated instability ({first['kind']} at {first['V_m_s']:.6g} m/s)"
                   if first else "") + ": an earlier instability cannot be excluded; NOT a stability statement")
    elif first is not None:
        cls = first["kind"]
        note = f"first instability: {first['kind']} at {first['V_m_s']:.6g} m/s ({first['evidence']})"
        other = [c for c in cands if c is not first]
        if other:
            note += "; later: " + ", ".join(f"{c['kind']} at {c['V_m_s']:.6g} m/s" for c in sorted(other, key=lambda c: c["V_m_s"]))
    else:
        cls = "no_instability_in_sweep"
        note = "no instability and no unresolved evidence inside the sweep; nothing is stated beyond it"
    if amb:
        note += (f"; {len(amb)} joint-tracking step(s) with ambiguous branch identity (eigenvalues valid, labels are "
                 "conventions there)")
    cont = getattr(fa.pk, "continuation", None)
    cont_summary = None
    if cont:                                            # SR-003: say that labels come from the certified continuation
        ev = cont.get("events") or []
        term = sorted({e["column"] for e in ev if e["kind"] in ("FOLD_TERMINATED", "LEFT_DOMAIN")})
        cont_summary = {"engaged_at_V_m_s": float(cont["engaged_at_V"]), "trigger": cont["trigger"],
                        "events": [e["kind"] for e in ev], "columns_ended": term, "spectra": int(cont["evals"]),
                        "work_limit_reached": bool(cont["budget_exhausted"])}
        note += (f"; frozen tracking failed at {cont['engaged_at_V']:.6g} m/s ({cont['trigger']}): sweep recomputed by "
                 f"the certified continuation (SR-003; {len(ev)} event(s)"
                 + (f"; column(s) {term} end at a p-k fold or the k -> 0 domain, their roots stay in the census" if term else "")
                 + ("; WORK LIMIT reached" if cont["budget_exhausted"] else "") + ")")
    from .outcome import reason_code                    # M17 (OI-86): stable reason codes of the unresolved evidence
    return {"classification": cls, "first_instability": first, "instability_candidates": cands, "continuation": cont_summary,
            "reason_codes": sorted({reason_code(d["reason"]) for d in before}) if cls == "inconclusive" else [],
            "unresolved": unres[:UNRESOLVED_LISTED], "n_unresolved": len(unres),
            "unresolved_V_range_m_s": [unres[0]["V_m_s"], unres[-1]["V_m_s"]] if unres else None,
            "unresolved_before_first_instability": len(before),
            "ambiguous_identity_V": amb, "V_grid_m_s": list(V_grid) if V_grid else None, "note": note}


def postprocess(prep: Prepared, sw: Sweep, tab, s, fa, status: str, err: str | None, wall: float) -> tuple[dict, dict]:
    import pk_eigen_export as px
    cv = prep.cv
    arrays = {"mode_id": np.asarray(prep.retained, np.int64), "freq_hz": np.asarray(prep.freq_hz, float),
              "gaf_k": np.asarray(tab.k, float), "gaf_Q": np.asarray(tab.Q)}
    warnings = list(prep.warnings)
    oop = cv.quality.get("out_of_plane_fraction_per_mode")
    inplane = []
    if oop is not None:
        for i, m in zip(prep.sel, prep.retained):
            if oop[i] < 1e-2:
                inplane.append({"mode_id": int(m), "out_of_plane_fraction": float(oop[i])})
    norms = _gaf_norms(tab)
    for d in inplane:
        nd = next(n for n in norms if n["mode_id"] == d["mode_id"])
        d.update({"gaf_row_max_rel": nd["row_max_rel"], "gaf_col_max_rel": nd["col_max_rel"],
                  "note": "in-plane mode: negligible aerodynamic participation is expected (not an error); its root is "
                          "labelled inert when |g| <= 1e-9 throughout"})
    flutter = {"status": status, "error": err, "critical": None, "candidates": [], "divergence_V": [], "stability_inconsistent_V": [],
               "k_method_points": [], "inert_branches": []}
    conv = {"pk_all_converged": None, "continuation": {}, "non_oscillatory": [], "non_converged_points": [], "warnings": [],
            "refinements": None}
    eig = {"counts": {}, "summary": None}
    if fa is not None:
        pk = fa.pk
        pa, summ = px.export_sweep(s, pk, fa.pk_points)
        x = pa["x_raw"].copy()
        x[pa["status"] == 2] = np.nan + 1j * np.nan          # never a mode shape where the point is invalid
        pa["x_raw"] = x
        for k_, v in pa.items():
            arrays[f"pk_{k_}"] = v
        ks = fa.k_sweep
        arrays.update({"km_k": np.asarray(ks.k), "km_V": np.asarray(ks.V), "km_g": np.asarray(ks.g), "km_omega": np.asarray(ks.omega)})
        recs = fa.stability
        arrays.update({"stab_V": np.array([r.V for r in recs]), "stab_unstable": np.array([r.unstable for r in recs]),
                       "stab_consistent": np.array([r.consistent for r in recs]),
                       "stab_static_unstable": np.array([r.static_unstable for r in recs], np.int64),
                       "stab_tracked_class": np.array([[c.value for c in r.tracked] for r in recs]).T,
                       "stab_n_real_unstable": np.array([sum(c.unstable for c in r.real_classes) for r in recs], np.int64)})
        crit = fa.critical
        cand = []
        for i, d in enumerate(fa.pk_points):
            pt = d["point"]
            is_crit = crit is not None and d["V"] == crit["V"] and d["branch"] == crit["branch"]
            rel = ("critical (first onset)" if is_crit else
                   "onset (secondary)" if d["direction"] == "onset" and pt.converged and pt.oscillatory else
                   "recovery (restabilisation)" if d["direction"] == "recovery" and pt.converged and pt.oscillatory else
                   "not physical (unconverged / non-oscillatory)")
            flags = []
            if d["V"] > sw.V_end - sw.dV:
                flags.append("within the last velocity step of the sweep")
            cand.append({"index": i, "branch": int(d["branch"]), "direction": d["direction"], "V": float(d["V"]),
                         "f_hz": float(pt.omega / (2 * np.pi)), "k": float(pt.k), "q_Pa": float(s.q_inf(d["V"])),
                         "converged": bool(pt.converged), "oscillatory": bool(pt.oscillatory), "residual": float(pt.residual),
                         "selection_mac": float(pt.selection_mac), "bracket_V": [float(v) for v in d["bracket_V"]],
                         "participation": [float(v) for v in np.abs(pt.x) ** 2 / np.sum(np.abs(pt.x) ** 2)],
                         "eigenvector": f"pk_crit_x_raw[{i}]", "relevance": rel, "flags": flags})
        # flutter3d marks a branch inert when ALL its oscillatory points have |g| <= 1e-9, which is vacuously true for a
        # branch without any oscillatory point; such a branch is NOT reported as inert (it is non-oscillatory / unresolved)
        osc_any = {r for r, col in enumerate(fa.pk.points) if any(pt.oscillatory for pt in col)}
        raw_inert = [int(r) for r in fa.continuation.get("inert_branches", [])]
        inert = [r for r in raw_inert if r in osc_any]
        vacuous = [r for r in raw_inert if r not in osc_any]
        flutter.update({"candidates": cand, "divergence_V": [float(v) for v in fa.divergence],
                        "stability_inconsistent_V": [float(r.V) for r in recs if not r.consistent],
                        "k_method_points": [{"branch": int(p.branch), "V": float(p.V), "k": float(p.k), "f_hz": float(p.omega / (2 * np.pi)),
                                             "label_not_used": p.direction} for p in fa.k_points],
                        "inert_branches": inert,
                        "inert_flag_without_oscillatory_points": vacuous,
                        "unstable_V": [float(r.V) for r in recs if r.unstable]})
        flutter["assessment"] = assess_instability(fa, status, (float(pk.V[0]), float(pk.V[-1])))
        flutter["outcome"] = outcome.derive(status, flutter["assessment"], [float(pk.V[0]), float(pk.V[-1])])
        if crit is not None:
            km = crit.get("kmethod") or {}
            flutter["critical"] = {"V": float(crit["V"]), "f_hz": float(crit["f_hz"]), "k": float(crit["k"]), "q_Pa": float(crit["q"]),
                                   "branch": int(crit["branch"]), "participation": [float(v) for v in crit["participation"]],
                                   "pk_residual": float(crit["pk_residual"]), "pk_iterations": int(crit["pk_iterations"]),
                                   "selection_mac": float(crit["selection_mac"]), "sigma_ratio": float(crit["sigma_ratio"]),
                                   "bracket_V": [float(v) for v in crit["bracket_V"]],
                                   "kmethod_crosscheck": {k_: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                                          for k_, v in km.items()}}
        nonconv = [{"branch": r, "V": float(pt.V)} for r, col in enumerate(pk.points) for pt in col if pt.oscillatory and not pt.converged]
        conv.update({"pk_all_converged": bool(pk.all_converged()), "continuation": dict(fa.continuation),
                     "non_oscillatory": [[int(r), float(V)] for r, V in pk.non_oscillatory()], "non_converged_points": nonconv,
                     "warnings": list(fa.warnings), "refinements": int(pk.refinements), "V_start_m_s": float(pk.V[0])})
        warnings += [f"analysis: {w}" for w in fa.warnings]
        eig = {"counts": summ["counts"], "summary": summ, "conventions": {
            "x_raw": "displacement block of the companion state as returned by the solver (unit 2-norm); NaN where status == 2",
            "status": "0 valid, 1 uncertain (tracking), 2 invalid (no mode shape: non-oscillatory, unconverged or failed checks)",
            "display_phase": "x_disp = pk_phase_ref_factor * x_raw (largest |x_i|^2 M_ii real positive); relative phases invariant"}}
    else:
        warnings.append(f"analysis not completed: {status}: {err}")
        flutter["assessment"] = assess_instability(None, status, None)
        flutter["outcome"] = outcome.derive(status, flutter["assessment"], None)
    lvl8 = flutter_level(prep)
    scope_state = sw.scope or "unspecified"
    statement = (f"case kind {prep.case['case'].get('kind')!r}, flight-state scope {scope_state!r}, state class "
                 f"{sw.evidence_class}. ")
    if lvl8["status"] == "available_unverified":
        statement += "INTEGRATION DEMONSTRATION: executed with acknowledged unverified dependencies; NOT VALIDATED; no " \
                     "reference flutter speed exists for this case."
    elif scope_state == "extended":
        statement += "Extended comparison condition: not independently validated."
    elif scope_state == "validation":
        statement += "Validation condition of the benchmark (comparison with experiment is a separate step)."
    V = arrays.get("pk_V")
    cr = prep.case
    meta = {
        "generator": GENERATOR,
        "run": {"id": prep.run["id"], "path": _rel(prep.run_path), "sha256": _sha(prep.run_path),
                "acknowledgements": prep.acks},
        "case": {"id": cr["case"]["id"], "path": _rel(prep.case_path), "schema_version": cr["schema_version"],
                 "canonical_sha256": prep.validation["checksum"], "kind": cr["case"].get("kind"),
                 "validation_status": prep.validation["status"]},
        "flight_condition": dict(sw.record, sweep_id=sw.id, state_id=sw.state_id, dV_m_s=sw.dV,
                                 V_grid_m_s=[float(V[0]), float(V[-1])] if V is not None else [sw.V_start, sw.V_end],
                                 units={"V": "m/s", "rho": "kg/m^3", "q": "Pa", "f": "Hz", "k": "-", "b_ref": "m"}),
        "structure": {"mode_id": prep.retained, "freq_hz": prep.freq_hz.tolist(), "modal_mass_kg": [1.0] * len(prep.retained),
                      "normalisation": cv.quality.get("normalisation", {}), "g_struct": _g_json(prep.g),
                      "damping_pk": "viscous equivalent B = g m omega (flutter3d convention); k-method K (1 + i g)",
                      "in_plane_modes": inplane, "interface_field": cv.inputs.get("interface_field")},
        "aerodynamics": {"kernel": prep.settings["kernel"], "symmetry": prep.settings["symmetry"], "steady": prep.settings["steady"],
                         "b_ref_m": prep.b_ref, "k_nodes": prep.settings["k_nodes"], "k_max": prep.settings["k_nodes"][-1],
                         "interpolation": f"{prep.settings['interpolation']} / low-k {prep.settings['low_k']}; no extrapolation",
                         "mach": sw.mach, "aero_matrix": _jsonable(prep.resolutions[sw.mach].record),
                         "gaf_mode_norms": norms, "gaf_units": "Q [m]; f = q_inf Q xi [N] (unit modal mass)",
                         "aero_mesh": cv.inputs.get("aero_mesh"), "n_panels": int(cv.aeromesh.n)},
        "coupling": {"id": cv.id, "source": cv.source, "method": cv.method, "spec": cv.spec,
                     "operator_sha256": {k_: am.array_sha(getattr(cv, k_)) for k_ in ("H_j", "H_xj", "H_l")}},
        "solver": {k_: v for k_, v in prep.settings.items() if k_ != "k_nodes"},
        "flutter": flutter, "convergence": conv, "eigensolutions": eig, "warnings": warnings,
        "capability": prep.ladder + [lvl8], "unsupported_not_modelled": NOT_MODELLED,
        "scope": {"statement": statement, "disclaimer": DISCLAIMER, "state_scope": scope_state},
        "provenance": {"src_tree_sha256": src_tree_sha256(), "tools_aerocase_sha256": tools_sha256(),
                       "case_sha256": _sha(prep.case_path), "inputs": cv.inputs,
                       "run_environment": dict(run_environment(), wall_s=wall,
                                               aero_matrices_computed_this_run=list(prep.computed),
                                               # M17 (OI-87, Amendment A-8 C3): wall time per analysis phase [s]
                                               phase_wall_s=dict(getattr(fa, "timings", None) or {}))},
    }
    return arrays, meta


def _jsonable(o):
    return json.loads(json.dumps(o, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else
                                 (float(v) if isinstance(v, np.floating) else str(v))))
