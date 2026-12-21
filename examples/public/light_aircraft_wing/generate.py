"""Generic light-aircraft cantilever wing: structural model, modes, verification and all Quiver inputs.

Original synthetic example of the Quiver project (Apache-2.0). The physical inputs are in ``params.json`` (class ASM /
REF / DER); the numerical choices of the discretisation are constants of this file: the reduced-frequency table
(K_VALUES), the number of exported modes (N_CSV_MODES), the interface chord points (CHORD_POINTS), the S1 verification
mesh (40 elements) and the 5-point Gauss rule. Nothing here is fitted to a flutter result.

Steps (no aerodynamic matrix and no flutter computation; those are done by ``tools/aerocase/run_flutter.py``):
  1. beam   finite-element bending-torsion beam on the elastic axis (cubic Hermite bending, linear twist, consistent
            mass, 5-point Gauss quadrature), clamped root; modes by the generalised symmetric eigenproblem, so that
            Phi^T M Phi = I (unit modal mass in kg, the project convention)
  2. checks S1 uniform variant against the exact cantilever frequencies; S2 mesh convergence (40 vs 80 vs 160
            elements); S3 modal orthonormality
  3. modes  CSV + ``aerocase-csv-mapping/1`` (translations of six chordwise points, 0 ... 1.0 c, of every beam
            station; chord assumed rigid) -> ``aerocase.importers.import_csv`` -> interface field
  4. aero   planform -> ``aerocase.aeroprep`` (DLM meshes baseline 8 x 16 and r2 16 x 32)
  5. couple plain IPS spline -> ``aerocase.coupling.build``; C1 rigid heave and pitch reproduced by the spline
  6. case   ``aeroelastic-case/1.2`` case and ``aerocase-flutter-run/1`` run files

    python examples/public/light_aircraft_wing/generate.py            (writes the files of this folder)
    python examples/public/light_aircraft_wing/generate.py --check    (recomputes and compares with the stored files)

Sign conventions (docs/mathematical_formulation.md): w positive up (+z); twist phi positive nose-up about +y, so a
chord point at x has the displacement w(x) = w_EA - (x - x_EA) phi; the centre of gravity lies e = x_cg - x_EA aft of
the elastic axis, which gives the coupling mass term -m e.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]

STEM = "lawing"
K_VALUES = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(5)
BETA_L = [1.8751040687119611, 4.6940911329741745, 7.8547574382376126]       # cantilever bending eigenvalues
N_CSV_MODES = 8


# ------------------------------------------------------------------------------------------------ parameters
def load_params() -> dict:
    return json.loads((HERE / "params.json").read_text(encoding="utf-8"))


class Wing:
    """Section properties along the span (SI). ``uniform``/``no_offset`` give the analytic check variant S1."""

    def __init__(self, p: dict, uniform: bool = False, no_offset: bool = False):
        g, s = p["geometry"], p["section_properties_at_root"]
        self.L = g["semispan"]["value"]
        self.cr = g["root_chord"]["value"]
        self.ct = self.cr if uniform else g["tip_chord"]["value"]
        self.f_ea = g["elastic_axis_chord_fraction"]["value"]
        self.f_cg = self.f_ea if no_offset else g["centre_of_gravity_chord_fraction"]["value"]
        self.m_r = s["mass_per_length"]["value"]
        self.rg = s["radius_of_gyration_about_cg_chord_fraction"]["value"]
        self.EI_r = s["bending_stiffness_EI"]["value"]
        self.GJ_r = s["torsional_stiffness_GJ"]["value"]
        self.x_ea = self.f_ea * self.cr                     # straight unswept elastic axis

    def chord(self, y):
        return self.cr + (self.ct - self.cr) * np.asarray(y) / self.L

    def x_le(self, y):
        return self.x_ea - self.f_ea * self.chord(y)

    def props(self, y):
        """m [kg/m], S = m e [kg], I_alpha about the EA [kg m], EI, GJ [N m^2] at span positions y [m]."""
        r = self.chord(y) / self.cr
        c = self.chord(y)
        m = self.m_r * r**2
        e = (self.f_cg - self.f_ea) * c
        I = m * ((self.rg * c) ** 2 + e**2)
        return m, m * e, I, self.EI_r * r**4, self.GJ_r * r**4


# ------------------------------------------------------------------------------------------------ beam finite elements
def assemble(w: Wing, n: int):
    """Global K, M for n elements; dofs per node [w, dw/dy, phi]; the root node is removed (clamped)."""
    nd = 3 * (n + 1)
    K = np.zeros((nd, nd))
    M = np.zeros((nd, nd))
    h = w.L / n
    for el in range(n):
        y0 = el * h
        ke = np.zeros((6, 6))
        me = np.zeros((6, 6))
        for xg, wg in zip(GAUSS_X, GAUSS_W):
            xi = 0.5 * (xg + 1.0)
            wt = 0.5 * wg * h
            y = y0 + xi * h
            m, S, I, EI, GJ = w.props(y)
            # cubic Hermite (w1, w1', w2, w2'), its second derivative, linear twist (phi1, phi2)
            N = np.array([1 - 3 * xi**2 + 2 * xi**3, h * (xi - 2 * xi**2 + xi**3), 3 * xi**2 - 2 * xi**3, h * (-xi**2 + xi**3)])
            B = np.array([-6 + 12 * xi, h * (-4 + 6 * xi), 6 - 12 * xi, h * (-2 + 6 * xi)]) / h**2
            T = np.array([1 - xi, xi])
            dT = np.array([-1.0, 1.0]) / h
            Nw = np.array([N[0], N[1], 0, N[2], N[3], 0])        # element dofs [w1, w1', phi1, w2, w2', phi2]
            Bw = np.array([B[0], B[1], 0, B[2], B[3], 0])
            Np = np.array([0, 0, T[0], 0, 0, T[1]])
            Bp = np.array([0, 0, dT[0], 0, 0, dT[1]])
            ke += wt * (EI * np.outer(Bw, Bw) + GJ * np.outer(Bp, Bp))
            me += wt * (m * np.outer(Nw, Nw) + I * np.outer(Np, Np) - S * (np.outer(Nw, Np) + np.outer(Np, Nw)))
        idx = np.arange(3 * el, 3 * el + 6)
        K[np.ix_(idx, idx)] += ke
        M[np.ix_(idx, idx)] += me
    free = np.arange(3, nd)
    return K[np.ix_(free, free)], M[np.ix_(free, free)]


def modes(w: Wing, n: int, n_modes: int):
    """Frequencies [Hz] and unit-modal-mass mode vectors (full dof vector incl. the clamped root, zeros there)."""
    K, M = assemble(w, n)
    lam, V = eigh(K, M)                                 # V^T M V = I
    lam, V = lam[:n_modes], V[:, :n_modes]
    for j in range(V.shape[1]):                         # deterministic sign: largest entry positive
        if V[np.argmax(np.abs(V[:, j])), j] < 0:
            V[:, j] = -V[:, j]
    full = np.vstack([np.zeros((3, V.shape[1])), V])
    return np.sqrt(lam) / (2 * np.pi), full, K, M, V


def checks(p: dict) -> dict:
    """S1-S3 structural verification of the beam model (no aerodynamics)."""
    out = {}
    # S1: uniform, no centre-of-gravity offset -> exact cantilever bending and torsion frequencies. Consistent-mass
    # elements over-estimate every frequency by their discretisation error: about (beta_n h)^4 / 720 for cubic Hermite
    # bending (beta_n = BETA_L[n] / L) and about (k_n h)^2 / 24 for linear twist (k_n = (2n - 1) pi / 2L). The limit is
    # 1.5 times that estimate and the error must be >= 0 (history of this criterion: README.md, section Verification).
    u = Wing(p, uniform=True, no_offset=True)
    m, _, I, EI, GJ = u.props(0.0)
    n_el = 40
    h = u.L / n_el
    ex = [(b**2 / (2 * np.pi * u.L**2) * np.sqrt(EI / m), "bending", 1.5 * (b / u.L * h) ** 4 / 720) for b in BETA_L]
    for k in (1, 2, 3):
        kn = (2 * k - 1) * np.pi / (2 * u.L)
        ex.append((kn * np.sqrt(GJ / I) / (2 * np.pi), "torsion", 1.5 * (kn * h) ** 2 / 24))
    ex.sort()
    f, *_ = modes(u, n_el, 6)
    rel = [float(a / b[0] - 1) for a, b in zip(f, ex)]
    ok = [0 <= r <= lim for r, (_, _, lim) in zip(rel, ex)]
    out["S1_uniform_vs_exact"] = {"elements": n_el, "f_fe_hz": [float(x) for x in f], "f_exact_hz": [float(e[0]) for e in ex],
                                  "kind": [e[1] for e in ex], "rel_error": rel, "limit": [float(e[2]) for e in ex],
                                  "pass": bool(all(ok))}
    # S2: mesh convergence of the actual (tapered, coupled) model
    w = Wing(p)
    fs = {n: modes(w, n, 6)[0] for n in (40, 80, 160)}
    d1 = [float(a / b - 1) for a, b in zip(fs[40], fs[160])]
    d2 = [float(a / b - 1) for a, b in zip(fs[80], fs[160])]
    out["S2_convergence"] = {"f_hz": {str(n): [float(x) for x in v] for n, v in fs.items()},
                             "rel_40_vs_160": d1, "rel_80_vs_160": d2, "limit_40_vs_160": 1e-3,
                             "pass": bool(max(abs(x) for x in d1[:4]) <= 1e-3)}
    # S3: orthonormality of the stored modes
    f, _, K, M, V = modes(w, p["structural_model"]["elements"], N_CSV_MODES)
    eM = float(np.max(np.abs(V.T @ M @ V - np.eye(V.shape[1]))))
    G = V.T @ K @ V
    eK = float(np.max(np.abs(G - np.diag(np.diag(G)))) / np.max(np.diag(G)))
    d = np.sqrt(np.diag(G))
    eKn = float(np.max(np.abs(G - np.diag(np.diag(G))) / np.outer(d, d)))
    lam = (2 * np.pi * np.asarray(f)) ** 2
    res = float(max(np.linalg.norm(K @ V[:, i] - lam[i] * (M @ V[:, i])) / np.linalg.norm(K @ V[:, i]) for i in range(V.shape[1])))
    out["S3_orthonormality"] = {"max_abs_PhiT_M_Phi_minus_I": eM, "max_offdiag_PhiT_K_Phi_over_max_diag": eK, "limit": 1e-10,
                                "pass": bool(eM <= 1e-10 and eK <= 1e-10),
                                # reported only, no limit (added after Codex review B of M18.0, after the results existed)
                                "reported_max_offdiag_PhiT_K_Phi_over_sqrt_diag_product": eKn,
                                "reported_max_relative_eigenpair_residual": res}
    return out


# ------------------------------------------------------------------------------------------------ files
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path: Path, doc) -> None:
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")


CHORD_POINTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)        # chord fractions of the interface points (0.4 = elastic axis)


def interface_points(w: Wing, n: int):
    """(ids, xyz, constrained, station index) of the CHORD_POINTS of every beam station (rigid chord)."""
    ys = np.linspace(0.0, w.L, n + 1)
    ids, xyz, con, sta = [], [], [], []
    k = len(CHORD_POINTS)
    for i, y in enumerate(ys):
        for j, f in enumerate(CHORD_POINTS):
            ids.append(k * i + j + 1)
            xyz.append((float(w.x_le(y) + f * w.chord(y)), float(y), 0.0))
            con.append(i == 0)
            sta.append(i)
    return ids, np.array(xyz), con, sta


def write_modes(p: dict, out: Path) -> dict:
    w = Wing(p)
    n = p["structural_model"]["elements"]
    f, full, *_ = modes(w, n, N_CSV_MODES)
    ids, xyz, con, sta = interface_points(w, n)
    cols = ["point_id", "x_m", "y_m", "z_m", "constrained"]
    for k in range(N_CSV_MODES):
        cols += [f"m{k + 1}_ux", f"m{k + 1}_uy", f"m{k + 1}_uz"]
    rows = []
    for pid, (x, y, z), c, node in zip(ids, xyz, con, sta):
        r = [str(pid), repr(float(x)), repr(float(y)), repr(float(z)), "true" if c else "false"]
        for k in range(N_CSV_MODES):
            wv, phi = full[3 * node, k], full[3 * node + 2, k]
            r += ["0.0", "0.0", f"{wv - (x - w.x_ea) * phi:.12e}"]
        rows.append(",".join(r))
    desc = "Generic light-aircraft cantilever wing (synthetic, Quiver example): beam FE modes, unit modal mass"
    csv_p = out / f"{STEM}_modes.csv"
    csv_p.write_text("# " + desc + "\n" + ",".join(cols) + "\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    mapping = {
        "schema": "aerocase-csv-mapping/1",
        "dataset": {"id": "light_aircraft_wing_beam_n40", "structural_model_id": "light_aircraft_wing beam FE (generate.py), 40 elements",
                    "description": desc},
        "source": {"path": csv_p.name, "sha256": sha(csv_p)},
        "units": {"length": "m"},
        "columns": {"point_id": "point_id", "x": "x_m", "y": "y_m", "z": "z_m", "constrained": "constrained"},
        "modes": {"ids": list(range(1, N_CSV_MODES + 1)), "translation": {"x": "m{mode}_ux", "y": "m{mode}_uy", "z": "m{mode}_uz"}},
        "frequencies": {"unit": "Hz", "values": [float(x) for x in f]},
        "normalization": {"kind": "generalized_mass", "values": [1.0] * N_CSV_MODES, "unit": "kg",
                          "label": "unit modal mass by construction (scipy.linalg.eigh: Phi^T M Phi = I; check S3)"},
        "sign_convention": "as_provided",
    }
    map_p = out / f"{STEM}.csvmap.json"
    write_json(map_p, mapping)
    return {"freq_hz": [float(x) for x in f], "csv": csv_p, "mapping": map_p}


def geometry_doc(p: dict, n_chord: int, n_span: int, tag: str) -> dict:
    w = Wing(p)
    st = lambda sid, y: {"id": sid, "chord": {"value": float(w.chord(y)), "unit": "m"},
                         "le": {"coordinates": {"value": [float(w.x_le(y)), float(y), 0.0], "unit": "m"}}}
    b_ref = p["aerodynamics"]["b_ref"]["value"]
    return {
        "schema_version": "aerocase-aero-geometry/1.0",
        "id": f"{STEM}_{tag}",
        "title": f"Generic light-aircraft wing, tapered planform, DLM {n_chord} x {n_span}",
        "kind": "synthetic",
        "description": "Planar tapered lifting surface of the synthetic light-aircraft wing example (params.json); geometry only, no thickness or camber.",
        "frames": [{"id": "wing", "origin": {"value": [0.0, 0.0, 0.0], "unit": "m"}, "x_axis": [1.0, 0.0, 0.0],
                    "y_axis": [0.0, 1.0, 0.0], "description": "x aft, y outboard, z up, origin at the root leading edge"}],
        "provenance": {"references": [{"id": "params", "citation": "examples/public/light_aircraft_wing/params.json (synthetic, ASM)",
                                       "locator": "params.json"}],
                       "parameter_classes": {"semispan": "ASM", "chord": "ASM", "b_ref": "DER"},
                       "notes": ["all values are engineering assumptions of this synthetic example"]},
        "aerodynamics": {
            "frame": "wing", "formulation": {"symmetry": "none"},
            "reference": {"semichord_b_ref": {"value": b_ref, "unit": "m"}, "note": "half of the mean geometric chord (DER)"},
            "surfaces": [{"id": "wing", "role": "wing", "kind": "segmented",
                          "stations": [st("root", 0.0), st("tip", w.L)],
                          "segments": [{"id": "s1", "stations": ["root", "tip"], "n_span": n_span, "span_spacing": "uniform"}],
                          "chordwise": {"bands": [{"n": n_chord, "spacing": "uniform"}]}}]}}


def case_doc(p: dict, F, n_chord: int, n_span: int, tag: str, field_name: str) -> dict:
    from aerocase import canonical
    w = Wing(p)
    a = p["air"]
    M = a["mach"]["value"]
    rho = a["density"]["value"]
    b_ref = p["aerodynamics"]["b_ref"]["value"]
    modes_kept = [1, 2, 3, 4]
    freqs = [float(F.freq_hz[list(F.mode_id).index(m)]) for m in modes_kept]
    st = lambda sid, y: {"id": sid, "chord": {"value": float(w.chord(y)), "unit": "m"},
                         "le": {"coordinates": {"value": [float(w.x_le(y)), float(y), 0.0], "unit": "m"}}}
    sid = "sea_level_M0p3"
    area = 0.5 * (w.cr + w.ct) * w.L
    doc = {
        "schema_version": "aeroelastic-case/1.2",
        "case": {"id": f"{STEM}_{tag}", "title": f"Generic light-aircraft wing (synthetic), beam FE modes, DLM {n_chord} x {n_span}",
                 "kind": "synthetic",
                 "description": "Original synthetic example of the Quiver project. A numerical prediction of the stated model; "
                                "no experiment exists, so it is neither validated nor a design statement for any aircraft.",
                 "scope_notes": ["synthetic example (no experimental data)", "planar DLM, no thickness",
                                 "beam model: no chordwise or in-plane flexibility"]},
        "provenance": {"references": [{"id": "params", "citation": "examples/public/light_aircraft_wing/params.json", "locator": "params.json"}],
                       "inputs": [{"id": "modes", "path": f"model/{field_name}", "sha256": sha(HERE / "model" / field_name),
                                   "role": "interface field of the beam finite-element model (generate.py)", "class": "DER",
                                   "reference": "params"}],
                       "generated_by": {"tool": "examples/public/light_aircraft_wing/generate.py"},
                       "software": {"solver_package": "Quiver generic flutter driver", "solver_revision": "src/ of this repository"}},
        "frames": [{"id": "aero", "origin": {"value": [0.0, 0.0, 0.0], "unit": "m"}, "x_axis": [1.0, 0.0, 0.0], "y_axis": [0.0, 1.0, 0.0],
                    "description": "x aft, y outboard, z up, origin root leading edge"},
                   {"id": "struct", "parent": "aero", "origin": {"value": [0.0, 0.0, 0.0], "unit": "m"}, "x_axis": [1.0, 0.0, 0.0],
                    "y_axis": [0.0, 1.0, 0.0], "description": "structural frame = aerodynamic frame"}],
        "structure": {"frame": "struct",
                      "modal_dataset": {"input": "modes", "format": "aerocase-interface-field/1",
                                        "units": {"length": "m", "mass": "kg", "rotation": "rad"},
                                        "rotation_representation": "surface_slopes", "point_count": int(len(F.xyz)), "point_id_name": "station point id"},
                      "modes": {"retained": modes_kept, "frequencies": {"value": freqs, "unit": "Hz"}, "frequency_class": "DER",
                                "normalization": {"convention": "unit_modal_mass", "modal_mass": {"value": 1.0, "unit": "kg"},
                                                  "check": "dataset_metadata"},
                                "sign_convention": {"rule": "as_provided", "note": "largest entry of each mode vector positive"}},
                      "damping": {"model": "hysteretic_uniform", "g": p["damping"]["structural_g"]["value"]}, "preload": {"included": False},
                      "boundary_conditions": {"description": "clamped root (station 0: w = dw/dy = twist = 0)",
                                              "constrained_point_ids": [int(i) for i, k in zip(F.point_id, F.constrained) if k]}},
        "aerodynamics": {"frame": "aero",
                         "formulation": {"method": "dlm", "kernel": "quartic", "steady_part": "vlm", "symmetry": "symmetric"},
                         "reference": {"semichord_b_ref": {"value": b_ref, "unit": "m"}, "chord_ref": {"value": 2 * b_ref, "unit": "m"},
                                       "semispan_ref": {"value": w.L, "unit": "m"}, "area_ref": {"value": area, "unit": "m^2"},
                                       "note": "b_ref = half of the mean geometric chord (DER)"},
                         "surfaces": [{"id": "wing", "kind": "segmented", "role": "wing",
                                       "reference_surface": {"definition": "planform", "note": "planar mean surface z = 0"},
                                       "chordwise": {"bands": [{"n": n_chord, "spacing": "uniform"}]},
                                       "stations": [st("root", 0.0), st("tip", w.L)],
                                       "segments": [{"id": "s1", "stations": ["root", "tip"], "n_span": n_span, "span_spacing": "uniform"}]}],
                         "mach_numbers": [M],
                         "reduced_frequencies": {"definition": "k = omega * b_ref / V", "values": K_VALUES,
                                                 "interpolation": {"method": "pchip", "low_k": "none", "extrapolation": "forbidden"}}},
        "coupling": {"method": "ips", "load_transfer": "transpose_of_displacement_spline", "excluded_points": "constrained",
                     "edge_augmentation": {"enabled": False},
                     "quality_control": {"max_interface_to_surface_distance": {"value": 1e-06, "unit": "m"},
                                         "rigid_body_reproduction_tolerance": 1e-08}},
        "flight_conditions": {"gas": {"gamma": 1.4, "gas_constant": {"value": 287.05, "unit": "J/(kg*K)"}},
                              "states": [{"id": sid, "mach": M, "density": {"value": rho, "unit": "kg/m^3"},
                                          "speed_of_sound": {"value": a["speed_of_sound"]["value"], "unit": "m/s"}, "class": "ASM",
                                          "source": "ISA sea level; Mach fixed for the sweep (params.json)", "scope": "test"}],
                              "sweeps": [{"id": "vg_M0p3", "state": sid, "convention": "fixed_mach_density_velocity_sweep",
                                          "velocity": {"start": "auto", "end": {"value": 250.0, "unit": "m/s"}, "step": {"value": 1.0, "unit": "m/s"}},
                                          "acknowledge_mach_velocity_decoupling": True,
                                          "note": "V-g sweep at fixed Mach 0.3 and sea-level density"}]},
        "flutter": {"method": "pk", "cross_checks": ["k_method"],
                    "pk": {"tol_abs_k": 1e-12, "tol_rel_k": 1e-11, "max_iter": 200, "oscillatory_tol": 1e-09},
                    "tracking": {"initialisation": "density_continuation", "continuation_steps": 20, "mac_min": 0.9, "max_refine": 10,
                                 "label_order": "ascending_in_vacuo_frequency", "v_start_margin": 1.15},
                    "crossings": {"inert_g_noise": 1e-09, "refinement": "brent"},
                    "k_method": {"k_min": 0.01, "n_k": 400},
                    "stability": {"time_dependence": "exp(+i omega t)", "damping_definition": "g = 2 Re(p) / Im(p)"}},
        "output": {"results": ["flutter_points", "vg_vf_curves"], "formats": ["json", "csv"]},
        "annotations": {"/structure": {"status": "generic_import", "source": "beam FE of this example (params.json)"},
                        "/aerodynamics": {"status": "new_schema_metadata", "source": "planar DLM discretisation and k grid (params.json)"},
                        "/flight_conditions": {"status": "new_schema_metadata", "source": "ISA sea level; Mach ASM"}},
    }
    doc["integrity"] = {"canonical_sha256": canonical.case_checksum(doc)}
    return doc


def build(p: dict, out: Path) -> dict:
    """Write every input file under ``out`` (the example folder) and return the summary."""
    from aerocase import adapter, aeroprep, coupling, importers, interface, meshio
    (out / "model").mkdir(parents=True, exist_ok=True)
    (out / "aero").mkdir(exist_ok=True)
    (out / "runs").mkdir(exist_ok=True)
    w = Wing(p)
    r = write_modes(p, out / "model")
    ds = importers.import_csv(json.loads(r["mapping"].read_text(encoding="utf-8")), out / "model")
    F = interface.extract(ds, {"all": True}, slopes=None)
    field_name = f"{STEM}.interface.npz"
    (out / "model" / field_name).write_bytes(interface.field_bytes(F))
    ready = {m: adapter.coupling_readiness(F, m) for m in ("ips",)}
    summary = {"schema": "quiver-example-summary/1", "example": "light_aircraft_wing",
               "modal_import": {"importer": "aerocase.importers.import_csv", "n_points": int(len(F.xyz)),
                                "freq_hz": [float(x) for x in ds.freq_hz],
                                "normalization": ds.meta["normalization"].get("source"),
                                "production_eligible": ds.meta["normalization"].get("production_eligible")},
               "readiness_ips": ready["ips"].get("level") if isinstance(ready["ips"], dict) else ready["ips"],
               "meshes": {}}
    for tag, (nc, ns) in ((t, v) for t, v in p["aerodynamics"]["meshes"].items() if t != "note"):
        gpath = out / "aero" / f"{STEM}_{tag}.geometry.json"
        write_json(gpath, geometry_doc(p, nc, ns, tag))
        exp = aeroprep.export(aeroprep.run(gpath), out / "aero")
        for name in list(exp):                         # keep the mesh and its summary; the HTML preview is not stored
            if name.endswith(".preview.html"):
                (out / "aero" / name).unlink(missing_ok=True)
        mesh_name = next(n for n in exp if n.endswith(".aeromesh.npz"))
        spec = {"schema": "aerocase-coupling-spec/1", "id": f"{STEM}_{tag}_ips",
                "description": f"light-aircraft wing beam stations (six chordwise points each) on the DLM {nc} x {ns} mesh; plain IPS",
                "interface_field": f"../model/{field_name}", "aero_mesh": mesh_name,
                "transform": {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "translation_m": [0.0, 0.0, 0.0]},
                "method": "ips", "load_model": "quarter_chord_point"}
        spath = out / "aero" / f"{STEM}_{tag}_ips.coupling.json"
        write_json(spath, spec)
        cp = coupling.build(spec, out / "aero")
        # C1: an interpolation containing the linear polynomials reproduces rigid heave and pitch exactly
        pts = np.asarray(cp.aeromesh.point_j)
        rb = {"heave": float(np.max(np.abs(cp.H_j @ np.ones(len(F.xyz)) - 1.0))),
              "pitch_about_ea": float(np.max(np.abs(cp.H_j @ (-(F.xyz[:, 0] - w.x_ea)) + (pts[:, 0] - w.x_ea))))}
        a, mmeta = meshio.read(out / "aero" / mesh_name)
        am = meshio.to_panelmesh(a, mmeta).to_aeromesh(label=tag)
        area = float(np.sum(am.area)) if hasattr(am, "area") else None
        cdoc = case_doc(p, F, nc, ns, tag, field_name)
        write_json(out / f"{STEM}_{tag}.case.json", cdoc)
        run = {"schema": "aerocase-flutter-run/1", "id": f"{STEM}_{tag}",
               "description": f"Generic light-aircraft wing (synthetic example), DLM {nc} x {ns}, quartic kernel, plain IPS. "
                              "Numerical prediction of the stated model; not validated (no experiment exists).",
               "case": f"../{STEM}_{tag}.case.json", "coupling": f"../aero/{spath.name}", "sweeps": ["vg_M0p3"],
               "aero_matrices": {"sources": [{"kind": "store", "path": "../../../../work/examples/light_aircraft_wing/aero_matrices"}],
                                 "compute": {"allowed": True, "max_estimated_wall_s": 600}},
               "acknowledgements": {"unverified_dlm_geometry": True, "structural_damping": False,
                                    "reason": "synthetic example: the DLM of this tapered planform is available but not verified "
                                              "against an independent reference; results are labelled accordingly"},
               "output": {"dir": f"../../../../work/examples/light_aircraft_wing/{tag}"}}
        write_json(out / "runs" / f"{STEM}_{tag}.run.json", run)
        summary["meshes"][tag] = {"boxes": [nc, ns], "mesh": f"aero/{mesh_name}", "panel_area_m2": area,
                                  "planform_area_m2": 0.5 * (w.cr + w.ct) * w.L,
                                  "coupling_ladder": cp.ladder, "rigid_body_reproduction_max_abs": rb,
                                  "C1_pass": bool(max(rb.values()) <= 1e-8)}
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="recompute in a temporary folder and compare with the stored files")
    a = ap.parse_args(argv)
    p = load_params()
    st = checks(p)
    if a.check:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            (t / "params.json").write_bytes((HERE / "params.json").read_bytes())
            summary = build(p, t)
            stored = json.loads((HERE / "structural_results.json").read_text(encoding="utf-8"))
            ok = compare_modes(HERE / "model" / f"{STEM}_modes.csv", t / "model" / f"{STEM}_modes.csv")
            fr = np.allclose(stored["modes_hz"], json.loads((t / "model" / f"{STEM}.csvmap.json").read_text())["frequencies"]["values"],
                             rtol=1e-10, atol=0)
            differ = compare_inputs(t)
            c1 = {tag: bool(m["C1_pass"]) for tag, m in summary["meshes"].items()}
            res = {"modes_csv_match": ok, "frequencies_match": bool(fr), "checks_pass": all(v["pass"] for v in st.values()),
                   "all_inputs_match": not differ, "differing_inputs": differ, "C1_fresh_pass": c1}
            print(json.dumps(res, indent=1))
            return 0 if ok and fr and res["checks_pass"] and not differ and all(c1.values()) else 1
    summary = build(p, HERE)
    res = {"schema": "quiver-example-structural-results/1", "example": "light_aircraft_wing",
           "modes_hz": summary["modal_import"]["freq_hz"], "checks": st,
           "integration": summary}
    write_json(HERE / "structural_results.json", res)
    print(json.dumps({"modes_hz": [round(x, 4) for x in res["modes_hz"]],
                      "checks": {k: v["pass"] for k, v in st.items()},
                      "C1": {t: m["C1_pass"] for t, m in summary["meshes"].items()}}, indent=1))
    return 0 if all(v["pass"] for v in st.values()) and all(m["C1_pass"] for m in summary["meshes"].values()) else 1


def compare_modes(a: Path, b: Path, rtol: float = 1e-8) -> bool:
    """Stored vs recomputed mode CSV: same layout, values equal to rtol of each mode's largest amplitude."""
    la, lb = a.read_text(encoding="utf-8").splitlines(), b.read_text(encoding="utf-8").splitlines()
    if len(la) != len(lb) or la[:2] != lb[:2]:
        return False
    A = np.array([[float(v) for v in r.split(",")[5:]] for r in la[2:]])
    B = np.array([[float(v) for v in r.split(",")[5:]] for r in lb[2:]])
    head = [r.split(",")[:5] for r in la[2:]] == [r.split(",")[:5] for r in lb[2:]]
    scale = np.max(np.abs(A), axis=0)
    scale[scale == 0] = 1.0
    return bool(head and np.all(np.abs(A - B) <= rtol * scale))


#: the only recorded difference between a build in place and a build in a temporary folder: the geometry path that
#: aeroprep stores is relative to the repository in place and a bare file name outside it (same geometry SHA-256).
_SOURCE_LINE = re.compile(r"^(\* Source: `)[^`]*?([^/`]+`)", re.M)


def _same(a, b, rtol: float = 1e-8) -> bool:
    """JSON-like values equal; floats to rtol (eigen-solver round-off on another platform), the source path by name."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_same(Path(a[k]).name, Path(b[k]).name) if k == "path" and isinstance(a[k], str) else _same(a[k], b[k], rtol)
                   for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y, rtol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= rtol * max(abs(a), abs(b), 1e-300)
    return a == b


def _same_npz(a: Path, b: Path, rtol: float = 1e-8) -> bool:
    with np.load(a, allow_pickle=False) as A, np.load(b, allow_pickle=False) as B:
        if sorted(A.files) != sorted(B.files):
            return False
        for k in A.files:
            x, y = A[k], B[k]
            if x.dtype.kind in "US":
                try:
                    if not _same(json.loads(str(x)), json.loads(str(y)), rtol):
                        return False
                except ValueError:
                    if not np.array_equal(x, y):
                        return False
            elif x.dtype.kind in "fc":
                scale = max(float(np.max(np.abs(x))) if x.size else 0.0, 1e-300)
                if x.shape != y.shape or not np.all(np.abs(x - y) <= rtol * scale):
                    return False
            elif not np.array_equal(x, y):
                return False
    return True


def compare_inputs(t: Path) -> list[str]:
    """Every input file written by build() into ``t`` against the stored file of the same name (and no stored input
    missing). Returns the differing paths. Numerical arrays and floats to rtol 1e-8 (platform round-off); the geometry
    source path by file name only (see _SOURCE_LINE); everything else exactly."""
    produced = sorted(p.relative_to(t).as_posix() for p in t.rglob("*") if p.is_file() and p.name != "params.json")
    stored = sorted(p.relative_to(HERE).as_posix() for d in ("model", "aero", "runs") for p in (HERE / d).rglob("*") if p.is_file())
    stored += sorted(p.name for p in HERE.glob("*.case.json"))
    differ = [f"missing in rebuild: {s}" for s in stored if s not in produced]
    for rel in produced:
        a, b = HERE / rel, t / rel
        if not a.exists():
            differ.append(f"not stored: {rel}")
        elif rel.endswith(".npz"):
            same = _same_npz(a, b)
        elif rel.endswith(".json"):
            same = _same(json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8")))
        elif rel.endswith("_modes.csv"):
            same = compare_modes(a, b)
        elif rel.endswith(".md"):
            norm = lambda s: _SOURCE_LINE.sub(r"\1\2", s)                       # noqa: E731
            same = norm(a.read_text(encoding="utf-8")) == norm(b.read_text(encoding="utf-8"))
        else:
            same = a.read_bytes() == b.read_bytes()
        if a.exists() and not same:
            differ.append(rel)
    return differ


if __name__ == "__main__":
    sys.exit(main())
