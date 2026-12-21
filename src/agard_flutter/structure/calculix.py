"""CalculiX 2.22 input writer, runner and result readers for the M3 modal models (SI units: m, kg, s, Pa).

* Input: *NODE, *ELEMENT (S8R / C3D20R), *MATERIAL (*ELASTIC, TYPE=ENGINEERING CONSTANTS; *DENSITY),
  *ORIENTATION (rectangular; axis 1 = grain), *SHELL SECTION with *NODAL THICKNESS or *SOLID SECTION, *BOUNDARY,
  optional one-node springs (SPRING1) to ground, *STEP *FREQUENCY (mass-normalised eigenvectors, phi^T M phi = 1 kg),
  *NODE FILE U. A second, optional *STATIC step with gravity gives the total mass from the reaction force (independent check).
* Runner: the solver is selected by agard_flutter.solver_discovery.find_ccx (M8.3, CP-001 / SR-001): explicit ``exe``
  argument, then AGARD_CCX, then the Git-ignored <project>/local_config.json, then PATH; otherwise an error. No machine-
  specific default location. The recorded build is CalculiX 2.22 from the PrePoMax 3.0.0 bundle (ccx_dynamic.exe,
  docs/provenance/calculix_executable.md). The version string, selection source and SHA-256 can be recorded
  (ccx_provenance).
* Readers: eigenvalues and frequencies from the .dat table; nodal displacement fields per mode from the ASCII .frd.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..solver_discovery import Selection, file_sha256, find_ccx
from .geometry import Mesh, grain_vectors
from .materials import Orthotropic

G_STD = 9.80665


def ccx_selection(exe: str | os.PathLike | None = None) -> Selection:
    """Selected executable and its source (solver_discovery.find_ccx). Raises FileNotFoundError / ValueError."""
    return find_ccx(exe)


def ccx_exe(exe: str | os.PathLike | None = None) -> Path:
    """Absolute path of the selected CalculiX executable (no fall-through if a configured source is invalid)."""
    return find_ccx(exe).path


def ccx_version(exe: str | os.PathLike | None = None) -> str:
    out = subprocess.run([str(ccx_exe(exe)), "-v"], capture_output=True, text=True)
    m = re.search(r"Version\s+([\d.]+)", out.stdout + out.stderr)
    return m.group(1) if m else "unknown"


def ccx_provenance(exe: str | os.PathLike | None = None) -> dict:
    """Audit record of the selected executable: path, selection source, SHA-256, size [bytes] and version string."""
    sel = find_ccx(exe)
    return {**sel.as_dict(), "sha256": file_sha256(sel.path), "bytes": sel.path.stat().st_size,
            "version": ccx_version(sel.path)}


@dataclass
class Springs:
    """One-node springs to ground (SPRING1) on ``nodes`` in translational DOFs ``dofs`` with stiffness k [N/m] each."""

    nodes: np.ndarray
    dofs: tuple[int, ...]
    k: float


def write_input(path: Path, mesh: Mesh, mat: Orthotropic, rho: float, grain_deg: float, root: str | None = "partial",
                n_modes: int = 10, springs: Springs | None = None, gravity_check: bool | None = None,
                fix_dofs: tuple[int, ...] | None = None) -> Path:
    """Write <path>.inp. root: key of mesh.root_nodes to fix (None = no fixed nodes, e.g. springs only).
    fix_dofs default: 1-6 for shells (translations and rotations of the shell nodes), 1-3 for solids."""
    path = Path(path).with_suffix(".inp")
    path.parent.mkdir(parents=True, exist_ok=True)
    e1, e2 = grain_vectors(grain_deg)
    L = [f"** AGARD 445.6 M3 modal model: {mesh.kind}, {mesh.meta}", "** units: m, kg, s, N, Pa", "*NODE, NSET=NALL"]
    L += [f"{i}, {x:.10e}, {y:.10e}, {z:.10e}" for i, (x, y, z) in zip(mesh.node_ids, mesh.nodes)]
    L.append(f"*ELEMENT, TYPE={mesh.kind}, ELSET=EALL")
    for k, e in enumerate(mesh.elements, start=1):
        ids = [str(int(v)) for v in e]
        if len(ids) > 15:
            L.append(f"{k}, " + ", ".join(ids[:15]) + ",")
            L.append(", ".join(ids[15:]))
        else:
            L.append(f"{k}, " + ", ".join(ids))
    for name, ids in mesh.root_nodes.items():
        L.append(f"*NSET, NSET=ROOT_{name.upper()}")
        L += [", ".join(str(int(v)) for v in ids[i:i + 12]) for i in range(0, len(ids), 12)]
    L.append("*NSET, NSET=JOINTS")
    L += [", ".join(str(int(v)) for v in mesh.joint_nodes[i:i + 12]) for i in range(0, len(mesh.joint_nodes), 12)]
    ela = ["*ELASTIC, TYPE=ENGINEERING CONSTANTS",
           f"{mat.E1:.8e}, {mat.E2:.8e}, {mat.E3:.8e}, {mat.nu12:.6f}, {mat.nu13:.6f}, {mat.nu23:.6f}, {mat.G12:.8e}, {mat.G13:.8e},",
           f"{mat.G23:.8e}, 0."]
    groups = None
    if np.ndim(rho) > 0:
        # per-element density (M3b mass-redistribution studies): one material per distinct density value
        rv = np.asarray(rho, float)
        vals, inv = np.unique(np.round(rv, 10), return_inverse=True)
        groups = [(v, np.where(inv == g)[0] + 1) for g, v in enumerate(vals)]
        for g, (v, ids) in enumerate(groups):
            L += [f"*ELSET, ELSET=ED{g}"] + [", ".join(str(int(i)) for i in ids[q:q + 16]) for q in range(0, len(ids), 16)]
            L += [f"*MATERIAL, NAME=WOOD{g}"] + ela + ["*DENSITY", f"{v:.8e}"]
    else:
        L += ["*MATERIAL, NAME=WOOD"] + ela + ["*DENSITY", f"{rho:.8e}"]
    L += [
          "*ORIENTATION, NAME=GRAIN, SYSTEM=RECTANGULAR",
          ", ".join(f"{v:.12f}" for v in (*e1, *e2))]
    if mesh.kind in ("S8R", "S4", "S4R") and mesh.meta.get("element_thickness") is not None:
        # element-constant thickness (EAL-style property per element): one section per element
        for k, t in enumerate(mesh.meta["element_thickness"], start=1):
            L += [f"*ELSET, ELSET=E{k}", f"{k}", f"*SHELL SECTION, ELSET=E{k}, MATERIAL=WOOD, ORIENTATION=GRAIN", f"{t:.10e}"]
        fix = fix_dofs or (1, 6)
    elif mesh.kind in ("S8R", "S4", "S4R"):
        L += ["*SHELL SECTION, ELSET=EALL, MATERIAL=WOOD, ORIENTATION=GRAIN, NODAL THICKNESS", "1.e-3", "*NODAL THICKNESS"]
        L += [f"{i}, {t:.10e}" for i, t in zip(mesh.node_ids, mesh.thickness)]
        fix = fix_dofs or (1, 6)
    elif groups is not None and mesh.kind == "C3D20R":
        for g, _ in enumerate(groups):
            L += [f"*SOLID SECTION, ELSET=ED{g}, MATERIAL=WOOD{g}, ORIENTATION=GRAIN"]
        fix = fix_dofs or (1, 3)
    else:
        L += ["*SOLID SECTION, ELSET=EALL, MATERIAL=WOOD, ORIENTATION=GRAIN"]
        fix = fix_dofs or (1, 3)
    if springs is not None:
        eid = len(mesh.elements)
        for dof in springs.dofs:
            L += [f"*ELEMENT, TYPE=SPRING1, ELSET=SPR{dof}"]
            for n in springs.nodes:
                eid += 1
                L.append(f"{eid}, {int(n)}")
            L += [f"*SPRING, ELSET=SPR{dof}", f"{dof}", f"{springs.k:.8e}"]
    if root is not None:
        L += ["*BOUNDARY", f"ROOT_{root.upper()}, {fix[0]}, {fix[1]}"]
    nf = "*NODE FILE, OUTPUT=2D" if mesh.kind.startswith("S") else "*NODE FILE"
    L += ["*STEP", "*FREQUENCY, SOLVER=PARDISO", f"{n_modes}", nf, "U", "*END STEP"]
    if gravity_check is None:
        # shells: CalculiX reports reactions on internally expanded nodes, not on the shell nodes -> mass is checked
        # with fe_mass instead; solids: gravity reaction = total mass (independent check)
        gravity_check = not mesh.kind.startswith("S") and root is not None
    if gravity_check:
        L += ["*STEP", "*STATIC, SOLVER=PARDISO", "*DLOAD", "EALL, GRAV, 9.80665, 0., 0., -1.",
              f"*NODE PRINT, NSET=ROOT_{root.upper()}, TOTALS=ONLY", "RF", "*END STEP"]
    path.write_text("\n".join(L) + "\n", encoding="ascii")
    return path


def run(inp: Path, threads: int = 4, timeout: int = 3600, exe: str | os.PathLike | None = None) -> dict:
    """Run CalculiX on <inp> in its directory. Returns timing and the solver log tail; raises on failure.
    ``exe``: optional explicit executable (else the discovery order of ccx_exe)."""
    inp = Path(inp)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), CCX_NPROC_EQUATION_SOLVER=str(threads))
    t0 = time.perf_counter()
    p = subprocess.run([str(ccx_exe(exe)), "-i", inp.stem], cwd=inp.parent, capture_output=True, text=True,
                       timeout=timeout, env=env)
    dt = time.perf_counter() - t0
    log = p.stdout + p.stderr
    (inp.parent / f"{inp.stem}.log").write_text(log, encoding="utf-8", errors="replace")
    if "*ERROR" in log or not (inp.parent / f"{inp.stem}.frd").exists():
        raise RuntimeError(f"CalculiX failed for {inp}:\n{log[-3000:]}")
    return {"wall_s": dt, "returncode": p.returncode, "warnings": [l for l in log.splitlines() if "WARNING" in l][:20]}


def read_dat(dat: Path) -> dict:
    """Eigenvalues (omega^2 [1/s^2]), frequencies [Hz] and the gravity-step total reaction force [N] from a .dat."""
    txt = Path(dat).read_text(errors="replace")
    blk = txt.split("E I G E N V A L U E   O U T P U T")[1]
    rows = []
    for line in blk.splitlines():
        f = line.split()
        if len(f) == 5 and f[0].isdigit():
            rows.append([float(v) for v in f])
        elif rows and not line.strip():
            if len(rows) >= 1 and len(line) == 0 and len(rows) > 0:
                pass
        if rows and line.strip().startswith("P A R T"):
            break
    rows = np.array(rows)
    out = {"mode": rows[:, 0].astype(int), "eigenvalue": rows[:, 1], "freq_hz": rows[:, 3]}

    def table(title):
        if title not in txt:
            return None
        part = txt.split(title)[1]
        vals = []
        for line in part.splitlines()[3:]:
            f = line.split()
            if len(f) == 7 and (f[0].isdigit() or f[0] == "TOTAL"):
                vals.append([float(v) for v in f[1:]])
            elif vals and not line.strip():
                break
        return np.array(vals)
    pf = table("P A R T I C I P A T I O N   F A C T O R S")
    em = table("E F F E C T I V E   M O D A L   M A S S")
    if pf is not None and em is not None:
        out["participation"] = pf[: len(rows)]
        out["effective_mass"] = em[: len(rows)]
        # effective mass = participation^2 / (phi^T M phi): unit modal mass check from CalculiX's own output
        with np.errstate(divide="ignore", invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            out["modal_mass_from_dat"] = np.nanmax(np.where(em[: len(rows), :3] > 1e-12,
                                                            pf[: len(rows), :3] ** 2 / em[: len(rows), :3], np.nan), axis=1)
    tot = re.search(r"T O T A L   E F F E C T I V E   M A S S.*?\n\s*\n.*?\n\s*\n\s*([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)",
                    txt, re.S)
    if tot:
        out["total_effective_mass_xyz"] = [float(tot.group(i)) for i in (1, 2, 3)]
    m = re.search(r"total force \(fx,fy,fz\) for set ROOT_\w+ and time\s+[\d.E+-]+\s*\n\s*([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)", txt)
    if m:
        out["reaction_total_N"] = [float(m.group(i)) for i in (1, 2, 3)]
        out["mass_from_reaction_kg"] = float(m.group(3)) / G_STD     # reaction of the fixed set = weight (+z)
    return out


def read_frd_modes(frd: Path) -> dict:
    """Node coordinates and per-mode displacement fields (u, v, w) from an ASCII .frd (large or short format)."""
    lines = Path(frd).read_text(errors="replace").splitlines()
    coords = {}
    modes = []
    i = 0
    while i < len(lines):
        L = lines[i]
        if L.startswith("    2C"):
            i += 1
            while not lines[i].startswith(" -3"):
                s = lines[i]
                nid = int(s[3:13])
                coords[nid] = (float(s[13:25]), float(s[25:37]), float(s[37:49]))
                i += 1
        elif L.startswith("    1PSTEP"):
            pass
        elif L.startswith("  100CL") and "MODAL" in L:
            val = float(L[12:24])
            j = i + 1
            name = lines[j][5:13].strip()
            while j < len(lines) and not lines[j].startswith(" -1") and not lines[j].startswith(" -3"):
                j += 1
            disp = {}
            while j < len(lines) and not lines[j].startswith(" -3"):
                s = lines[j]
                if s.startswith(" -1"):
                    disp[int(s[3:13])] = (float(s[13:25]), float(s[25:37]), float(s[37:49]))
                j += 1
            if name == "DISP":
                modes.append({"value": val, "disp": disp})
            i = j
        i += 1
    # shells: the node block also lists the internally expanded 3-D nodes, which carry no 2-D results
    ids = np.array(sorted(n for n in coords if modes and n in modes[0]["disp"]))
    U = np.array([[m["disp"][n] for n in ids] for m in modes])        # (n_modes, n_nodes, 3)
    return {"node_ids": ids, "coords": np.array([coords[n] for n in ids]), "U": U,
            "values": np.array([m["value"] for m in modes])}
