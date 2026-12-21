"""Writers for CalculiX-2.22-layout .inp / .frd / .dat files (M9.2; docs/modal_import.md §9).

Used ONLY to create synthetic and analytic test fixtures (no solver is run): the record layout reproduces the ASCII
output of ccx 2.22 inspected in the M9.2 audit (fem/visualization/*.frd, *.dat):
  .frd  "1U" header, node block "2C" (I10 ids, E12.5), element block "3C", per mode the "1P" step parameters
        (STEP, GM = generalised mass, GK = generalised stiffness, MODE), the "100CL" header (frequency in Hz, 10
        significant digits), the DISP field (D1-D3 + computed ALL); he20 written in FRD node order.
  .dat  eigenvalue table (E14.7), optional participation-factor / effective-modal-mass tables.
  .inp  *NODE, *ELEMENT (continuation after 16 entries), *NSET, *MATERIAL/*DENSITY, sections, *BOUNDARY.
A file written here carries no physical authority: values are whatever the caller supplies (labelled ASM / synthetic).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .calculix_io import FRD_TO_DECK

FRD_TYPE = {"quad8": 10, "hex20": 4}
DECK_TYPE = {"quad8": "S8", "hex20": "C3D20"}


def _e(v):
    s = f"{v:12.5E}"
    if len(s) != 12:
        raise ValueError(f"value {v} does not fit E12.5")
    return s


def write_frd(path, node_ids, coords, family, elem_ids, conn, modes, version="Version 2.22 (synthetic fixture)",
              extra_static_step=False):
    """modes: list of dicts {mode, freq_hz, pgm (or None), pgk (or None), disp (n, 3) in node_ids order,
    node_ids (optional subset/order of the field)}."""
    L = ["    1C", "    1UUSER", "    1UPGM               CalculiX", f"    1UVERSION           {version}"]
    n = len(node_ids)
    L.append(f"    2C{n:30d}" + " " * 37 + "1")
    for nid, x in zip(node_ids, np.asarray(coords, float)):
        L.append(f" -1{int(nid):10d}" + "".join(_e(v) for v in x))
    L.append(" -3")
    et = FRD_TYPE[family]
    L.append(f"    3C{len(elem_ids):30d}" + " " * 37 + "1")
    for eid, c in zip(elem_ids, np.asarray(conn)):
        frd = c.copy()
        if et in FRD_TO_DECK:
            frd[FRD_TO_DECK[et]] = c                       # reader: deck[k] = frd[FRD_TO_DECK[k]]
        L.append(f" -1{int(eid):10d}{et:5d}{0:5d}{1:5d}")
        for a in range(0, len(frd), 10):
            L.append(" -2" + "".join(f"{int(v):10d}" for v in frd[a:a + 10]))
    L.append(" -3")
    step = 0
    if extra_static_step:
        step += 1
        L += [f"    1PSTEP{step:25d}{1:12d}{1:12d}", f"  100CL  101{0.0:12.5E}{n:12d}" + " " * 21 + "0    1STATIC",
              " -4  DISP        4    1", " -5  D1          1    2    1    0", " -5  D2          1    2    2    0",
              " -5  D3          1    2    3    0", " -5  ALL         1    2    0    0    1ALL"]
        L += [f" -1{int(nid):10d}" + "".join(_e(0.0) for _ in range(3)) for nid in node_ids]
        L.append(" -3")
    for m in modes:
        step += 1
        ids = m.get("node_ids", node_ids)
        L.append(f"    1PSTEP{step:25d}{1:12d}{1:12d}")
        if m.get("pgm") is not None:
            L.append(f"    1PGM{m['pgm']:24.6E}")
        if m.get("pgk") is not None:
            L.append(f"    1PGK{m['pgk']:24.6E}")
        if m.get("mode") is not None:
            L.append(f"    1PMODE{m['mode']:23d}")
        fs = f"{m['freq_hz']:12.10g}"
        L.append(f"  100CL  101{fs:>12s}{len(ids):12d}" + " " * 21 + "2    1MODAL      1")
        if m.get("no_disp"):                               # negative fixture: a mode without DISP field
            L += [" -4  STRESS      6    1", " -5  SXX         1    4    1    1"]
            L += [f" -1{int(nid):10d}" + _e(0.0) for nid in ids]
            L.append(" -3")
            continue
        L += [" -4  DISP        4    1", " -5  D1          1    2    1    0", " -5  D2          1    2    2    0",
              " -5  D3          1    2    3    0", " -5  ALL         1    2    0    0    1ALL"]
        for nid, u in zip(ids, np.asarray(m["disp"], float)):
            L.append(f" -1{int(nid):10d}" + "".join(_e(v) for v in u))
        L.append(" -3")
    L.append(" 9999")
    Path(path).write_text("\n".join(L) + "\n", encoding="ascii", newline="\n")


def write_dat(path, mode_ids, eigenvalues, participation=None, effective_mass=None):
    ev = np.asarray(eigenvalues, float)
    om = np.sqrt(np.abs(ev))
    L = ["", "                        S T E P       1", "", "", "     E I G E N V A L U E   O U T P U T", "",
         " MODE NO    EIGENVALUE                       FREQUENCY   ",
         "                                     REAL PART            IMAGINARY PART",
         "                           (RAD/TIME)      (CYCLES/TIME     (RAD/TIME)", ""]
    for m, e, w in zip(mode_ids, ev, om):
        L.append(f"{int(m):7d}{e:16.7E}{w:16.7E}{w / (2 * np.pi):16.7E}{0.0:16.7E}")
    for title, tab in (("P A R T I C I P A T I O N   F A C T O R S", participation),
                       ("E F F E C T I V E   M O D A L   M A S S", effective_mass)):
        if tab is None:
            continue
        L += ["", f"     {title}", "", "MODE NO.   X-COMPONENT     Y-COMPONENT     Z-COMPONENT     X-ROTATION      Y-ROTATION      Z-ROTATION", ""]
        for m, row in zip(mode_ids, np.asarray(tab, float)):
            L.append(f"{int(m):7d}" + "".join(f"{v:16.7E}" for v in row))
    L += ["", "     T O T A L", ""]
    Path(path).write_text("\n".join(L) + "\n", encoding="ascii", newline="\n")


def _rows(vals, k=16):
    vals = list(vals)
    return [", ".join(str(v) for v in vals[a:a + k]) + ("," if a + k < len(vals) else "") for a in range(0, len(vals), k)]


def write_inp(path, node_ids, coords, family, elem_ids, conn, density, thickness=None, nsets=None, boundary=(),
              heading="synthetic fixture (M9.2)"):
    """boundary: [(set name or node id, first dof, last dof)]. Coordinates written with 17 significant digits."""
    L = ["*HEADING", heading, "*NODE, NSET=NALL"]
    L += [f"{int(n)}, " + ", ".join(f"{v:.17g}" for v in x) for n, x in zip(node_ids, np.asarray(coords, float))]
    L.append(f"*ELEMENT, TYPE={DECK_TYPE[family]}, ELSET=EALL")
    for eid, c in zip(elem_ids, np.asarray(conn)):
        vals = [int(eid)] + [int(v) for v in c]
        L += _rows(vals)
    for name, ids in (nsets or {}).items():
        L.append(f"*NSET, NSET={name}")
        L += _rows(int(v) for v in ids)
    L += ["*MATERIAL, NAME=MAT", "*ELASTIC", "1.0, 0.3", "*DENSITY", f"{density:.17g}"]
    if family == "quad8":
        L += ["*SHELL SECTION, ELSET=EALL, MATERIAL=MAT", f"{thickness:.17g}"]
    else:
        L += ["*SOLID SECTION, ELSET=EALL, MATERIAL=MAT"]
    if boundary:
        L.append("*BOUNDARY")
        L += [f"{t}, {a}, {b}" for t, a, b in boundary]
    L += ["*STEP", "*FREQUENCY", "4", "*NODE FILE", "U", "*END STEP"]
    Path(path).write_text("\n".join(L) + "\n", encoding="ascii", newline="\n")


# ------------------------------------------------------------------------------------------------------- meshes
def quad8_grid(x0, chord0, chord1, span, sweep_le, nx, ny):
    """Planar trapezoid in the local (x, y) plane, z = 0: 8-node serendipity mesh, deck node order. Returns
    (node_ids, coords (n, 3), elem_ids, conn (ne, 8))."""
    nid = -np.ones((2 * nx + 1, 2 * ny + 1), int)
    pts = []
    k = 0
    for J in range(2 * ny + 1):
        eta = J / (2 * ny)
        for I in range(2 * nx + 1):
            if I % 2 and J % 2:
                continue
            k += 1
            nid[I, J] = k
            c = chord0 + eta * (chord1 - chord0)
            pts.append((x0 + eta * sweep_le + c * I / (2 * nx), eta * span, 0.0))
    conn = []
    for j in range(ny):
        for i in range(nx):
            I, J = 2 * i, 2 * j
            conn.append([nid[I, J], nid[I + 2, J], nid[I + 2, J + 2], nid[I, J + 2],
                         nid[I + 1, J], nid[I + 2, J + 1], nid[I + 1, J + 2], nid[I, J + 1]])
    return np.arange(1, k + 1), np.array(pts), np.arange(1, len(conn) + 1), np.array(conn)


def hex20_block(lx, ly, lz, nx, ny, nz):
    """Box [0, lx] x [0, ly] x [-lz/2, lz/2] with 20-node serendipity elements (deck order)."""
    nid = -np.ones((2 * nx + 1, 2 * ny + 1, 2 * nz + 1), int)
    pts = []
    k = 0
    for K in range(2 * nz + 1):
        for J in range(2 * ny + 1):
            for I in range(2 * nx + 1):
                if (I % 2) + (J % 2) + (K % 2) >= 2:
                    continue
                k += 1
                nid[I, J, K] = k
                pts.append((lx * I / (2 * nx), ly * J / (2 * ny), lz * (K / (2 * nz) - 0.5)))
    conn = []
    for kz in range(nz):
        for j in range(ny):
            for i in range(nx):
                I, J, K = 2 * i, 2 * j, 2 * kz
                c = lambda a, b, d: nid[I + a, J + b, K + d]  # noqa: E731
                conn.append([c(0, 0, 0), c(2, 0, 0), c(2, 2, 0), c(0, 2, 0), c(0, 0, 2), c(2, 0, 2), c(2, 2, 2), c(0, 2, 2),
                             c(1, 0, 0), c(2, 1, 0), c(1, 2, 0), c(0, 1, 0), c(1, 0, 2), c(2, 1, 2), c(1, 2, 2), c(0, 1, 2),
                             c(0, 0, 1), c(2, 0, 1), c(2, 2, 1), c(0, 2, 1)])
    return np.arange(1, k + 1), np.array(pts), np.arange(1, len(conn) + 1), np.array(conn)
