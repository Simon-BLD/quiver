"""CalculiX 2.22 result and input readers for modal import (M9.2; docs/modal_import.md §3).

Implemented subset (anything else is reported, never guessed):
  .frd (ASCII, short or long node format; binary is rejected)
      node block "2C", element block "3C" (FRD element types 1-12; node order converted to the CalculiX/Abaqus deck
      order for he20 / he15, see FRD_TO_DECK), result blocks "100C" with the parameter lines "1P..." of each step
      (PMODE, PGM = generalised mass, PGK = generalised stiffness) and the field header "-4" / components "-5".
      Only fields are read; a mode is identified by its PMODE and its frequency in the 100C header.
  .inp (no *INCLUDE): *NODE, *ELEMENT, *NSET / *ELSET (incl. GENERATE), *MATERIAL / *DENSITY, *SHELL SECTION
      (constant or NODAL THICKNESS), *SOLID SECTION, *NODAL THICKNESS, *BOUNDARY (set or node, first/last dof).
  .dat  eigenvalue table, participation factors, effective modal masses.

Facts established in the M9.2 audit (ccx 2.22 output of the M3 decks):
  * the .frd stores coordinates and displacements in E12.5 (6 significant digits); the deck has full precision;
  * mode shapes are written as the DISP field (D1-D3); shells with *NODE FILE, OUTPUT=2D are written on the original
    2-D nodes (expanded 3-D nodes are not in the node block) and carry NO rotation field; solids have no rotations;
  * the FRD stores, per mode, PGM (generalised mass phi^T M phi) and PGK (phi^T K phi = omega^2 PGM). CalculiX
    normalises to PGM = 1, but the reader never assumes it: the value is read and used as normalisation evidence;
  * he20 elements: FRD positions 13-16 hold the vertical mid-edge nodes (deck 17-20) and 17-20 the top mid-edge nodes
    (deck 13-16).
Every error raises CalculixFormatError with file name and line number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: FRD element type -> (name, number of nodes)
FRD_TYPES = {1: ("he8", 8), 2: ("pe6", 6), 3: ("te4", 4), 4: ("he20", 20), 5: ("pe15", 15), 6: ("te10", 10),
             7: ("tr3", 3), 8: ("tr6", 6), 9: ("qu4", 4), 10: ("qu8", 8), 11: ("be2", 2), 12: ("be3", 3)}
#: deck node position k is FRD position FRD_TO_DECK[type][k]  (identity when absent)
FRD_TO_DECK = {4: list(range(12)) + [16, 17, 18, 19, 12, 13, 14, 15],
               5: list(range(9)) + [12, 13, 14, 9, 10, 11]}
#: deck element type -> generic family (node order = CalculiX deck order)
DECK_FAMILY = {"S8": "quad8", "S8R": "quad8", "M3D8": "quad8", "M3D8R": "quad8", "CPS8": "quad8",
               "C3D20": "hex20", "C3D20R": "hex20", "S4": "quad4", "S4R": "quad4", "C3D8": "hex8", "C3D8R": "hex8",
               "C3D10": "tet10", "S6": "tri6", "B32": "beam3", "B32R": "beam3", "B31": "beam2"}
FRD_FAMILY = {10: "quad8", 4: "hex20", 9: "quad4", 1: "hex8", 6: "tet10", 8: "tri6", 12: "beam3", 11: "beam2"}


class CalculixFormatError(ValueError):
    pass


def _err(path, line, msg):
    return CalculixFormatError(f"{Path(path).name}:{line}: {msg}")


# ------------------------------------------------------------------------------------------------------------------ FRD
@dataclass
class FrdMode:
    step: int
    mode: int | None
    freq_hz: float
    pgm: float | None
    pgk: float | None
    fields: dict = field(default_factory=dict)       # name -> {"components": [...], "node_ids": (n,), "values": (n, k)}
    line: int = 0


@dataclass
class FrdResult:
    path: str
    node_ids: np.ndarray
    coords: np.ndarray
    elements: dict                                    # family -> {"ids": (ne,), "conn": (ne, k) deck order, "frd_type"}
    modes: list
    header: dict
    warnings: list


def _num(s, path, ln, what):
    try:
        return float(s)
    except ValueError:
        raise _err(path, ln, f"cannot read {what} from {s!r}") from None


def read_frd(path) -> FrdResult:
    path = Path(path)
    raw = path.read_bytes()
    if b"\x00" in raw[:4096]:
        raise _err(path, 1, "binary .frd is not supported (write ASCII results: *NODE FILE without the binary option)")
    lines = raw.decode("ascii", errors="replace").splitlines()
    coords, elements, modes, warnings, header = {}, {}, [], [], {}
    params: dict = {}
    step = 0
    i, n = 0, len(lines)
    while i < n:
        L = lines[i]
        tag = L[:6]
        if L.startswith("    1U"):
            k = L[6:18].strip()
            header[k] = L[18:].strip()
        elif tag == "    2C":
            fmt = int(L[37:].split()[-1]) if L[37:].split() else 0
            if fmt == 2:
                raise _err(path, i + 1, "binary node block not supported")
            w = 10 if fmt == 1 else 5
            i += 1
            while i < n and not lines[i].startswith(" -3"):
                s = lines[i]
                if not s.startswith(" -1"):
                    raise _err(path, i + 1, f"unexpected record in node block: {s[:20]!r}")
                nid = int(s[3:3 + w])
                if nid in coords:
                    raise _err(path, i + 1, f"duplicate node id {nid} in node block")
                v = s[3 + w:]
                coords[nid] = tuple(_num(v[12 * c:12 * c + 12], path, i + 1, "coordinate") for c in range(3))
                i += 1
        elif tag == "    3C":
            fmt = int(L[37:].split()[-1]) if L[37:].split() else 0
            w = 10 if fmt == 1 else 5
            i += 1
            cur = None
            while i < n and not lines[i].startswith(" -3"):
                s = lines[i]
                if s.startswith(" -1"):
                    eid = int(s[3:3 + w])
                    et = int(s[3 + w:3 + w + 5])
                    if et not in FRD_TYPES:
                        raise _err(path, i + 1, f"unknown FRD element type {et}")
                    cur = (eid, et, [])
                    elements.setdefault(et, []).append(cur)
                elif s.startswith(" -2"):
                    if cur is None:
                        raise _err(path, i + 1, "connectivity record without element header")
                    body = s[3:]
                    cur[2].extend(int(body[w * k:w * k + w]) for k in range(len(body) // w) if body[w * k:w * k + w].strip())
                else:
                    raise _err(path, i + 1, f"unexpected record in element block: {s[:20]!r}")
                i += 1
        elif L.startswith("    1P"):
            parts = L[5:].split()
            name = parts[0][1:] if parts[0].startswith("P") else parts[0]
            if name == "STEP":
                params = {"STEP": int(parts[1])}
                step = int(parts[1])
            elif len(parts) > 1:
                params[name] = parts[1]
        elif L.startswith("  100C"):
            ln0 = i + 1
            val = _num(L[12:24], path, ln0, "result value (frequency)")
            nn = int(L[24:36])
            analysis = L[63:73].strip() if len(L) > 63 else ""
            i += 1
            if i >= n or not lines[i].startswith(" -4"):
                raise _err(path, i + 1, "result block without field header (-4)")
            fname = lines[i][5:13].strip()
            comps = []
            i += 1
            while i < n and lines[i].startswith(" -5"):
                s = lines[i]
                cname = s[5:13].strip()
                if not s.rstrip().endswith("ALL") or cname != "ALL":
                    comps.append(cname)
                i += 1
            nv = len(comps)
            ids, vals = [], []
            seen = set()
            while i < n and not lines[i].startswith(" -3"):
                s = lines[i]
                if s.startswith(" -1"):
                    w = 10 if len(s) >= 13 + 12 * nv and s[3:13].strip().isdigit() else 5
                    nid = int(s[3:3 + w])
                    if nid in seen:
                        raise _err(path, i + 1, f"duplicate node {nid} in field {fname} of step {step}")
                    seen.add(nid)
                    body = s[3 + w:]
                    row = [_num(body[12 * c:12 * c + 12], path, i + 1, f"{fname} value") for c in range(min(6, nv))]
                    while len(row) < nv:
                        i += 1
                        if i >= n or not lines[i].startswith(" -2"):
                            raise _err(path, i + 1, f"node {nid}: {len(row)} of {nv} components of {fname}")
                        b2 = lines[i][3 + w:]
                        row += [_num(b2[12 * c:12 * c + 12], path, i + 1, f"{fname} value") for c in range(min(6, nv - len(row)))]
                    ids.append(nid)
                    vals.append(row)
                elif not s.startswith(" -2"):
                    raise _err(path, i + 1, f"unexpected record in result block: {s[:20]!r}")
                i += 1
            if len(ids) != nn:
                raise _err(path, ln0, f"field {fname} of step {step}: header announces {nn} nodes, block has {len(ids)}")
            if "MODAL" not in analysis.upper() and "PMODE" not in params:
                warnings.append(f"{path.name}:{ln0}: result block {fname} is not modal ({analysis!r}); skipped")
            else:
                m = next((x for x in modes if x.step == step), None)
                if m is None:
                    m = FrdMode(step=step, mode=int(params["MODE"]) if "MODE" in params else None, freq_hz=val,
                                pgm=float(params["GM"]) if "GM" in params else None,
                                pgk=float(params["GK"]) if "GK" in params else None, line=ln0)
                    modes.append(m)
                if fname in m.fields:
                    raise _err(path, ln0, f"field {fname} repeated in step {step}")
                m.fields[fname] = {"components": comps, "node_ids": np.array(ids, int), "values": np.array(vals, float)}
        i += 1
    if not coords:
        raise _err(path, 1, "no node block (2C) found")
    ids = np.array(sorted(coords), int)
    els = {}
    for et, lst in elements.items():
        fam = FRD_FAMILY.get(et, FRD_TYPES[et][0])
        k = FRD_TYPES[et][1]
        bad = [e[0] for e in lst if len(e[2]) != k]
        if bad:
            raise CalculixFormatError(f"{path.name}: elements {bad[:5]} of FRD type {et} do not have {k} nodes")
        lst = sorted(lst, key=lambda e: e[0])                     # canonical order: element id (file order is irrelevant)
        if len({e[0] for e in lst}) != len(lst):
            raise CalculixFormatError(f"{path.name}: duplicate element ids of FRD type {et}")
        conn = np.array([e[2] for e in lst], int)
        if et in FRD_TO_DECK:
            conn = conn[:, FRD_TO_DECK[et]]
        els[fam] = {"ids": np.array([e[0] for e in lst], int), "conn": conn, "frd_type": et}
    return FrdResult(path=str(path), node_ids=ids, coords=np.array([coords[k] for k in ids]), elements=els,
                     modes=modes, header=header, warnings=warnings)


# ------------------------------------------------------------------------------------------------------------------ INP
@dataclass
class InpModel:
    path: str
    node_ids: np.ndarray
    coords: np.ndarray
    elements: dict            # family -> {"ids", "conn", "types": set, "elsets": {...}}
    nsets: dict
    elsets: dict
    materials: dict           # name -> {"density": float | None}
    sections: list            # {"kind", "elset", "material", "thickness" | None, "nodal_thickness": bool}
    nodal_thickness: dict
    boundary: list            # (target, first, last)
    element_type_of: dict     # element id -> deck type


def _kw(line):
    head, *opts = [p.strip() for p in line[1:].split(",")]
    o = {}
    for p in opts:
        if "=" in p:
            k, v = p.split("=", 1)
            o[k.strip().upper()] = v.strip()
        elif p:
            o[p.upper()] = True
    return head.upper(), o


def read_inp(path) -> InpModel:
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    nodes, el_rows, nsets, elsets, materials, sections, nthick, boundary, etype = {}, [], {}, {}, {}, [], {}, [], {}
    kw, opt, mat = None, {}, None
    pending = None
    for ln, raw in enumerate(lines, 1):
        s = raw.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            kw, opt = _kw(s)
            if kw == "INCLUDE":
                raise _err(path, ln, "*INCLUDE is not supported: merge the included file into one deck")
            if kw == "MATERIAL":
                mat = opt.get("NAME", "").upper()
                materials[mat] = {"density": None}
            if kw in ("SHELL SECTION", "SOLID SECTION", "MEMBRANE SECTION"):
                sections.append({"kind": kw, "elset": opt.get("ELSET", "").upper(), "material": opt.get("MATERIAL", "").upper(),
                                 "thickness": None, "nodal_thickness": "NODAL THICKNESS" in opt, "line": ln})
            pending = None
            continue
        f = [x.strip() for x in s.split(",")]
        if f and f[-1] == "":
            f = f[:-1]
        try:
            if kw == "NODE":
                nid = int(f[0])
                if nid in nodes:
                    raise _err(path, ln, f"duplicate node id {nid}")
                xyz = [float(v) for v in f[1:4]] + [0.0] * (3 - len(f[1:4]))
                nodes[nid] = xyz
                if "NSET" in opt:
                    nsets.setdefault(opt["NSET"].upper(), []).append(nid)
            elif kw == "ELEMENT":
                t = opt.get("TYPE", "").upper()
                if t not in DECK_FAMILY:
                    raise _err(path, ln, f"element type {t!r} not supported by the importer")
                if pending is None:
                    pending = [int(v) for v in f]
                else:
                    pending += [int(v) for v in f]
                if raw.rstrip().endswith(","):
                    continue
                eid, conn = pending[0], pending[1:]
                pending = None
                if eid in etype:
                    raise _err(path, ln, f"duplicate element id {eid}")
                etype[eid] = t
                el_rows.append((eid, t, conn, ln))
                if "ELSET" in opt:
                    elsets.setdefault(opt["ELSET"].upper(), []).append(eid)
            elif kw in ("NSET", "ELSET"):
                tgt = nsets if kw == "NSET" else elsets
                name = opt.get(kw, "").upper()
                if "GENERATE" in opt:
                    a, b, c = (int(v) for v in (f + ["1"])[:3])
                    tgt.setdefault(name, []).extend(range(a, b + 1, c))
                else:
                    for v in f:
                        if v.lstrip("-").isdigit():
                            tgt.setdefault(name, []).append(int(v))
                        else:
                            tgt.setdefault(name, []).extend((nsets if kw == "NSET" else elsets)[v.upper()])
            elif kw == "DENSITY":
                materials[mat]["density"] = float(f[0])
            elif kw in ("SHELL SECTION", "MEMBRANE SECTION"):
                if sections[-1]["thickness"] is None:
                    sections[-1]["thickness"] = float(f[0])
            elif kw == "NODAL THICKNESS":
                nthick[int(f[0])] = float(f[1])
            elif kw == "BOUNDARY":
                last = int(f[2]) if len(f) > 2 and f[2] else int(f[1])
                boundary.append((f[0].upper() if not f[0].isdigit() else int(f[0]), int(f[1]), last))
        except CalculixFormatError:
            raise
        except (ValueError, IndexError, KeyError) as e:
            raise _err(path, ln, f"cannot read {kw} data line: {e}") from None
    if not nodes:
        raise _err(path, 1, "no *NODE data")
    ids = np.array(sorted(nodes), int)
    fams = {}
    for eid, t, conn, ln in el_rows:
        fam = DECK_FAMILY[t]
        fams.setdefault(fam, {"ids": [], "conn": [], "types": set()})
        fams[fam]["ids"].append(eid)
        fams[fam]["conn"].append(conn)
        fams[fam]["types"].add(t)
    for fam, d in fams.items():
        k = {len(c) for c in d["conn"]}
        if len(k) != 1:
            raise CalculixFormatError(f"{path.name}: elements of family {fam} have inconsistent node counts {sorted(k)}")
        o = np.argsort(d["ids"], kind="stable")                   # canonical order: element id
        d["ids"], d["conn"] = np.array(d["ids"], int)[o], np.array(d["conn"], int)[o]
        missing = set(np.unique(d["conn"]).tolist()) - set(nodes)
        if missing:
            raise CalculixFormatError(f"{path.name}: {fam} elements reference undefined nodes {sorted(missing)[:5]}")
    return InpModel(path=str(path), node_ids=ids, coords=np.array([nodes[k] for k in ids]), elements=fams,
                    nsets={k: np.array(sorted(set(v)), int) for k, v in nsets.items()},
                    elsets={k: np.array(sorted(set(v)), int) for k, v in elsets.items()}, materials=materials,
                    sections=sections, nodal_thickness=nthick, boundary=boundary, element_type_of=etype)


def constrained_nodes(inp: InpModel, dofs=(1, 2, 3)) -> np.ndarray:
    """Node ids with every DOF in ``dofs`` fixed by *BOUNDARY (zero-valued boundary conditions only are written)."""
    fixed = {}
    for tgt, a, b in inp.boundary:
        ids = inp.nsets[tgt] if isinstance(tgt, str) else np.array([tgt])
        for nid in ids.tolist():
            fixed.setdefault(nid, set()).update(range(a, b + 1))
    return np.array(sorted(n for n, d in fixed.items() if set(dofs) <= d), int)


# ------------------------------------------------------------------------------------------------------------------ DAT
def read_dat(path) -> dict:
    """Eigenvalue table and, when present, participation factors / effective modal masses with the derived modal
    mass m_i = Gamma_ij^2 / m_eff,ij taken in the translational direction j with the largest effective mass."""
    path = Path(path)
    lines = path.read_text(errors="replace").splitlines()
    out = {"mode": [], "eigenvalue": [], "omega_rad_s": [], "freq_hz": []}
    sec = None
    tables = {"P A R T I C I P A T I O N   F A C T O R S": "participation", "E F F E C T I V E   M O D A L   M A S S": "effective_mass"}
    tab = {"participation": {}, "effective_mass": {}}
    for ln, L in enumerate(lines, 1):
        s = L.strip()
        if "E I G E N V A L U E   O U T P U T" in L:
            sec = "eig"
            continue
        if s in tables:
            sec = tables[s]
            continue
        if s.startswith("T O T A L") or s.startswith("S T E P"):
            sec = None if not s.startswith("S T E P") or sec != "eig" else sec
            if s.startswith("T O T A L"):
                sec = None
            continue
        f = s.split()
        if sec == "eig" and len(f) == 5 and f[0].isdigit():
            m = int(f[0])
            if m in out["mode"]:
                raise _err(path, ln, f"duplicate mode {m} in the eigenvalue table")
            out["mode"].append(m)
            out["eigenvalue"].append(float(f[1]))
            out["omega_rad_s"].append(float(f[2]))
            out["freq_hz"].append(float(f[3]))
        elif sec in ("participation", "effective_mass") and len(f) == 7 and f[0].isdigit():
            tab[sec][int(f[0])] = [float(v) for v in f[1:]]
    if not out["mode"]:
        raise _err(path, 1, "no eigenvalue table found")
    res = {k: np.array(v) for k, v in out.items()}
    if tab["participation"] and tab["effective_mass"]:
        mm = []
        for m in res["mode"].tolist():
            g, e = np.array(tab["participation"][m][:3]), np.array(tab["effective_mass"][m][:3])
            j = int(np.argmax(e))
            mm.append(g[j] ** 2 / e[j] if e[j] > 0 else np.nan)
        res["participation"] = np.array([tab["participation"][m] for m in res["mode"].tolist()])
        res["effective_mass"] = np.array([tab["effective_mass"][m] for m in res["mode"].tolist()])
        res["modal_mass_from_participation"] = np.array(mm)
    return res
