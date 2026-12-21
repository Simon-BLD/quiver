"""Generic lifting-surface geometry (M9.3): stations, segments, chordwise bands, control surfaces, reference points.

A lifting surface is an assembly of connected quadrilateral segments between STATIONS (docs/aero_geometry.md):

    station   leading-edge point le [m] + chord vector c [m] (from a chord length along the free stream, or from a
              trailing-edge point) + chord-break fractions (band boundaries, e.g. hinge lines)
    segment   two stations, n_span strips, span spacing (uniform | cosine)
    surface   stations + segments forming one chain; chordwise bands [{n, spacing}]; optional control surfaces

Reference points (LE, TE, chord breaks, hinge-axis points) are given by coordinates in any declared frame, or by
structural node selections (single node, node group, node set; reduction = centroid) of a declared geometry source
(CalculiX deck or M9.2 interface field). They need not coincide with FE nodes. Node ids are geometry provenance only:
nothing here reads displacements, slopes or coupling data (displacement coupling is a separate step, M9.4).

Everything is resolved to SI metres in the AERODYNAMIC frame (case ``aerodynamics.frame``). Proper frames only: a
reflection cannot be expressed (frames.rotation_from_axes builds z = x × y).

Conventions kept from aero3d.mesh (frozen solver): x aft (free stream), y outboard, z up; panels left to right; chords
streamwise. Nothing is silently flattened: twist, yaw (non-streamwise chords), dihedral and a free stream other than +x
are represented and reported as UNSUPPORTED for the current planar DLM (preregistration §3, section diagnostics).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import units
from .frames import FrameError, Frames

ANGLE_TOL = 1e-9          # rad; below: rounding (logged), above: twisted / yawed / dihedral (preregistration)
REL_TOL = 1e-9            # degenerate lengths, relative to the surface size L
POINT_ON_CHORD_TOL = 1e-6  # reference-point chord breaks / hinge points, relative to L (FE coordinate precision)
SOLID_FAMILIES = {"hex8", "hex20", "tet4", "tet10", "wedge6", "wedge15"}


# ------------------------------------------------------------------------------------------------------- diagnostics
def diag(level: str, code: str, path: str, message: str, hint: str = "") -> dict:
    """level: fatal | unsupported | warning | info."""
    return {"level": level, "code": code, "path": path, "message": message, "hint": hint}


def spacing(n: int, kind: str) -> np.ndarray:
    """n+1 fractions in [0, 1]; identical arithmetic to aero3d.mesh._spacing (uniform: linspace; cosine: full)."""
    if kind == "uniform":
        return np.linspace(0.0, 1.0, n + 1)
    if kind == "cosine":
        return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n + 1)))
    raise ValueError(f"unknown spacing {kind!r}")


# ------------------------------------------------------------------------------------------------------- sources
@dataclass
class GeometrySource:
    """Structural geometry used ONLY to locate reference points (node coordinates in the aerodynamic frame, SI)."""
    id: str
    format: str
    node_ids: np.ndarray
    xyz_aero: np.ndarray
    nsets: dict
    solid: bool
    sha256: str
    path: str

    def lookup(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.searchsorted(self.node_ids, ids)
        ok = (pos < len(self.node_ids)) & (self.node_ids[np.minimum(pos, len(self.node_ids) - 1)] == ids)
        if not ok.all():
            raise KeyError(f"node ids not in source {self.id!r}: {ids[~ok][:5].tolist()}")
        return self.xyz_aero[pos]


def load_source(rec: dict, base_dir: Path, frames: Frames | None, aero_frame: str, path: str, out: list) -> GeometrySource | None:
    p = (base_dir / rec["path"]).resolve()
    if not p.is_file():
        out.append(diag("fatal", "SOURCE_MISSING", path, f"geometry source file not found: {rec['path']}"))
        return None
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != rec["sha256"]:
        out.append(diag("fatal", "SOURCE_CHECKSUM", path, f"sha256 mismatch for {rec['path']}", "update the checksum only if the file change is intended"))
        return None
    if rec["format"] == "calculix-inp":
        from .calculix_io import read_inp
        m = read_inp(p)
        order = np.argsort(m.node_ids)
        ids = np.asarray(m.node_ids, np.int64)[order]
        xyz = np.asarray(m.coords, float)[order] * units.factor(rec["length_unit"], "length")
        nsets = {k.upper(): np.asarray(sorted(v), np.int64) for k, v in m.nsets.items()}
        solid = any(f in SOLID_FAMILIES for f in m.elements)
    elif rec["format"] == "aerocase-interface-field/1":
        from .interface import load_field
        f = load_field(p)
        order = np.argsort(f.point_id)
        ids, xyz, nsets, solid = np.asarray(f.point_id, np.int64)[order], f.xyz[order], {}, False
    else:                                                             # schema enum prevents this
        out.append(diag("fatal", "SOURCE_FORMAT", path, f"unknown geometry source format {rec['format']!r}"))
        return None
    if len(np.unique(ids)) != len(ids):
        out.append(diag("fatal", "SOURCE_DUPLICATE_IDS", path, "duplicate node ids in the geometry source"))
        return None
    try:
        xyz = _to_aero(xyz, rec["frame"], frames, aero_frame)
    except FrameError as e:
        out.append(diag("fatal", "FRAME_UNRESOLVED", path, str(e)))
        return None
    return GeometrySource(id=rec["id"], format=rec["format"], node_ids=ids, xyz_aero=xyz, nsets=nsets, solid=solid,
                          sha256=sha, path=rec["path"])


def _to_aero(p, frame: str, frames: Frames | None, aero_frame: str) -> np.ndarray:
    p = np.asarray(p, float)
    if frame == aero_frame:
        return p.copy()
    if frames is None:
        raise FrameError(f"frame {frame!r} cannot be resolved (no frames declared)")
    return frames.points(p, frame, aero_frame)


# ------------------------------------------------------------------------------------------------------- data model
@dataclass
class Station:
    id: str
    le: np.ndarray                 # (3,) m, aerodynamic frame
    chord_vec: np.ndarray          # (3,) m (LE -> TE)
    breaks: np.ndarray             # (n_bands - 1,) chord fractions of band boundaries
    provenance: dict = field(default_factory=dict)

    @property
    def chord(self) -> float:
        return float(np.linalg.norm(self.chord_vec))


@dataclass
class Segment:
    id: str
    i0: int                        # station index (canonical chain order, inboard)
    i1: int                        # outboard
    n_span: int
    span_spacing: str
    declared_reversed: bool = False


@dataclass
class ControlSurface:
    id: str
    type: str
    surface: str
    st0: int                       # inboard station index (chain order)
    st1: int
    hinge_break: int
    hinge_axis_declared: list | None = None    # [(3,), (3,)] m, if given
    description: str = ""


@dataclass
class Surface:
    id: str
    role: str
    stations: list                 # chain order root -> tip
    segments: list                 # chain order
    bands: list                    # [{"n", "spacing"}]
    freestream: np.ndarray
    reference_surface: dict
    control_surfaces: list
    source_kind: str               # planar_trapezoid | segmented

    @property
    def n_chord(self) -> int:
        return int(sum(b["n"] for b in self.bands))

    @property
    def n_span(self) -> int:
        return int(sum(s.n_span for s in self.segments))

    def size(self) -> float:
        """L: diagonal of the bounding box of the station LE and TE points."""
        P = np.array([p for s in self.stations for p in (s.le, s.le + s.chord_vec)])
        return float(np.linalg.norm(np.ptp(P, axis=0))) or 1.0

    def chord_fractions(self, st: Station) -> np.ndarray:
        """n_chord + 1 node fractions at a station: bands between 0, breaks..., 1."""
        b = np.concatenate([[0.0], st.breaks, [1.0]])
        parts = []
        for k, band in enumerate(self.bands):
            f = spacing(band["n"], band["spacing"])
            if len(self.bands) == 1:
                parts.append(f)                       # single band: the aero3d.mesh fractions themselves (AGARD bitwise)
            else:
                g = b[k] + f * (b[k + 1] - b[k])
                g[0], g[-1] = b[k], b[k + 1]          # band ends exactly on the break fractions
                parts.append(g if k == 0 else g[1:])
        return np.concatenate(parts)

    def break_rows(self) -> list[int]:
        """Chordwise node index of each band boundary (0 = LE, n_chord = TE)."""
        return [int(x) for x in np.cumsum([b["n"] for b in self.bands])[:-1]]


@dataclass
class Geometry:
    aero_frame: str
    surfaces: list
    diagnostics: list
    b_ref_m: float | None = None
    k_max: float | None = None
    symmetry: str = "none"
    sources: dict = field(default_factory=dict)

    @property
    def fatal(self) -> bool:
        return any(d["level"] == "fatal" for d in self.diagnostics)

    def codes(self, level: str | None = None) -> list[str]:
        return [d["code"] for d in self.diagnostics if level is None or d["level"] == level]


# ------------------------------------------------------------------------------------------------------- resolution
def frames_from_list(frames_list: list | None) -> Frames | None:
    if not frames_list:
        return None
    return Frames([{"id": f["id"], "parent": f.get("parent", "global"), "x_axis": f["x_axis"], "y_axis": f["y_axis"],
                    "origin_m": units.to_si(f["origin"], "length")} for f in frames_list])


def resolve(aero: dict, frames_list: list | None, base_dir, *, symmetry: str | None = None) -> Geometry:
    """Resolve an ``aerodynamics`` section (case 1.0-1.2 or geometry specification) to SI stations in the aero frame.

    Never raises for user errors: fatal problems are returned as diagnostics (the surface is then omitted)."""
    out: list[dict] = []
    base_dir = Path(base_dir)
    aero_frame = aero["frame"]
    try:
        frames = frames_from_list(frames_list)
    except FrameError as e:
        out.append(diag("fatal", "FRAME_INVALID", "/frames", str(e)))
        return Geometry(aero_frame, [], out)
    if frames is not None and aero_frame not in frames.R:
        out.append(diag("fatal", "FRAME_UNRESOLVED", "/aerodynamics/frame", f"unknown aerodynamic frame {aero_frame!r}"))
        return Geometry(aero_frame, [], out)
    sources = {}
    for i, rec in enumerate(aero.get("geometry_sources", [])):
        if rec["id"] in sources:
            out.append(diag("fatal", "DUPLICATE_ID", f"/aerodynamics/geometry_sources/{i}", f"duplicate source id {rec['id']!r}"))
            continue
        s = load_source(rec, base_dir, frames, aero_frame, f"/aerodynamics/geometry_sources/{i}", out)
        if s is not None:
            sources[rec["id"]] = s
    ref = aero.get("reference", {})
    b_ref = units.to_si(ref["semichord_b_ref"], "length") if "semichord_b_ref" in ref else None
    kv = aero.get("reduced_frequencies", {}).get("values")
    sym = symmetry or aero.get("formulation", {}).get("symmetry", "none")
    geo = Geometry(aero_frame, [], out, b_ref_m=b_ref, k_max=max(kv) if kv else None, symmetry=sym, sources=sources)
    ids = [s["id"] for s in aero["surfaces"]]
    for d in sorted({x for x in ids if ids.count(x) > 1}):
        out.append(diag("fatal", "DUPLICATE_ID", "/aerodynamics/surfaces", f"duplicate surface id {d!r}"))
    for i, s in enumerate(aero["surfaces"]):
        spec = from_planar_trapezoid(s) if s["kind"] == "planar_trapezoid" else s
        surf = _resolve_surface(spec, f"/aerodynamics/surfaces/{i}", frames, aero_frame, sources, out)
        if surf is not None:
            surf.source_kind = s["kind"]
            geo.surfaces.append(surf)
    if len(geo.surfaces) > 1:
        out.append(diag("unsupported", "MULTIPLE_SURFACES", "/aerodynamics/surfaces",
                        f"{len(geo.surfaces)} lifting surfaces: geometry and topology are represented; multi-surface DLM "
                        "(interference, wake interaction) is not verified"))
    return geo


def from_planar_trapezoid(s: dict) -> dict:
    """M9.1 ``planar_trapezoid`` -> equivalent two-station segmented definition (same arithmetic: AGARD bitwise)."""
    pt = {"coordinates": s["root_le"]}
    tp = {"coordinates": s["tip_le"]}
    if "frame" in s:
        pt["frame"] = tp["frame"] = s["frame"]
    d = s["discretization"]
    return {"id": s["id"], "kind": "segmented",
            "chordwise": {"bands": [{"n": d["n_chord"], "spacing": d["chord_spacing"]}]},
            "stations": [{"id": "root", "le": pt, "chord": s["root_chord"]}, {"id": "tip", "le": tp, "chord": s["tip_chord"]}],
            "segments": [{"id": "s1", "stations": ["root", "tip"], "n_span": d["n_span"], "span_spacing": d["span_spacing"]}]}


def _point(ref: dict, path: str, frames, aero_frame, default_frame, sources, out) -> tuple[np.ndarray | None, dict]:
    """Reference point -> (xyz in aero frame [m], provenance)."""
    if "coordinates" in ref:
        fr = ref.get("frame", default_frame)
        try:
            p = _to_aero(units.to_si(ref["coordinates"], "length"), fr, frames, aero_frame)
        except FrameError as e:
            out.append(diag("fatal", "FRAME_UNRESOLVED", path, str(e)))
            return None, {}
        return p, {"method": "coordinates", "frame": fr, "unit": ref["coordinates"]["unit"],
                   "value": list(ref["coordinates"]["value"])}
    src = sources.get(ref.get("source"))
    if src is None:
        out.append(diag("fatal", "SOURCE_UNKNOWN", path, f"geometry source {ref.get('source')!r} is not declared or failed to load"))
        return None, {}
    if "node" in ref:
        ids, method = [ref["node"]], "node"
    elif "node_group" in ref:
        ids, method = ref["node_group"], "node_group"
    else:
        nset = src.nsets.get(str(ref["node_set"]).upper())
        if nset is None:
            out.append(diag("fatal", "NODE_SET_UNKNOWN", path, f"node set {ref['node_set']!r} not in source {src.id!r}"))
            return None, {}
        ids, method = nset.tolist(), "node_set"
    if len(ids) == 0:
        out.append(diag("fatal", "EMPTY_NODE_GROUP", path, "empty node selection"))
        return None, {}
    if len(set(ids)) != len(ids):
        out.append(diag("fatal", "DUPLICATE_ID", path, "repeated node id in the selection"))
        return None, {}
    try:
        X = src.lookup(ids)
    except KeyError as e:
        out.append(diag("fatal", "NODE_UNKNOWN", path, str(e.args[0])))
        return None, {}
    p = X.mean(axis=0) if len(ids) > 1 else X[0].copy()
    prov = {"method": method, "source": src.id, "node_ids": [int(i) for i in ids],
            "reduction": ref.get("reduction", "centroid") if len(ids) > 1 else "none",
            "spread_m": [float(v) for v in np.ptp(X, axis=0)]}
    if "node_set" in ref:
        prov["node_set"] = ref["node_set"]
    if src.solid and method == "node":
        out.append(diag("warning", "REFERENCE_ON_PHYSICAL_SURFACE", path,
                        f"single node {ids[0]} of a solid model: it may lie on the physical airfoil surface, not on the "
                        "DLM mean (reference) surface", "select the through-thickness node group (centroid) instead"))
    return p, prov


def _resolve_surface(s: dict, P: str, frames, aero_frame, sources, out) -> Surface | None:
    n0 = len(out)
    default_frame = s.get("frame", aero_frame)
    fs = np.asarray(s.get("freestream_direction", [1.0, 0.0, 0.0]), float)
    if not np.linalg.norm(fs) > 0:
        out.append(diag("fatal", "FREESTREAM_INVALID", f"{P}/freestream_direction", "zero free-stream direction"))
        return None
    fs = fs / np.linalg.norm(fs)
    if not np.array_equal(fs, np.array([1.0, 0.0, 0.0])):
        out.append(diag("unsupported", "FREESTREAM_NOT_X", f"{P}/freestream_direction",
                        f"free stream {fs.tolist()} is not +x of the aerodynamic frame: the DLM assumes flow along +x",
                        "express the geometry in a frame with x along the free stream"))
    bands = s["chordwise"]["bands"]
    nb = len(bands)
    default_breaks = s["chordwise"].get("chord_breaks", [])
    sids = [st["id"] for st in s["stations"]]
    for d in sorted({x for x in sids if sids.count(x) > 1}):
        out.append(diag("fatal", "DUPLICATE_ID", f"{P}/stations", f"duplicate station id {d!r}"))
    gids = [g["id"] for g in s["segments"]]
    for d in sorted({x for x in gids if gids.count(x) > 1}):
        out.append(diag("fatal", "DUPLICATE_ID", f"{P}/segments", f"duplicate segment id {d!r}"))
    if len(out) > n0 and any(d["level"] == "fatal" for d in out[n0:]):
        return None

    # stations (declaration order for now)
    raw = {}
    for k, st in enumerate(s["stations"]):
        SP = f"{P}/stations/{k}"
        le, prov_le = _point(st["le"], f"{SP}/le", frames, aero_frame, default_frame, sources, out)
        if le is None:
            continue
        prov = {"le": prov_le}
        if "te" in st:
            te, prov["te"] = _point(st["te"], f"{SP}/te", frames, aero_frame, default_frame, sources, out)
            if te is None:
                continue
            cv = te - le
        else:
            c = units.to_si(st["chord"], "length")
            prov["chord"] = {"method": "length_along_freestream", "value_m": c}
            cv = c * fs if not np.array_equal(fs, np.array([1.0, 0.0, 0.0])) else np.array([c, 0.0, 0.0])
        raw[st["id"]] = (SP, st, le, cv, prov)
    if len(raw) != len(s["stations"]):
        return None
    L = float(np.linalg.norm(np.ptp(np.array([p for (_, _, le, cv, _) in raw.values() for p in (le, le + cv)]), axis=0))) or 1.0

    stations = {}
    for sid, (SP, st, le, cv, prov) in raw.items():
        c = float(np.linalg.norm(cv))
        if not c > REL_TOL * L:
            out.append(diag("fatal", "DEGENERATE_CHORD", SP, f"station {sid!r}: chord {c:.3g} m <= {REL_TOL:g} L",
                            "LE and TE reference points coincide or the chord is not positive"))
            continue
        e = cv / c
        along = float(e @ fs)
        if along <= 0:
            out.append(diag("fatal", "INVERTED_SECTION", SP, f"station {sid!r}: the trailing edge is not downstream of the "
                            "leading edge (inconsistent LE/TE point ordering)", "swap the LE and TE references"))
            continue
        lat = np.cross(np.array([0.0, 0.0, 1.0]), fs)
        lat = lat / np.linalg.norm(lat)
        up = np.cross(fs, lat)
        yaw = float(np.arctan2(e @ lat, along))
        twist = float(np.arctan2(-(e @ up), along))                 # nose-up positive (TE below LE)
        prov["yaw_rad"], prov["twist_rad"] = yaw, twist
        if "te" in st:
            if abs(yaw) <= ANGLE_TOL and abs(twist) <= ANGLE_TOL:
                prov["regularised"] = {"residual_angle_rad": max(abs(yaw), abs(twist)),
                                       "rule": "chord rebuilt along the free stream with the projected length (angle <= 1e-9 rad)"}
                cv = (c * along) * fs if not np.array_equal(fs, np.array([1.0, 0.0, 0.0])) else np.array([c * along, 0.0, 0.0])
            else:
                if abs(twist) > ANGLE_TOL:
                    out.append(diag("unsupported", "TWISTED_SECTION", SP, f"station {sid!r}: section twist "
                                    f"{np.degrees(twist):.6g} deg (TE z differs from LE z); represented, not supported by the "
                                    "planar DLM", "the current DLM requires untwisted planar surfaces"))
                if abs(yaw) > ANGLE_TOL:
                    out.append(diag("unsupported", "NON_STREAMWISE_CHORD", SP, f"station {sid!r}: chord yawed "
                                    f"{np.degrees(yaw):.6g} deg from the free stream; panel side edges would not be streamwise"))
        br, ok = [], True
        brk = st.get("chord_breaks", default_breaks)
        if len(brk) != nb - 1:
            out.append(diag("fatal", "BREAK_COUNT", f"{SP}/chord_breaks", f"station {sid!r}: {len(brk)} chord breaks for {nb} bands"))
            continue
        for q, b in enumerate(brk):
            if isinstance(b, dict):
                p, bprov = _point(b, f"{SP}/chord_breaks/{q}", frames, aero_frame, default_frame, sources, out)
                if p is None:
                    ok = False
                    continue
                cvec = cv
                f = float((p - le) @ cvec / (cvec @ cvec))
                off = float(np.linalg.norm(p - (le + f * cvec)))
                bprov.update({"fraction": f, "distance_to_chord_m": off})
                prov.setdefault("breaks", []).append(bprov)
                if off > POINT_ON_CHORD_TOL * L:
                    out.append(diag("fatal", "HINGE_OFF_CHORD", f"{SP}/chord_breaks/{q}",
                                    f"station {sid!r}: break point is {off:.3g} m from the station chord line (> 1e-6 L)",
                                    "select a point on the reference-surface chord (mean surface for solid models)"))
                    ok = False
                br.append(f)
            else:
                br.append(float(b))
        if not ok:
            continue
        full = np.concatenate([[0.0], br, [1.0]])
        if not np.all(np.diff(full) > 0):
            out.append(diag("fatal", "BREAKS_INVALID", f"{SP}/chord_breaks", f"station {sid!r}: chord breaks {br} are not strictly "
                            "increasing inside (0, 1)"))
            continue
        stations[sid] = Station(sid, np.asarray(le, float), np.asarray(cv, float), np.asarray(br, float), prov)
    if len(stations) != len(raw):
        return None

    chain = _chain(s, stations, P, out)
    if chain is None:
        return None
    order, segs = chain
    idx = {sid: k for k, sid in enumerate(order)}
    st_list = [stations[sid] for sid in order]
    segments = []
    for g, rev in segs:
        a, b = g["stations"]
        i0, i1 = (idx[b], idx[a]) if rev else (idx[a], idx[b])
        segments.append(Segment(g["id"], i0, i1, int(g["n_span"]), g["span_spacing"], rev))
    # spanwise monotonicity / orientation (AeroMesh: left to right, y increasing)
    bad = False
    for sg in segments:
        A, B = st_list[sg.i0], st_list[sg.i1]
        d = B.le - A.le
        SP = f"{P}/segments/{gids.index(sg.id)}"
        if np.linalg.norm(d) <= REL_TOL * L:
            out.append(diag("fatal", "DEGENERATE_SEGMENT", SP, f"segment {sg.id!r}: coincident stations {A.id!r}, {B.id!r}"))
            bad = True
        elif d[1] < -REL_TOL * L:
            out.append(diag("fatal", "SPANWISE_FOLD", SP, f"segment {sg.id!r} runs inboard (Δy = {d[1]:.4g} m) along the "
                            "root -> tip chain: inconsistent station ordering / folded surface"))
            bad = True
        elif d[1] <= REL_TOL * L:
            out.append(diag("fatal", "UNSUPPORTED_ORIENTATION", SP, f"segment {sg.id!r} has no spanwise (y) extent: vertical "
                            "or streamwise-aligned surfaces cannot be panelled left to right", "vertical surfaces are not "
                            "supported by the current mesher / DLM"))
            bad = True
        else:
            dih = float(np.arctan2(d[2], d[1]))
            if abs(dih) > ANGLE_TOL:
                out.append(diag("unsupported", "NONPLANAR_SURFACE", SP, f"segment {sg.id!r}: dihedral {np.degrees(dih):.6g} deg; "
                                "represented, but nonplanar / non-horizontal DLM configurations are not verified"))
    if bad:
        return None
    cs_list = []
    for q, c in enumerate(s.get("control_surfaces", [])):
        CP = f"{P}/control_surfaces/{q}"
        a, b = c["stations"]
        if a not in idx or b not in idx:
            out.append(diag("fatal", "CONTROL_EXTENT_INVALID", CP, f"control surface {c['id']!r}: stations {a!r}, {b!r} not on the chain"))
            continue
        i0, i1 = sorted((idx[a], idx[b]))
        if i0 == i1:
            out.append(diag("fatal", "CONTROL_EXTENT_INVALID", CP, f"control surface {c['id']!r}: zero spanwise extent"))
            continue
        if not 0 <= c["hinge_break"] < nb - 1:
            out.append(diag("fatal", "HINGE_BREAK_INVALID", CP, f"control surface {c['id']!r}: hinge_break {c['hinge_break']} is not "
                            f"a band boundary (0..{nb - 2})"))
            continue
        ax = None
        if "hinge_axis" in c:
            pts = [_point(r, f"{CP}/hinge_axis/{m}", frames, aero_frame, default_frame, sources, out)[0] for m, r in enumerate(c["hinge_axis"])]
            if any(p is None for p in pts):
                continue
            ax = pts if idx[a] <= idx[b] else pts[::-1]
        cs_list.append(ControlSurface(c["id"], c["type"], s["id"], i0, i1, int(c["hinge_break"]), ax, c.get("description", "")))
    cids = [c["id"] for c in s.get("control_surfaces", [])]
    for d in sorted({x for x in cids if cids.count(x) > 1}):
        out.append(diag("fatal", "DUPLICATE_ID", f"{P}/control_surfaces", f"duplicate control-surface id {d!r}"))
    if any(d["level"] == "fatal" for d in out[n0:]):
        return None
    used = {sg.i0 for sg in segments} | {sg.i1 for sg in segments}
    rs = s.get("reference_surface", {"definition": "planform", "note": "thin lifting surface (DLM mean surface)"})
    return Surface(s["id"], s.get("role", "wing"), st_list, segments, [dict(b) for b in bands], fs, rs, cs_list, "segmented") \
        if len(used) == len(st_list) else None


def _chain(s, stations, P, out):
    """Order segments into one root -> tip chain (root = chain end with the smaller aero y). Returns (station order,
    [(segment spec, reversed)]) or None with a fatal diagnostic."""
    adj: dict[str, list] = {k: [] for k in stations}
    for q, g in enumerate(s["segments"]):
        a, b = g["stations"]
        if a not in stations or b not in stations:
            out.append(diag("fatal", "STATION_UNKNOWN", f"{P}/segments/{q}", f"segment {g['id']!r} references unknown station(s)"))
            return None
        if a == b:
            out.append(diag("fatal", "DEGENERATE_SEGMENT", f"{P}/segments/{q}", f"segment {g['id']!r} joins station {a!r} to itself"))
            return None
        adj[a].append((g, b, False))
        adj[b].append((g, a, True))
    unused = sorted(k for k, v in adj.items() if not v)
    if unused:
        out.append(diag("fatal", "DISCONNECTED_SEGMENTS", f"{P}/stations", f"stations not used by any segment: {unused}"))
        return None
    if any(len(v) > 2 for v in adj.values()):
        out.append(diag("fatal", "BRANCHED_SEGMENTS", f"{P}/segments", "a station joins more than two segments (branched surface)",
                        "model each branch as its own surface"))
        return None
    ends = sorted(k for k, v in adj.items() if len(v) == 1)
    if len(ends) != 2:
        out.append(diag("fatal", "DISCONNECTED_SEGMENTS", f"{P}/segments", "segments do not form a single open chain (gap or loop)"))
        return None
    root = min(ends, key=lambda k: (stations[k].le[1], stations[k].le[2], k))
    order, segs, prev, cur = [root], [], None, root
    while True:
        nxt = [(g, o, r) for (g, o, r) in adj[cur] if o != prev]
        if not nxt:
            break
        g, o, r = nxt[0]
        segs.append((g, r))
        prev, cur = cur, o
        order.append(cur)
    if len(order) != len(stations):
        out.append(diag("fatal", "DISCONNECTED_SEGMENTS", f"{P}/segments", "segments form several disconnected chains (gap)"))
        return None
    return order, segs
