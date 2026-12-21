"""M10.1 full finite-element mesh for display and selection (read-only; reuses the M9.2 CalculiX readers).

Sources (never a second parser):
  * an M9.2 import specification (``aerocase-calculix-import/1``): the deck (.inp) is read with
    ``aerocase.calculix_io.read_inp``; the modes come from ``aerocase.importers.import_calculix`` (checksums, deck/.frd
    consistency and the normalisation evidence are checked by the importer, unchanged);
  * a deck only (``{"inp", "length_unit", "frame"}``): mesh topology and geometry, no modal data (coupling impossible).

Coordinates: the CANONICAL structural frame of the import, p_c = o + R (L p_native) (modaldata.frame_from_spec; the same
transform the importer applies to the modes). Node identity is always the deck node id; display arrays index the
sorted node ids (``node_ids[k]``), never invented numbering.

Display topology (exact node use, display approximation stated):
  quad8 (S8, S8R, M3D8, CPS8): each element is one face; its boundary is the 8-node ring c1 m12 c2 m23 c3 m34 c4 m41
        (CalculiX deck order 0 4 1 5 2 6 3 7); the curved quadratic edges are drawn as two straight segments through
        the midside node, the face as a flat polygon through all 8 nodes.
  hex20 (C3D20, C3D20R): the 6 faces of every element are 8-node quads (aerocase.femesh.HEX20_FACES). A face is
        EXTERNAL when its 4 corner nodes occur in exactly one element; a face shared by two elements is internal and
        never drawn as surface. Shared faces must also share their 4 midside nodes (otherwise NONCONFORMING_FACE).
        External faces are oriented outward (normal away from the element's corner centroid). Edges: the 12
        quadratic element edges (corner - midside - corner). A C3D20R element is never drawn as an 8-node brick:
        every face and edge passes through its midside nodes.
Other element families of the deck are reported (count, type), never silently dropped.
"""
from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import data as D
from . import modal_display as MD

ROOT = D.ROOT
DISPLAY_FAMILIES = {"quad8": "8-node quadratic shell / membrane (S8, S8R, M3D8, CPS8)",
                    "hex20": "20-node quadratic solid (C3D20, C3D20R)"}
N_CORNER = {"quad8": 4, "hex20": 8}
QUAD8_RING = (0, 4, 1, 5, 2, 6, 3, 7)
QUAD8_EDGES = ((0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0))
HEX20_EDGES = ((0, 8, 1), (1, 9, 2), (2, 10, 3), (3, 11, 0), (4, 12, 5), (5, 13, 6), (6, 14, 7), (7, 15, 4),
               (0, 16, 4), (1, 17, 5), (2, 18, 6), (3, 19, 7))
RENDER_FACE_WARN = 60000           # Canvas 2D renderer: above this many drawn faces interaction becomes slow (warned)
LABEL_LIMIT = 400                  # the viewer never draws more node / element labels at once
DISPLAY_NOTE = ("display: 8-node faces are drawn as flat polygons through all 8 nodes and quadratic edges as two "
                "segments through the midside node (exact node positions, piecewise-linear between them)")


class FemError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def _hex20_faces():
    from aerocase.femesh import HEX20_FACES
    return HEX20_FACES


def ring_of(face8) -> tuple:
    """8-node quad (corners 0-3, midsides 4-7 in femesh order) -> boundary ring c0 m01 c1 m12 c2 m23 c3 m30."""
    f = face8
    return (f[0], f[4], f[1], f[5], f[2], f[6], f[3], f[7])


@dataclass
class FemModel:
    key: str
    source: dict
    node_ids: np.ndarray                  # (n,) sorted deck node ids
    xyz: np.ndarray                       # (n, 3) canonical frame [m]
    xyz_native: np.ndarray                # (n, 3) deck coordinates [deck length unit]
    transform: dict                       # {"rotation", "origin_m", "length_factor"}: p_c = o + R (L p_n)
    families: dict                        # family -> {"ids", "conn" (node index), "types"}
    unsupported: dict                     # family -> {"count", "types"}
    node_kind: np.ndarray                 # (n,) 0 corner, 1 midside, 2 both (non-conforming), 3 unused
    constrained: np.ndarray               # (n,) bool, translations 1-3 fixed by *BOUNDARY
    nsets: dict
    elsets: dict
    edges: np.ndarray                     # (ne, 3) node index (corner, midside, corner)
    faces: dict                           # external / shell faces: {"ring" (nf, 8), "elem" (nf,), "local" (nf,), "family" (nf,)}
    diagnostics: list = field(default_factory=list)
    modes: dict | None = None             # {"mode_id", "freq_hz", "translation" (n, 3, m), "dataset", ...} or None
    modes_note: str = ""
    dataset: object = None                # the M9.2 ModalDataset (in memory only; used by the preprocessor)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    def index(self, ids) -> np.ndarray:
        ids = np.asarray(ids, np.int64)
        pos = np.searchsorted(self.node_ids, ids)
        ok = (pos < len(self.node_ids)) & (self.node_ids[np.minimum(pos, len(self.node_ids) - 1)] == ids)
        if not ok.all():
            raise FemError("UNKNOWN_NODE", f"node ids not in the model: {ids[~ok][:5].tolist()}")
        return pos

    def element_centroids(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(element ids, family index, corner centroid (ne, 3)) over the displayed families."""
        ids, fam, cen = [], [], []
        for k, (f, d) in enumerate(sorted(self.families.items())):
            ids.append(d["ids"])
            fam.append(np.full(len(d["ids"]), k))
            cen.append(self.xyz[d["conn"][:, :N_CORNER[f]]].mean(axis=1))
        if not ids:
            return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
        return np.concatenate(ids), np.concatenate(fam), np.vstack(cen)


def diag(level: str, code: str, message: str) -> dict:
    return {"level": level, "code": code, "message": message}


# ------------------------------------------------------------------------------------------------ topology
def shell_faces(conn: np.ndarray) -> np.ndarray:
    """quad8 connectivity (node index, deck order) -> (ne, 8) rings."""
    return conn[:, QUAD8_RING]


def hex20_faces(conn: np.ndarray, xyz: np.ndarray, keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """External faces of hex20 elements (optionally only the elements with keep[e]).

    Returns (rings (nf, 8) node index, element index (nf,), local face number (nf,), diagnostics). A face is external
    when its 4 corner nodes belong to exactly one kept element; shared faces must share their midside nodes.
    """
    F = np.array(_hex20_faces())                                       # (6, 8): corners 0-3, midsides 4-7
    el = np.arange(len(conn)) if keep is None else np.flatnonzero(keep)
    if not len(el):
        return np.zeros((0, 8), int), np.zeros(0, int), np.zeros(0, int), []
    faces = conn[el][:, F]                                             # (ne, 6, 8)
    nf = faces.reshape(-1, 8)
    e_of = np.repeat(el, 6)
    loc = np.tile(np.arange(6), len(el))
    ck = np.sort(nf[:, :4], axis=1)
    mk = np.sort(nf[:, 4:], axis=1)
    _u, inv, cnt = np.unique(ck, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    dg = []
    if np.any(cnt > 2):
        dg.append(diag("error", "FACE_SHARED_BY_MORE_THAN_TWO", f"{int((cnt > 2).sum())} faces are shared by more than two "
                       "elements (invalid solid topology)"))
    shared = np.flatnonzero(cnt[inv] == 2)
    if len(shared):
        o = np.argsort(inv[shared], kind="stable")
        a, b = shared[o][0::2], shared[o][1::2]
        bad = np.any(mk[a] != mk[b], axis=1)
        if bad.any():
            dg.append(diag("error", "NONCONFORMING_FACE", f"{int(bad.sum())} shared faces have different midside nodes in the "
                           f"two elements (e.g. elements at local faces {int(loc[a[bad][0]])}/{int(loc[b[bad][0]])})"))
    ext = np.flatnonzero(cnt[inv] == 1)
    rings = np.array([ring_of(f) for f in nf[ext]], int).reshape(-1, 8)
    # outward orientation: face normal (diagonal cross product) away from the element's corner centroid
    if len(rings):
        P = xyz[rings]
        n = np.cross(P[:, 4] - P[:, 0], P[:, 6] - P[:, 2])
        cen = xyz[conn[e_of[ext]][:, :8]].mean(axis=1)
        d = P[:, ::2].mean(axis=1) - cen
        flip = np.einsum("ij,ij->i", n, d) < 0
        rings[flip] = rings[flip][:, [0, 7, 6, 5, 4, 3, 2, 1]]
    return rings, e_of[ext], loc[ext], dg


def edges_of(family: str, conn: np.ndarray) -> np.ndarray:
    """Unique quadratic edges (corner, midside, corner) as node index triples."""
    E = np.array(QUAD8_EDGES if family == "quad8" else HEX20_EDGES)
    e = conn[:, E].reshape(-1, 3)
    key = np.sort(e[:, [0, 2]], axis=1)
    _u, first = np.unique(key, axis=0, return_index=True)
    return e[np.sort(first)]


def node_kinds(n: int, families: dict) -> tuple[np.ndarray, list]:
    corner = np.zeros(n, bool)
    mid = np.zeros(n, bool)
    for f, d in families.items():
        c = N_CORNER[f]
        corner[d["conn"][:, :c].ravel()] = True
        mid[d["conn"][:, c:].ravel()] = True
    kind = np.full(n, 3, np.int8)
    kind[corner] = 0
    kind[mid] = 1
    both = corner & mid
    kind[both] = 2
    dg = []
    if both.any():
        dg.append(diag("error", "CORNER_AND_MIDSIDE", f"{int(both.sum())} nodes are a corner of one element and a midside node "
                       "of another (non-conforming quadratic mesh)"))
    return kind, dg


# ------------------------------------------------------------------------------------------------ loading
def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _resolve(base: Path, rel: str) -> Path:
    q = Path(rel)
    return q if q.is_absolute() else (base / q).resolve()


def check_project_path(rel: str, suffixes: tuple) -> Path:
    """A project-relative path supplied by the browser: inside the repository, an allowed suffix, an existing file."""
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise FemError("BAD_PATH", "empty path")
    p = D.path_of(rel).resolve()
    if not D.WS.inside(p):                             # the application tree or the workspace's writable trees
        raise FemError("BAD_PATH", f"{rel!r} is outside the project")
    if not any(p.name.lower().endswith(s) for s in suffixes):
        raise FemError("BAD_PATH", f"{rel!r}: expected {suffixes}")
    if not p.is_file():
        raise FemError("FILE_MISSING", f"{rel} does not exist")
    return p


def import_specs() -> list[dict]:
    """M9.2 CalculiX import specifications in the project (cases/**) with file availability; nothing is imported."""
    out = []
    for p in _case_files("*.calculix.json"):
        try:
            spec = json.loads(p.read_text(encoding="utf-8"))
        except ValueError as e:
            out.append({"path": D.rel(p), "error": f"not JSON: {e}"})
            continue
        if spec.get("schema") != "aerocase-calculix-import/1":
            continue
        files = {}
        for role, rec in spec.get("files", {}).items():
            q = _resolve(p.parent, rec["path"])
            files[role] = {"path": D.rel(q), "exists": q.is_file(), "sha256": rec.get("sha256")}
        out.append({"path": D.rel(p), "id": spec.get("dataset", {}).get("id"),
                    "model": spec.get("dataset", {}).get("structural_model_id"), "units": spec.get("units"),
                    "framed": "frame" in spec, "files": files,
                    "modes_available": files.get("frd", {}).get("exists", False),             # import source (.frd)
                    "display_modes": "frd" if files.get("frd", {}).get("exists") else "compact" if MD.find(ROOT, spec) else None,
                    "deck_available": files.get("inp", {}).get("exists", False)})
    return out


def decks() -> list[str]:
    """CalculiX decks (.inp) under fem/ and cases/ (candidates for a deck-only model or a new import)."""
    out = []
    out += [D.rel(p) for p in sorted((ROOT / "fem").rglob("*.inp"))]
    out += [D.rel(p) for p in _case_files("*.inp")]
    return out


def _case_files(pattern: str) -> list[Path]:
    """Files under cases/: the application's cases and, in a separate workspace (M10.4), the user's saved projects
    instead of the bundled example copies (development: one tree, unchanged)."""
    if not D.WS.separate():
        return sorted((ROOT / "cases").rglob(pattern))
    app = [p for p in (ROOT / "cases").rglob(pattern) if "gui_projects" not in p.relative_to(ROOT / "cases").parts[:1]]
    return sorted(app) + sorted((D.WORKSPACE / "cases" / "gui_projects").rglob(pattern))


def _families(inp, nidx) -> tuple[dict, dict]:
    fams, uns = {}, {}
    for f, d in inp.elements.items():
        if f in DISPLAY_FAMILIES:
            fams[f] = {"ids": np.asarray(d["ids"], int), "conn": nidx(np.asarray(d["conn"], int)), "types": sorted(d["types"])}
        else:
            uns[f] = {"count": int(len(d["ids"])), "types": sorted(d["types"])}
    return fams, uns


def _build(key: str, source: dict, inp, R, o, L, modes, modes_note, extra_diag) -> FemModel:
    from aerocase.calculix_io import constrained_nodes
    ids = np.asarray(inp.node_ids, np.int64)
    order = np.argsort(ids)
    ids = ids[order]
    nat = np.asarray(inp.coords, float)[order]
    xyz = (L * nat) @ R.T + o
    pos = {int(n): k for k, n in enumerate(ids.tolist())}
    nidx = np.vectorize(lambda n: pos[int(n)], otypes=[np.int64])
    fams, uns = _families(inp, nidx)
    dg = list(extra_diag)
    for f, u in uns.items():
        dg.append(diag("unsupported", "ELEMENT_FAMILY_NOT_DISPLAYED", f"{u['count']} elements of family {f} ({', '.join(u['types'])}) "
                       "are NOT displayed: only S8/S8R and C3D20/C3D20R are supported by the viewer"))
    if not fams:
        dg.append(diag("error", "NO_DISPLAYABLE_ELEMENTS", "the deck has no S8/S8R or C3D20/C3D20R elements"))
    kind, d2 = node_kinds(len(ids), fams)
    dg += d2
    rings, elem, loc, famcol, edges = [], [], [], [], []
    for k, (f, d) in enumerate(sorted(fams.items())):
        if f == "quad8":
            r = shell_faces(d["conn"])
            rings.append(r)
            elem.append(np.arange(len(r)))
            loc.append(np.zeros(len(r), int))
        else:
            r, e, lc, d3 = hex20_faces(d["conn"], xyz)
            dg += d3
            rings.append(r)
            elem.append(e)
            loc.append(lc)
        famcol.append(np.full(len(rings[-1]), k))
        edges.append(edges_of(f, d["conn"]))
    faces = {"ring": np.vstack(rings) if rings else np.zeros((0, 8), int),
             "elem": np.concatenate(elem) if elem else np.zeros(0, int),
             "local": np.concatenate(loc) if loc else np.zeros(0, int),
             "family": np.concatenate(famcol) if famcol else np.zeros(0, int)}
    if len(faces["ring"]) > RENDER_FACE_WARN:
        dg.append(diag("warning", "LARGE_MESH", f"{len(faces['ring'])} faces exceed the practical limit of the Canvas renderer "
                       f"({RENDER_FACE_WARN}); everything is drawn, interaction will be slow - use wireframe or clipping"))
    con = set(constrained_nodes(inp).tolist()) if inp.boundary else set()
    nsets = {k: np.asarray(v, int) for k, v in inp.nsets.items()}
    elsets = {k: np.asarray(v, int) for k, v in inp.elsets.items()}
    return FemModel(key=key, source=source, node_ids=ids, xyz=xyz, xyz_native=nat,
                    transform={"rotation": R.tolist(), "origin_m": o.tolist(), "length_factor": float(L),
                               "rule": "p_canonical = o + R (L p_native)"},
                    families=fams, unsupported=uns, node_kind=kind, constrained=np.array([int(n) in con for n in ids]),
                    nsets=nsets, elsets=elsets, edges=np.vstack(edges) if edges else np.zeros((0, 3), int), faces=faces,
                    diagnostics=dg, modes=modes, modes_note=modes_note)


def _modes_from_dataset(ds, ids: np.ndarray, R, o, L, xyz) -> tuple[dict | None, str, list]:
    """Map the imported modal dataset onto the deck nodes; exact (same node ids), never interpolated."""
    pos = {int(n): k for k, n in enumerate(ds.point_id.tolist())}
    have = np.array([int(n) in pos for n in ids])
    dg = []
    if not have.all():
        note = (f"modal data exist at {int(have.sum())} of {len(ids)} deck nodes: full-mesh mode shapes are NOT shown (no "
                "displacement is extrapolated to nodes without results)")
        return None, note, [diag("warning", "MODES_INCOMPLETE", note)]
    k = np.array([pos[int(n)] for n in ids])
    dev = float(np.abs(ds.xyz[k] - xyz).max()) if len(k) else 0.0
    if dev > 1e-9 * max(1.0, float(np.abs(xyz).max())):
        note = f"imported node coordinates differ from the deck by {dev:.3g} m: full-mesh mode shapes are not shown"
        return None, note, [diag("error", "MODES_FRAME_MISMATCH", note)]
    m = {"mode_id": [int(x) for x in ds.mode_id], "freq_hz": [float(x) for x in ds.freq_hz], "translation": ds.translation[k],
         "dataset_id": ds.meta.get("id"), "normalization_status": ds.meta.get("normalization", {}).get("status")
         if isinstance(ds.meta.get("normalization"), dict) else None,
         "frame": "canonical structural frame of the import (vectors rotated by R)", "max_coordinate_deviation_m": dev}
    return m, (f"{len(m['mode_id'])} modes from the modal import at every deck node (same node ids; deck vs import "
               f"coordinates differ by {dev:.2g} m)"), dg


@functools.lru_cache(maxsize=6)
def _load_spec_cached(path: str, key: tuple) -> FemModel:
    from aerocase import calculix_io as C
    from aerocase import importers
    from aerocase.modaldata import ModalImportError, frame_from_spec
    from aerocase import units
    p = Path(path)
    spec, base = importers.load_spec(p)
    if spec.get("schema") != "aerocase-calculix-import/1":
        raise FemError("SPEC", f"{D.rel(p)} is not an aerocase-calculix-import/1 specification")
    files = spec.get("files", {})
    if "inp" not in files:
        raise FemError("NO_DECK", f"{D.rel(p)} names no .inp deck: the full mesh topology needs the deck")
    ip = _resolve(base, files["inp"]["path"])
    if not ip.is_file():
        raise FemError("FILE_MISSING", f"deck {D.rel(ip)} not found (the full FE mesh cannot be shown; import workflow: "
                       "place the deck and its .frd as named in the specification)")
    sha = _sha(ip)
    if sha != files["inp"].get("sha256"):
        raise FemError("CHECKSUM", f"deck {D.rel(ip)}: sha256 {sha[:12]}... differs from the specification")
    try:
        inp = C.read_inp(ip)
    except C.CalculixFormatError as e:
        raise FemError("FORMAT", str(e)) from None
    R, o = frame_from_spec(spec.get("frame"))
    L = units.factor(spec["units"]["length"], "length")
    src = {"kind": "import_spec", "spec": D.rel(p), "dataset_id": spec.get("dataset", {}).get("id"),
           "model": spec.get("dataset", {}).get("structural_model_id"), "units": spec["units"],
           "files": {r: {"path": D.rel(_resolve(base, f["path"])), "sha256": f.get("sha256"),
                         "exists": _resolve(base, f["path"]).is_file()} for r, f in files.items()}}
    modes, note, dg = None, "", []
    fp = _resolve(base, files["frd"]["path"]) if "frd" in files else None
    compact = None if fp is not None and fp.is_file() else MD.find(ROOT, spec)
    if compact:                                          # M13.2: exact compact copy of the .frd modes (display only)
        try:
            modes = MD.load(compact, spec, np.sort(np.asarray(inp.node_ids, np.int64)))
            note = (f"{len(modes['mode_id'])} modes at every deck node from the compact copy {MD.FOLDER}/{compact['file']} of the "
                    ".frd (identical values; display only: the coupling needs the .frd itself)")
            dg.append(diag("info", "MODES_COMPACT", note))
        except (MD.ModalDisplayError, OSError, ValueError, KeyError) as e:
            note = f"no modal data: the .frd is missing and its compact copy is not usable ({e})"
            dg.append(diag("error", "MODES_COMPACT_INVALID", note))
    elif fp is None or not fp.is_file():
        note = (f"no modal data: the .frd {'is not named' if fp is None else D.rel(fp) + ' is missing'} (mesh only; the "
                "coupling needs the modes)")
        dg.append(diag("warning", "NO_MODES", note))
    else:
        try:
            ds = importers.import_calculix(spec, base)
        except ModalImportError as e:
            note = "modal import failed: " + "; ".join(f"{q['code']}: {q['message']}" for q in e.problems)
            dg.append(diag("error", "MODAL_IMPORT_FAILED", note))
        else:
            ids = np.sort(np.asarray(inp.node_ids, np.int64))
            xyz = (L * np.asarray(inp.coords, float)[np.argsort(inp.node_ids)]) @ R.T + o
            modes, note, d2 = _modes_from_dataset(ds, ids, R, o, L, xyz)
            dg += d2
    m = _build(f"spec:{D.rel(p)}", src, inp, R, o, L, modes, note, dg)
    if modes is not None and not compact:
        m.dataset = ds
    return m


@functools.lru_cache(maxsize=6)
def _load_deck_cached(path: str, unit: str, frame_json: str, key: tuple) -> FemModel:
    from aerocase import calculix_io as C
    from aerocase import units
    from aerocase.modaldata import frame_from_spec
    from aerocase.frames import FrameError
    try:
        inp = C.read_inp(path)
    except C.CalculixFormatError as e:
        raise FemError("FORMAT", str(e)) from None
    fr = json.loads(frame_json) if frame_json else None
    try:
        R, o = frame_from_spec(fr)
        L = units.factor(unit, "length")
    except (FrameError, ValueError, KeyError) as e:
        raise FemError("FRAME", str(e)) from None
    src = {"kind": "deck", "inp": D.rel(Path(path)), "sha256": _sha(Path(path)), "length_unit": unit, "frame": fr}
    note = "deck only: no modal data (mesh geometry and LE/TE definition only; the coupling needs an imported .frd)"
    return _build(f"deck:{D.rel(Path(path))}", src, inp, R, o, L, None, note, [diag("info", "NO_MODES", note)])


def _file_key(p: Path) -> tuple:
    try:
        st = p.stat()
    except OSError:
        return (str(p), None)
    return (str(p), st.st_mtime_ns, st.st_size)


def _spec_key(p: Path) -> tuple:
    """Cache key of an import specification: the specification AND every file it names (deck, .frd, .dat), so a
    re-solved .frd or a replaced deck is never served from the cache (the deck checksum is checked on every load)."""
    key = [_file_key(p)]
    try:
        spec = json.loads(p.read_text(encoding="utf-8"))
        key += [_file_key(_resolve(p.parent, f["path"])) for _r, f in sorted((spec.get("files") or {}).items())
                if isinstance(f, dict) and isinstance(f.get("path"), str)]
        rec = MD.find(ROOT, spec)                   # M13.2
        key += [_file_key(rec["path"]), rec["sha256"]] if rec else [None]
    except (ValueError, OSError, FemError):
        pass                                        # the loader reports the malformed specification
    return tuple(key)


def load(source: dict) -> FemModel:
    """source: {"spec": project-relative import specification} or {"inp", "length_unit", "frame"}."""
    if "spec" in source:
        p = check_project_path(source["spec"], (".calculix.json",))
        return _load_spec_cached(str(p), _spec_key(p))
    if "inp" in source:
        p = check_project_path(source["inp"], (".inp",))
        unit = source.get("length_unit") or "m"
        return _load_deck_cached(str(p), unit, json.dumps(source.get("frame"), sort_keys=True) if source.get("frame") else "",
                                 D._mtime_key(p))
    raise FemError("SOURCE", "expected {'spec': ...} or {'inp': ...}")


# ------------------------------------------------------------------------------------------------ payloads
def summary(m: FemModel) -> dict:
    fam = {f: {"elements": int(len(d["ids"])), "types": d["types"], "description": DISPLAY_FAMILIES[f]}
           for f, d in m.families.items()}
    kind = m.node_kind
    return {"nodes": m.n_nodes, "corner_nodes": int((kind == 0).sum()), "midside_nodes": int((kind == 1).sum()),
            "unused_nodes": int((kind == 3).sum()), "families": fam, "unsupported": m.unsupported,
            "faces_drawn": int(len(m.faces["ring"])), "edges_drawn": int(len(m.edges)),
            "representation": ("solid (volume mesh; external faces shown)" if "hex20" in m.families else
                               "shell (mid-surface mesh)" if "quad8" in m.families else "none"),
            "complete_display": not m.unsupported and bool(m.families),
            "constrained_nodes": int(m.constrained.sum()), "modes": None if m.modes is None else len(m.modes["mode_id"])}


def payload(m: FemModel) -> dict:
    """Everything the viewer needs (JSON); coordinates in the canonical frame [m], node identity = deck node id."""
    eids, efam, _c = m.element_centroids()
    fams = sorted(m.families)
    return {
        "key": m.key, "source": m.source, "transform": m.transform, "summary": summary(m), "diagnostics": m.diagnostics,
        "display_note": DISPLAY_NOTE, "label_limit": LABEL_LIMIT,
        "nodes": {"id": m.node_ids.tolist(), "xyz": m.xyz.tolist(), "kind": m.node_kind.tolist(),
                  "constrained": m.constrained.tolist()},
        "families": fams,
        "elements": {"id": eids.tolist(), "family": efam.tolist(),
                     "conn": {f: m.families[f]["conn"].tolist() for f in fams},
                     "types": {f: m.families[f]["types"] for f in fams}},
        "faces": {k: v.tolist() for k, v in m.faces.items()},
        "edges": m.edges.tolist(),
        "nsets": {k: int(len(v)) for k, v in sorted(m.nsets.items())},
        "elsets": {k: int(len(v)) for k, v in sorted(m.elsets.items())},
        "modes": None if m.modes is None else [{"id": i, "freq_hz": f} for i, f in zip(m.modes["mode_id"], m.modes["freq_hz"])],
        "modes_note": m.modes_note,
    }


def mode_payload(m: FemModel, mode_id: int) -> dict:
    if m.modes is None:
        raise FemError("NO_MODES", m.modes_note or "no modal data")
    if mode_id not in m.modes["mode_id"]:
        raise FemError("UNKNOWN_MODE", f"mode {mode_id} not in {m.modes['mode_id']}")
    k = m.modes["mode_id"].index(mode_id)
    T = m.modes["translation"][:, :, k]
    return {"mode": mode_id, "freq_hz": m.modes["freq_hz"][k], "translation": T.tolist(), "frame": m.modes["frame"],
            "max_abs": float(np.abs(T).max()), "note": "actual modal translations at every deck node (unit modal mass); no "
            "interpolation or extrapolation"}


CLIP_OPS = {"le": np.less_equal, "ge": np.greater_equal}


def clipped_faces(m: FemModel, axis: str, op: str, value: float) -> dict:
    """Faces of the elements whose corner centroid satisfies x_axis (op) value: for solids the EXTERNAL faces of that
    element subset (the cut exposes interior faces), for shells the element faces."""
    if axis not in ("x", "y", "z") or op not in CLIP_OPS:
        raise FemError("BAD_CLIP", "axis x|y|z, op le|ge")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise FemError("BAD_CLIP", "value must be a number [m]") from None
    if not np.isfinite(value):
        raise FemError("BAD_CLIP", "value must be finite")
    a = "xyz".index(axis)
    rings, elem, loc, famcol, dg, gone = [], [], [], [], [], []
    kept = 0
    for k, f in enumerate(sorted(m.families)):
        d = m.families[f]
        cen = m.xyz[d["conn"][:, :N_CORNER[f]]].mean(axis=1)[:, a]
        keep = CLIP_OPS[op](cen, value)
        kept += int(keep.sum())
        gone += np.asarray(d["ids"])[~keep].tolist()
        if f == "quad8":
            e = np.flatnonzero(keep)
            r, lc = shell_faces(d["conn"][e]), np.zeros(len(e), int)
        else:
            r, e, lc, d3 = hex20_faces(d["conn"], m.xyz, keep)
            dg += d3
        rings.append(r)
        elem.append(e)
        loc.append(lc)
        famcol.append(np.full(len(r), k))
    return {"axis": axis, "op": op, "value": value, "elements_kept": kept, "elements_removed": gone, "diagnostics": dg,
            "faces": {"ring": np.vstack(rings).tolist() if rings else [], "elem": np.concatenate(elem).tolist() if elem else [],
                      "local": np.concatenate(loc).tolist() if loc else [], "family": np.concatenate(famcol).tolist() if famcol else []}}


def node_info(m: FemModel, node_id: int) -> dict:
    k = int(m.index([node_id])[0])
    elems = []
    for f in sorted(m.families):
        d = m.families[f]
        hit = np.flatnonzero((d["conn"] == k).any(axis=1))
        elems += [{"id": int(d["ids"][e]), "family": f, "position": int(np.flatnonzero(d["conn"][e] == k)[0])} for e in hit[:12]]
    sets = sorted(n for n, v in m.nsets.items() if node_id in set(v.tolist()))
    return {"id": int(node_id), "index": k, "xyz_m": m.xyz[k].tolist(), "native": m.xyz_native[k].tolist(),
            "native_unit": (m.source.get("units") or {}).get("length") or m.source.get("length_unit"),
            "kind": ["corner", "midside", "corner and midside (non-conforming)", "unused"][int(m.node_kind[k])],
            "constrained": bool(m.constrained[k]), "elements": elems, "node_sets": sets,
            "frame": "canonical structural frame of the import (p_c = o + R L p_native)"}


def element_info(m: FemModel, elem_id: int) -> dict:
    for f in sorted(m.families):
        d = m.families[f]
        hit = np.flatnonzero(d["ids"] == elem_id)
        if len(hit):
            e = int(hit[0])
            conn = d["conn"][e]
            return {"id": int(elem_id), "family": f, "description": DISPLAY_FAMILIES[f],
                    "nodes": m.node_ids[conn].tolist(), "corner_nodes": m.node_ids[conn[:N_CORNER[f]]].tolist(),
                    "midside_nodes": m.node_ids[conn[N_CORNER[f]:]].tolist(),
                    "elsets": sorted(n for n, v in m.elsets.items() if elem_id in set(v.tolist()))}
    raise FemError("UNKNOWN_ELEMENT", f"element {elem_id} is not a displayed element")


def through_thickness_group(m: FemModel, node_id: int, normal=(0.0, 0.0, 1.0), tol_rel: float = 1e-6) -> dict:
    """Nodes on the line through the node along the reference-surface normal (canonical frame), e.g. the column of a
    solid mesh. Used to place a reference point on the mean surface by an explicit centroid (M9.3 node_group)."""
    k = int(m.index([node_id])[0])
    try:
        nrm = np.asarray(normal, float).reshape(3)
    except (TypeError, ValueError):
        raise FemError("BAD_NORMAL", "normal: three numbers [nx, ny, nz]") from None
    nn = float(np.linalg.norm(nrm))
    if not np.isfinite(nn) or nn == 0.0:
        raise FemError("BAD_NORMAL", "normal: a finite, non-zero vector [nx, ny, nz]")
    nrm = nrm / nn
    d = m.xyz - m.xyz[k]
    off = d - np.outer(d @ nrm, nrm)
    size = float(np.linalg.norm(np.ptp(m.xyz, axis=0))) or 1.0
    hit = np.flatnonzero(np.linalg.norm(off, axis=1) <= tol_rel * size)
    hit = hit[np.argsort(m.xyz[hit] @ nrm)]
    c = m.xyz[hit].mean(axis=0)
    return {"node_ids": m.node_ids[hit].tolist(), "centroid_m": c.tolist(), "tolerance_m": tol_rel * size,
            "extent_along_normal_m": float(np.ptp(m.xyz[hit] @ nrm)) if len(hit) else 0.0,
            "rule": "nodes within tol_rel x model size of the line through the node along the normal; reduction = centroid"}
