"""M10.1 API of the FEM viewer and the FEM-DLM preprocessor (dispatched by tools/gui/server.py).

GET  /api/fem/sources                          import specifications, decks and saved GUI projects (nothing is loaded)
POST /api/fem/model     {source}               full FE mesh: nodes (deck ids), elements, faces, edges, sets, modes list
POST /api/fem/mode      {source, mode}         modal translations at every deck node (no interpolation)
POST /api/fem/clip      {source, axis, op, value}   faces of the elements kept by a clipping plane (solids: exposed faces)
POST /api/fem/node      {source, id}           node: deck / canonical coordinates, corner or midside, elements, node sets
POST /api/fem/element   {source, id}           element: type, corner and midside nodes, element sets
POST /api/fem/column    {source, id, normal?}  through-thickness node group of a node (explicit mean-surface centroid)
POST /api/prep/new      {source, id, title}    a fresh recipe (nothing written)
POST /api/prep/frame    {source, root_le, root_te, tip_le}   suggested import frame from three nodes (not applied)
POST /api/prep/import   {id, inp, frd?, dat?, length_unit, mass_unit, frame?, modes?}  new M9.2 import specification in
                                               work/gui/drafts/<id>/ (validated by loading it)
POST /api/prep/build    {project, stages?}     documents in work/gui/drafts/<id>/ + M9.2 / M9.3 / M9.4 / M9.5 checks
POST /api/prep/save     {project, confirm_overwrite, accept_incomplete, base_revision}   cases/gui_projects/<id>/ (never anything else)
POST /api/prep/open     {path}                 reopen + rebuild + reproducibility comparison
"""
from __future__ import annotations

from . import fem as FEM
from . import prep as PREP

STAGES = ("structure", "interface", "geometry", "coupling", "case")

class ApiError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message if message.startswith(f"{code}: ") else f"{code}: {message}")


def _src(b: dict) -> dict:
    s = (b or {}).get("source")
    if not isinstance(s, dict):
        raise ApiError("BAD_REQUEST", "source: {spec: path} or {inp: path, length_unit, frame}")
    return s


def _int(b, k):
    try:
        return int(b[k])
    except (KeyError, TypeError, ValueError):
        raise ApiError("BAD_REQUEST", f"{k} must be an integer") from None


def route(method: str, parts: list, body: dict | None):
    """parts after 'api' (e.g. ['fem', 'model']); returns (status, payload) or None if not an M10.1 route."""
    b = body or {}
    try:
        if method == "GET" and parts == ["fem", "sources"]:
            return 200, {"specs": FEM.import_specs(), "decks": FEM.decks(), "projects": PREP.list_projects()}
        if method != "POST" or len(parts) != 2 or parts[0] not in ("fem", "prep"):
            return None
        grp, op = parts
        if grp == "fem":
            m = FEM.load(_src(b))
            if op == "model":
                return 200, FEM.payload(m)
            if op == "mode":
                return 200, FEM.mode_payload(m, _int(b, "mode"))
            if op == "clip":
                return 200, FEM.clipped_faces(m, b.get("axis"), b.get("op"), b.get("value"))
            if op == "node":
                return 200, FEM.node_info(m, _int(b, "id"))
            if op == "element":
                return 200, FEM.element_info(m, _int(b, "id"))
            if op == "column":
                return 200, FEM.through_thickness_group(m, _int(b, "id"), b.get("normal") or (0.0, 0.0, 1.0))
            return None
        if op == "new":
            return 200, PREP.new_project(_src(b), str(b.get("id") or "new_project"), str(b.get("title") or ""))
        if op == "frame":
            m = FEM.load(_src(b))
            return 200, PREP.frame_from_nodes(m, _int(b, "root_le"), _int(b, "root_te"), _int(b, "tip_le"))
        if op == "import":
            return 200, PREP.draft_import(b)
        if op == "build":
            prj = b.get("project")
            if not isinstance(prj, dict):
                raise ApiError("BAD_REQUEST", "project recipe missing")
            st = b.get("stages")
            if st is None:
                return 200, PREP.build(prj)
            if not isinstance(st, list) or not st or not set(st) <= set(STAGES):
                raise ApiError("BAD_REQUEST", f"stages: a non-empty subset of {STAGES}")
            return 200, PREP.build(prj, stages=tuple(st))
        if op == "save":
            prj = b.get("project")
            if not isinstance(prj, dict):
                raise ApiError("BAD_REQUEST", "project recipe missing")
            rev = b.get("base_revision")
            if rev is not None and not isinstance(rev, str):
                raise ApiError("BAD_REQUEST", "base_revision: text or null")
            return 200, PREP.save(prj, confirm_overwrite=b.get("confirm_overwrite") is True, accept_incomplete=b.get("accept_incomplete") is True,
                                  base_revision=rev)
        if op == "open":
            return 200, PREP.open_project(str(b.get("path", "")))
        return None
    except FEM.FemError as e:
        raise ApiError(e.code, str(e)) from None
    except PREP.PrepError as e:
        raise ApiError(e.problems[0]["code"] if e.problems else "PREP", str(e)) from None
