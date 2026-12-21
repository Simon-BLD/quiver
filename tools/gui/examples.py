"""M11: example library for the GUI (read-only catalogue + copy of an example into the workspace).

  catalog()        examples/catalog.json of the APPLICATION tree (quiver-example-catalog/1), annotated per entry with
                   "installed" (its folder is present: the examples are an optional installer component) and "copy"
                   (the workspace copy, if one exists). A missing catalogue is not an error: the program works without
                   the examples ({"available": false}).
  copy(id)         copies a PUBLIC example folder to WORKSPACE/work/examples/<id>/ (installed examples are read-only and
                   are never run or edited in place). An existing copy is never replaced. Run files of the copy are
                   rewritten so that (a) paths that left the example folder still reach the same target (aero-matrix
                   store under work/, application files) and (b) the flutter output goes INTO the copy
                   (work/examples/<id>/output/<run id>). A marker QUIVER_EXAMPLE.json records the source tree SHA-256 and
                   the run files; tools/gui/data.py lists those runs in the catalogue (family "example").
  contents(e)      M13: what an entry contains, read from its run files only (never computed): per run the sweeps and
                   whether a stored result exists and where ("example" folder, "application" tree, or "local_work":
                   Git-excluded results produced on this machine, absent from a fresh installation), whether the aero-matrix sources exist, and a completeness class:
                   "complete" (every sweep has a stored result), "partial_results", "case_without_results",
                   "structural_only" (no flutter run file), "local_only" (third-party data, never distributed).
                   The workspace copy is annotated with "modified" (its tree, excluding output/ and the marker, differs
                   from the tree recorded at copy time; None for copies made before M13).
  copy(id, new_folder=True)  M13 (criterion X2): when a copy exists, a further copy goes to <id>-2, <id>-3, ... and its
                   run ids get the same suffix ("<run id>-2"), so that no run id of the GUI catalogue collides; an
                   existing copy (modified or not) is never touched. Further copies are listed as "other_copies".
Local-only catalogue entries (third-party data, never distributed) and referenced entries without a folder (AGARD
445.6: its frozen runs are already in the catalogue) cannot be copied. No numerical work is done here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import threading
import time
import uuid
from pathlib import Path

from gui import workspace as WS

ROOT = WS.ROOT
CATALOG = ROOT / "examples" / "catalog.json"
SCHEMA = "quiver-example-catalog/1"
MARKER = "QUIVER_EXAMPLE.json"
MARKER_SCHEMA = "quiver-example-copy/1"
COPY_SKIP = {"__pycache__"}
SAFE = re.compile(r"[^A-Za-z0-9_.-]+")
_COPY_LOCK = threading.Lock()                   # the GUI server is threaded: one copy at a time (review A F1)


class ExampleError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def copies_root() -> Path:
    return Path(WS.WORKSPACE) / "work" / "examples"


def copy_dir(example_id: str) -> Path:
    name = SAFE.sub("_", example_id)
    if name.strip(".") == "":                            # "." / ".." would leave work/examples (review A F5)
        raise ExampleError("UNKNOWN_EXAMPLE", f"{example_id!r} is not a valid example id")
    return copies_root() / name


def _load() -> dict | None:
    if not CATALOG.is_file():
        return None
    d = json.loads(CATALOG.read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA:
        raise ExampleError("EXAMPLE_CATALOG_SCHEMA", f"{CATALOG.name}: schema {d.get('schema')!r}, expected {SCHEMA!r}")
    return d


def _marker(example_id: str) -> dict | None:
    p = copy_dir(example_id) / MARKER
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _copy_tree_sha256(d: Path) -> str:
    """SHA-256 over (relative path, file SHA-256) of a copy, excluding results (output/) and the marker."""
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        rel = p.relative_to(d).as_posix()
        if not p.is_file() or rel == MARKER or rel.split("/")[0] == "output" or "__pycache__" in p.parts:
            continue
        h.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(p.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


def _inside(p: Path, folder: Path | None) -> bool:
    if folder is None:
        return False
    f = folder.resolve()
    return p.resolve() == f or f in p.resolve().parents


def _location(p: Path, folder: Path | None) -> str:
    """'example' (inside the example folder), 'local_work' (work/ or the workspace: produced on this machine, Git-
    excluded, not part of a distribution) or 'application' (elsewhere in the application tree)."""
    if _inside(p, folder):
        return "example"
    if _inside(p, ROOT / "work") or (Path(WS.WORKSPACE).resolve() != ROOT.resolve() and _inside(p, Path(WS.WORKSPACE))):
        return "local_work"
    return "application" if _inside(p, ROOT) else "local_work"


def _run_contents(run_file: Path, folder: Path | None) -> dict | None:
    try:
        run = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if run.get("schema") != "aerocase-flutter-run/1" or not isinstance(run.get("sweeps"), list):
        return None
    out_dir = (run_file.parent / str((run.get("output") or {}).get("dir", ""))).resolve()
    sweeps = []
    for s in run["sweeps"]:
        sid = s if isinstance(s, str) else (s or {}).get("id")
        rp = out_dir / f"{run.get('id')}__{sid}.flutter.npz"
        present = rp.is_file()
        sweeps.append({"id": sid, "result": present, "location": _location(rp, folder) if present else None})
    srcs = []
    for s in (run.get("aero_matrices") or {}).get("sources", []):
        p = s.get("path")
        if isinstance(p, str):
            t = Path(p) if Path(p).is_absolute() else (run_file.parent / p)
            srcs.append({"kind": s.get("kind"), "path": p, "present": t.exists()})
    return {"id": run.get("id"), "run_file": WS.rel_of(run_file), "sweeps": sweeps, "aero_matrix_sources": srcs,
            "compute_allowed": bool(((run.get("aero_matrices") or {}).get("compute") or {}).get("allowed"))}


def _completeness(runs: list[dict]) -> str:
    sw = [s for r in runs for s in r["sweeps"]]
    if not runs:
        return "structural_only"
    if sw and all(s["result"] for s in sw):
        return "complete"
    return "partial_results" if any(s["result"] for s in sw) else "case_without_results"


def contents(e: dict) -> dict:
    """M13: run / result / aero-matrix inventory of a catalogue entry (read-only; see the module docstring)."""
    if e.get("distribution") == "local_only":
        return {"class": "local_only", "runs": [],
                "note": "third-party data: never distributed; requires the user's own local copy (docs/local_benchmarks.md)"}
    folder = (ROOT / e["folder"]) if e.get("folder") else None
    runs = []
    for rel in e.get("projects", []):
        if rel.endswith(".run.json"):
            r = _run_contents(ROOT / rel, folder)
            if r is not None:
                runs.append(r)
    return {"class": _completeness(runs), "runs": runs}


def _copy_state(cd: Path, m: dict) -> dict:
    cr = [_run_contents(cd / r, cd) for r in m.get("runs", []) if isinstance(r, str)]
    cr = [r for r in cr if r is not None]
    return {"modified": None if not m.get("copy_tree_sha256") else _copy_tree_sha256(cd) != m["copy_tree_sha256"],
            "contents": {"class": _completeness(cr), "runs": cr}}


def catalog() -> dict:
    d = _load()
    if d is None:
        return {"available": False, "examples": [],
                "message": "The example library is not installed (optional component). The program works without it."}
    out = []
    for e in d["examples"]:
        e = dict(e)
        folder = e.get("folder")
        e["installed"] = bool(folder) and (ROOT / folder).is_dir()
        e["copyable"] = e["installed"] and e.get("distribution") == "public"
        try:
            m = _marker(e["id"]) if folder else None
        except ExampleError:
            m = None
        e["copy"] = ({"dir": WS.rel_of(copy_dir(e["id"])), "runs": m.get("runs", []), "copied_utc": m.get("copied_utc"),
                      "source_tree_sha256": m.get("source_tree_sha256"),
                      "source_changed": m.get("source_tree_sha256") != e.get("tree_sha256")} if m else None)
        if m:
            e["copy"].update(_copy_state(copy_dir(e["id"]), m))
            e["other_copies"] = []
            for mp in sorted(copies_root().glob(f"{copy_dir(e['id']).name}-*/{MARKER}")):
                try:
                    mm = json.loads(mp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if mm.get("schema") == MARKER_SCHEMA and mm.get("example_id") == e["id"]:
                    e["other_copies"].append(dict({"dir": WS.rel_of(mp.parent), "runs": mm.get("runs", []),
                                                   "copied_utc": mm.get("copied_utc")}, **_copy_state(mp.parent, mm)))
        e["contents"] = contents(e)
        out.append(e)
    return {"available": True, "title": d.get("title"), "note": d.get("note"), "examples": out}


def _entry(example_id: str) -> dict:
    d = _load()
    if d is None:
        raise ExampleError("EXAMPLES_NOT_INSTALLED", "the example library is not installed (optional component)")
    for e in d["examples"]:
        if e["id"] == example_id:
            return e
    raise ExampleError("UNKNOWN_EXAMPLE", f"{example_id!r} is not in the example catalogue")


def _rel_or_abs(target: Path, start: Path) -> str:
    try:
        return Path(os.path.relpath(target, start)).as_posix()
    except ValueError:                                   # different drives (Windows): an absolute path is still exact
        return Path(target).as_posix()


def _rewrite_run(src_run: Path, tmp_run: Path, dst_run: Path, src_folder: Path, dst_root: Path, suffix: str = "") -> dict:
    """Paths of the run file: inside the example folder -> unchanged (copied alongside); outside -> the same target
    expressed from the copy (work/ targets in the workspace, everything else in the application tree); output.dir ->
    into the copy. Paths are expressed from the FINAL place dst_run; the file is written to tmp_run (the copy is
    assembled in a temporary folder and then renamed). Returns the list of changes (old -> new) for the marker."""
    run = json.loads(src_run.read_text(encoding="utf-8"))
    changes = []
    if suffix and isinstance(run.get("id"), str):          # M13 X2: a further copy has its own run ids
        changes.append({"field": "id", "old": run["id"], "new": run["id"] + suffix})
        run["id"] = run["id"] + suffix
    src_folder_r = src_folder.resolve()

    def fix(p: str) -> str:
        if Path(p).is_absolute():
            return p
        tgt = (src_run.parent / p).resolve()
        if tgt == src_folder_r or src_folder_r in tgt.parents:
            return p
        new = _rel_or_abs(WS.path_of(WS.rel_of(tgt)), dst_run.parent)
        if new != p:
            changes.append({"field": "path", "old": p, "new": new})
        return new

    for k in ("case", "coupling"):
        if isinstance(run.get(k), str):
            run[k] = fix(run[k])
    for s in (run.get("aero_matrices") or {}).get("sources", []):
        if isinstance(s.get("path"), str):
            s["path"] = fix(s["path"])
    if isinstance(run.get("output"), dict):
        old = run["output"].get("dir")
        run["output"]["dir"] = _rel_or_abs(dst_root / "output" / str(run.get("id")), dst_run.parent)
        changes.append({"field": "output.dir", "old": old, "new": run["output"]["dir"]})
    tmp_run.write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8", newline="\n")
    return {"run_file": dst_run.relative_to(dst_root).as_posix(), "id": run.get("id"), "changes": changes}


def _next_free(base: Path) -> tuple[Path, int]:
    n = 2
    while (base.parent / f"{base.name}-{n}").exists():
        n += 1
    return base.parent / f"{base.name}-{n}", n


def copy(example_id: str, new_folder: bool = False) -> dict:
    e = _entry(example_id)
    folder = e.get("folder")
    if e.get("distribution") != "public" or not folder:
        raise ExampleError("EXAMPLE_NOT_COPYABLE", f"{example_id!r} is {e.get('distribution')}"
                           + ("" if folder else " and has no example folder (referenced entry)"))
    src = (ROOT / folder).resolve()
    if (ROOT / "examples").resolve() not in src.parents:       # catalogue folders stay inside examples/ (review A F6)
        raise ExampleError("EXAMPLE_NOT_COPYABLE", f"{folder} is not inside examples/")
    if not src.is_dir():
        raise ExampleError("EXAMPLE_NOT_INSTALLED", f"{folder} is not installed (optional component)")
    dst = copy_dir(example_id)
    with _COPY_LOCK:
        suffix = ""
        if dst.exists():
            if not new_folder:
                m = _marker(example_id)
                return {"status": "exists", "dir": WS.rel_of(dst), "runs": (m or {}).get("runs", []),
                        "message": "a copy exists already and is never replaced; copy as a new folder, or remove / rename it"}
            dst, n = _next_free(dst)                         # M13 X2: a new folder; the existing copy is never touched
            suffix = f"-{n}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.partial-{uuid.uuid4().hex}"   # unique per request; removed on any failure
        try:
            return _assemble(e, src, tmp, dst, example_id, folder, suffix)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)


def _assemble(e: dict, src: Path, tmp: Path, dst: Path, example_id: str, folder: str, suffix: str = "") -> dict:
    shutil.copytree(src, tmp, ignore=shutil.ignore_patterns(*COPY_SKIP))
    for p in tmp.rglob("*"):                             # installed files may be read-only: the copy is the user's
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD | (stat.S_IEXEC if p.is_dir() else 0))
    runs = []
    for rel in e.get("projects", []):
        rp = ROOT / rel
        if not rp.is_file() or src.resolve() not in rp.resolve().parents:
            continue
        sub = rp.resolve().relative_to(src.resolve())
        runs.append(_rewrite_run(rp, tmp / sub, dst / sub, src, dst, suffix))
    marker = {"schema": MARKER_SCHEMA, "example_id": example_id, "source_folder": folder,
              "source_tree_sha256": e.get("tree_sha256"), "copied_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "runs": [r["run_file"] for r in runs], "run_rewrites": runs, "run_id_suffix": suffix,
              "copy_tree_sha256": _copy_tree_sha256(tmp)}     # M13: detects later user modification of the copy
    (tmp / MARKER).write_text(json.dumps(marker, indent=1) + "\n", encoding="utf-8", newline="\n")
    tmp.rename(dst)
    return {"status": "copied", "dir": WS.rel_of(dst), "runs": marker["runs"], "run_rewrites": runs}


def copied_runs() -> dict[str, Path]:
    """{run id: run file} of every workspace example copy with a valid marker (for the GUI run catalogue)."""
    out = {}
    root = copies_root()
    for m in sorted(root.glob(f"*/{MARKER}")) if root.is_dir() else []:
        if m.parent.name.startswith("."):                # a staging folder (".<id>.partial-...") is never a copy (A F4)
            continue
        try:
            d = json.loads(m.read_text(encoding="utf-8"))
            if d.get("schema") != MARKER_SCHEMA:
                continue
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        for rel in d.get("runs", []) if isinstance(d.get("runs"), list) else []:
            try:                                         # one bad entry hides only itself (review A F3)
                rp = (m.parent / rel).resolve()
                if m.parent.resolve() not in rp.parents:
                    continue
                run = json.loads(rp.read_text(encoding="utf-8"))
                if (run.get("schema") == "aerocase-flutter-run/1" and isinstance(run.get("id"), str)
                        and isinstance(run.get("case"), str) and isinstance(run.get("sweeps"), list)
                        and isinstance(run.get("output"), dict) and isinstance(run["output"].get("dir"), str)):
                    out[run["id"]] = rp                  # only complete run files reach the catalogue (review A F2)
            except (OSError, ValueError, TypeError, AttributeError):
                continue
    return out
