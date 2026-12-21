"""M10.4 Quiver workspace: separation of the read-only application tree from the files the GUI writes.

Two roots:
  ROOT       the application tree (code, cases, results, FE decks, data, schemas, the web front end): read only.
             Development: the repository. Packaged build: the installation folder (may be read-only, e.g. Program Files).
  WORKSPACE  where the GUI writes. Exactly two subtrees are writable, at the same relative place as in the repository:
               work/                 jobs, staged GUI runs, drafts, project results, the aero-matrix store, logs, profile
               cases/gui_projects/   saved GUI projects (user-created; bundled examples are copied here once)
             Development: WORKSPACE = ROOT, so every path, project file and test behaves exactly as before M10.4.
             Packaged build: %LOCALAPPDATA%\\BlueLeaf Dynamics\\Quiver\\workspace (override: QUIVER_WORKSPACE).

Saved projects and staged runs use repository-relative paths (e.g. ../../../fem/..., ../../agard445_6/...; M10.1 / M10.2
files). In a separate workspace these must still reach the application tree: ensure() creates, for every other
top-level folder of ROOT and every other cases/ subfolder, a directory link in the workspace (a junction on Windows - no
administrator rights needed - a symlink elsewhere). Links are only created or re-pointed; a real folder in their place is
never deleted (reported as a conflict). Uninstalling the application leaves the workspace (user data) in place.

Rule: a repository-relative identifier under work/ or cases/gui_projects/ names a WORKSPACE file, anything else a ROOT
file (path_of); rel_of() is the inverse. No numerical code is involved.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
ENV = "QUIVER_WORKSPACE"
WRITABLE = ("work", "cases/gui_projects")
MARKER = "QUIVER_WORKSPACE.json"
SCHEMA = "quiver-workspace/1"
#: never linked into a workspace (development-only, private, or the writable trees themselves)
NOT_LINKED = {"work", "cases", "tests", "Resources", "References_external", "References_external_M7a", "quiver-brand"}


def packaged() -> bool:
    """True in a frozen (PyInstaller) build, or when QUIVER_PACKAGED=1 simulates one (tests)."""
    return bool(getattr(sys, "frozen", False)) or os.environ.get("QUIVER_PACKAGED") == "1"


def default_workspace() -> Path:
    env = os.environ.get(ENV)
    if env:
        return Path(os.path.abspath(env))
    if packaged():
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
        return Path(base) / "BlueLeaf Dynamics" / "Quiver" / "workspace"
    return ROOT


WORKSPACE = default_workspace()


def separate() -> bool:
    return os.path.normcase(os.path.abspath(WORKSPACE)) != os.path.normcase(os.path.abspath(ROOT))


def is_writable_rel(rel: str) -> bool:
    parts = PurePosixPath(str(rel).replace("\\", "/")).parts
    return any(tuple(parts[:len(w.split("/"))]) == tuple(w.split("/")) for w in WRITABLE)


def path_of(rel: str | Path) -> Path:
    """Repository-relative identifier -> file: WORKSPACE for work/ and cases/gui_projects/, ROOT otherwise."""
    r = str(rel).replace("\\", "/")
    return (WORKSPACE if is_writable_rel(r) else ROOT) / r


def rel_of(p: str | Path) -> str:
    """Inverse of path_of: relative to ROOT (links into the application tree resolve there), else to WORKSPACE; a path
    outside both is returned unchanged (POSIX form)."""
    q = Path(p).resolve()
    for base in (ROOT, WORKSPACE):
        try:
            return q.relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            continue
    return Path(p).as_posix()


def inside(p: Path) -> bool:
    """p (resolved) lies inside ROOT or inside the WORKSPACE's writable trees."""
    q = Path(p).resolve()
    if Path(ROOT).resolve() in q.parents:
        return True
    ws = Path(WORKSPACE).resolve()
    return any((ws / w).resolve() in q.parents for w in WRITABLE)


def _link_target(link: Path) -> str | None:
    try:
        return os.readlink(link)
    except (OSError, ValueError):
        return None


def _make_link(target: Path, link: Path) -> None:
    if sys.platform.startswith("win"):
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def _same(a: str, b: Path) -> bool:
    a = a[4:] if a.startswith("\\\\?\\") else a
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class WorkspaceError(RuntimeError):
    """The folder is a workspace of another layout; it is neither used nor changed."""


def _check_marker(ws: Path) -> None:
    """M13.2: a workspace marked with another layout (e.g. by a newer Quiver) is refused, not silently re-used. An unreadable
    marker is rewritten: it holds no user data."""
    try:
        d = json.loads((ws / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    got = d.get("schema") if isinstance(d, dict) else None
    if isinstance(got, str) and got != SCHEMA:
        raise WorkspaceError(f"the workspace {ws} has the layout {got!r}; this Quiver version uses {SCHEMA!r}. Nothing was "
                             f"changed. Use the Quiver version that created it, or another folder ({ENV}).")


def program_folder() -> Path | None:
    """The installation folder of a frozen build (the folder of Quiver.exe); None when running from source."""
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else None


def check_location(ws: Path, program: Path | None) -> None:
    """M15 (Codex review A4): a workspace inside the program folder would be deleted by an upgrade or the uninstaller.
    Refused before anything is created (links and junctions are resolved)."""
    if program is None:
        return
    w, p = Path(ws).resolve(), Path(program).resolve()
    if w == p or p in w.parents:
        raise WorkspaceError(f"the workspace {ws} lies inside the program folder {program}, which an upgrade or the "
                             f"uninstaller replaces or deletes. Nothing was changed. Choose a folder outside it ({ENV}).")


def ensure(ws: Path | None = None, root: Path | None = None, program: Path | None = None) -> dict:
    """Create or repair a separate workspace (no-op when WORKSPACE is the repository). Returns a report."""
    ws, root = Path(ws or WORKSPACE), Path(root or ROOT)
    if os.path.normcase(os.path.abspath(ws)) == os.path.normcase(os.path.abspath(root)):
        return {"mode": "repository", "workspace": str(ws)}
    check_location(ws, program or program_folder())
    _check_marker(ws)
    rep = {"mode": "separate", "workspace": str(ws), "linked": [], "relinked": [], "conflicts": [], "examples_copied": []}
    for w in WRITABLE:
        (ws / w).mkdir(parents=True, exist_ok=True)
    wanted = [(d, ws / d.name) for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith(".")
              and d.name not in NOT_LINKED and d.name != "__pycache__"]
    if (root / "cases").is_dir():
        wanted += [(d, ws / "cases" / d.name) for d in sorted((root / "cases").iterdir())
                   if d.is_dir() and d.name != "gui_projects" and d.name != "__pycache__"]
    for target, link in wanted:
        cur = _link_target(link) if os.path.lexists(link) else None
        if not os.path.lexists(link):
            _make_link(target, link)
            rep["linked"].append(link.relative_to(ws).as_posix())
        elif cur is not None and not _same(cur, target):
            os.rmdir(link) if sys.platform.startswith("win") else os.unlink(link)   # removes the link only
            _make_link(target, link)
            rep["relinked"].append(link.relative_to(ws).as_posix())
        elif cur is None:
            rep["conflicts"].append(link.relative_to(ws).as_posix())          # a real folder: never touched
    src = root / "cases" / "gui_projects"
    for d in sorted(src.iterdir()) if src.is_dir() else []:
        dst = ws / "cases" / "gui_projects" / d.name
        if d.is_dir() and not dst.exists():                                  # bundled example, never overwritten
            shutil.copytree(d, dst)
            rep["examples_copied"].append(d.name)
    (ws / MARKER).write_text(json.dumps({"schema": SCHEMA, "application_root": str(root),
                                         "writable": list(WRITABLE)}, indent=1), encoding="utf-8")
    return rep
