"""Portable discovery of the external CalculiX executable (CP-001 / OI-47, M8.3). Standard library only.

Resolution order (the first CONFIGURED source wins; a configured but invalid source is an error, never a fall-through):

1. explicit argument ``exe``                                                    source ``"argument"``
2. environment variable ``AGARD_CCX`` (empty / whitespace-only = unset)          source ``"env:AGARD_CCX"``
3. Git-ignored ``<project>/local_config.json`` with key ``"ccx_exe"``             source ``"local_config.json"``
   (a relative path is resolved against the project root; a file without the key does not configure CalculiX)
4. ``PATH``: the name ``ccx_dynamic`` first, then ``ccx``; directories in PATH order; on Windows with the PATHEXT
   extensions. Searched explicitly: the current directory is never searched implicitly.   source ``"PATH"``
5. nothing configured: :class:`SolverNotConfigured`.

There is no user- or machine-specific default location. Errors:
* :class:`SolverNotConfigured` (``FileNotFoundError``) -- no source configured;
* :class:`SolverPathInvalid` (``FileNotFoundError``) -- a configured source names a missing file or a directory;
* :class:`SolverConfigError` (``ValueError``) -- ``local_config.json`` is unreadable or its ``"ccx_exe"`` value is invalid.

This module never executes the solver. ``tools/verify_all.py`` loads it by file path (no numerical imports), so the
verification tool and ``agard_flutter.structure.calculix`` always select the same executable.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CCX_ENV = "AGARD_CCX"
LOCAL_CONFIG = "local_config.json"
CCX_CONFIG_KEY = "ccx_exe"
CCX_PATH_NAMES = ("ccx_dynamic", "ccx")
PROVENANCE_RECORD = "docs/provenance/calculix_executable.md"

HELP = (f"Configure CalculiX in one of these ways: set the environment variable {CCX_ENV} to the full path of the "
        f"executable (recommended), or create the Git-ignored file <project>/{LOCAL_CONFIG} containing "
        f'{{"{CCX_CONFIG_KEY}": "<path>"}}, or put {" / ".join(CCX_PATH_NAMES)} on PATH. '
        f"The verified CalculiX 2.22 build is recorded in {PROVENANCE_RECORD}.")


class SolverNotConfigured(FileNotFoundError):
    """No source configures a solver executable."""


class SolverPathInvalid(FileNotFoundError):
    """A configured source names a path that is not an existing file."""


class SolverConfigError(ValueError):
    """The project-local configuration file is unreadable or invalid."""


@dataclass(frozen=True)
class Selection:
    """The selected executable (absolute path) and the source that selected it."""

    path: Path
    source: str

    def as_dict(self) -> dict:
        return {"path": str(self.path), "source": self.source}


def _checked(p: Path, what: str) -> Path:
    if not p.is_file():
        raise SolverPathInvalid(f"CalculiX executable from {what} does not exist or is not a file: {p}. "
                                f"No other source was tried. {HELP}")
    return p.resolve()


def _search_path(path_str: str, pathext: str) -> Path | None:
    dirs = [d.strip().strip('"') for d in path_str.split(os.pathsep) if d.strip().strip('"')]
    exts = [e for e in pathext.split(";") if e] if os.name == "nt" else [""]
    for name in CCX_PATH_NAMES:                       # name precedence first, then PATH order
        for d in dirs:
            for ext in exts:
                p = Path(d) / f"{name}{ext}"
                if p.is_file() and (os.name == "nt" or os.access(p, os.X_OK)):
                    return p.resolve()
    return None


def find_ccx(exe: str | os.PathLike | None = None, *, environ: dict | None = None,
             project_root: str | os.PathLike | None = None) -> Selection:
    """Select the CalculiX executable (resolution order in the module docstring).

    ``environ`` and ``project_root`` default to ``os.environ`` and the project root; they exist for tests."""
    env = os.environ if environ is None else environ
    root = PROJECT_ROOT if project_root is None else Path(project_root)
    if exe is not None:
        return Selection(_checked(Path(exe).expanduser(), "the explicit argument"), "argument")
    v = str(env.get(CCX_ENV, "") or "").strip().strip('"')
    if v:
        return Selection(_checked(Path(v).expanduser(), f"the environment variable {CCX_ENV}"), f"env:{CCX_ENV}")
    cfg = root / LOCAL_CONFIG
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            raise SolverConfigError(f"{cfg}: unreadable JSON ({e}). {HELP}") from e
        if not isinstance(data, dict):
            raise SolverConfigError(f"{cfg}: top level must be a JSON object. {HELP}")
        if CCX_CONFIG_KEY in data:
            val = data[CCX_CONFIG_KEY]
            if not isinstance(val, str) or not val.strip():
                raise SolverConfigError(f"{cfg}: {CCX_CONFIG_KEY!r} must be a non-empty path string. {HELP}")
            p = Path(val.strip()).expanduser()
            if not p.is_absolute():
                p = root / p
            return Selection(_checked(p, f"{LOCAL_CONFIG} ({cfg})"), LOCAL_CONFIG)
    found = _search_path(str(env.get("PATH", "") or ""), str(env.get("PATHEXT", "") or ".COM;.EXE;.BAT;.CMD"))
    if found is not None:
        return Selection(found, "PATH")
    raise SolverNotConfigured(f"No CalculiX executable configured. {HELP}")


def file_sha256(p: str | os.PathLike, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, streamed in fixed-size chunks."""
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
