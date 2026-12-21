"""Quiver product version (M13.2): the ONE definition. Everything else reads it or is checked against it.

Consumers: /api/version and the page (server.py), the desktop launcher, the packaged self-test, the Windows executable
resources, the installer, the build record and file names (tools/packaging/), the user guide (checked, test_m13_2_version).

Independent of it, and never derived from it:
  * API generation        server.py API_VERSION (changes only when page and server become incompatible);
  * Git commit and build  quiver_build.json of a package (build_info below);
  * numerical source      src/ tree hash and the approved chain results/source_revisions/ (SR-NNN);
  * stored results and aerodynamic caches: their keys contain numerical inputs and code hashes, not this version.

Scheme: 0.<milestone>.<sub-milestone>.dev<N> (PEP 440 development version; M14.2 -> 0.14.2.dev0, M15 -> 0.15.0.dev0, M16 -> 0.16.0.dev0, M17 -> 0.17.0.dev0, M18.0 -> 0.18.0.dev0). No release exists.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import sys
from pathlib import Path

VERSION = "0.18.0.dev0"

BUILD_FILE = Path(__file__).resolve().parents[3] / "quiver_build.json"      # <install>/_internal/quiver_build.json, next to app/


def numeric(version: str = VERSION) -> tuple[int, int, int, int]:
    """Windows version resources hold four integers (0-65535): 0.13.2.dev0 -> (0, 13, 2, 0); the fourth is the dev number.
    The word "dev" is lost there; the full text stands in the string resources."""
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)\.dev(\d+)", version)
    n = tuple(int(x) for x in m.groups()) if m else ()
    if not n or max(n) > 65535:
        raise ValueError(f"version {version!r} is not MAJOR.MINOR.PATCH.devN")
    return n


@functools.lru_cache(maxsize=1)
def build_info() -> dict:
    """Identity of this program for a defect report: the build record shipped in a package, or 'source tree'."""
    if not getattr(sys, "frozen", False):
        return {"kind": "source tree (not a package)", "version": VERSION}
    try:
        b = json.loads(BUILD_FILE.read_text(encoding="utf-8"))
        info = {"kind": "package", "version": b["version"], "commit": b["commit"], "built_utc": b["built_utc"]}
    except (OSError, ValueError, KeyError) as e:
        info = {"kind": "package", "version": VERSION, "problem": f"build record unreadable ({type(e).__name__})"}
    try:
        info["exe_sha256"] = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    except OSError:
        pass
    return info
