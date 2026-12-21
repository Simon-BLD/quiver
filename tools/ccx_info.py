"""Show which CalculiX executable this project would use, why, and whether it is the recorded build (M8.3, CP-001).

Selection is done by src/agard_flutter/solver_discovery.py (the same code the runtime and tools/verify_all.py use):
explicit --exe, then AGARD_CCX, then the Git-ignored local_config.json, then PATH; otherwise an error. Nothing is written.
The executable is run only once, with "-v", to read its version string (no analysis); --no-version skips that.

Usage:
  .venv\\Scripts\\python tools\\ccx_info.py                 report the selection, SHA-256, size and version
  .venv\\Scripts\\python tools\\ccx_info.py --exe <path>    check a specific executable (no fall-through if invalid)
  .venv\\Scripts\\python tools\\ccx_info.py --json          machine-readable output
Exit codes: 0 selected and identical to the recorded CalculiX 2.22 build; 1 not configured, invalid, or a different
build (shown); 2 usage error.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "provenance" / "calculix_executable.json"


def discovery():
    name = "_agard_solver_discovery"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / "agard_flutter" / "solver_discovery.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def version_of(exe: Path) -> str:
    out = subprocess.run([str(exe), "-v"], capture_output=True, text=True, timeout=60)
    m = re.search(r"Version\s+([\d.]+)", out.stdout + out.stderr)
    return m.group(1) if m else "unknown"


def info(exe: str | None = None, with_version: bool = True) -> dict:
    d = discovery()
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    expected = rec["files"]["ccx_dynamic.exe"]["sha256"]
    try:
        sel = d.find_ccx(exe)
    except (FileNotFoundError, ValueError) as e:
        return {"selected": False, "error": f"{type(e).__name__}: {e}", "recorded_sha256": expected}
    sha = d.file_sha256(sel.path)
    out = {"selected": True, **sel.as_dict(), "sha256": sha, "bytes": sel.path.stat().st_size,
           "recorded_sha256": expected, "matches_recorded_build": sha == expected}
    if with_version:
        out["version"] = version_of(sel.path)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exe", help="explicit executable to check (no fall-through if invalid)")
    ap.add_argument("--no-version", action="store_true", help="do not run the executable with -v")
    ap.add_argument("--json", action="store_true", help="print JSON")
    a = ap.parse_args(argv)
    r = info(a.exe, not a.no_version)
    if a.json:
        print(json.dumps(r, indent=1))
    elif not r["selected"]:
        print(f"CalculiX: NOT SELECTED\n  {r['error']}")
    else:
        print(f"CalculiX executable : {r['path']}\nselected by         : {r['source']}\nsize                : {r['bytes']} bytes"
              f"\nSHA-256             : {r['sha256']}\nrecorded build      : {r['recorded_sha256']}"
              f"\nmatches record      : {'YES' if r['matches_recorded_build'] else 'NO (different build)'}"
              + (f"\nversion             : {r['version']}" if "version" in r else ""))
    return 0 if r.get("matches_recorded_build") else 1


if __name__ == "__main__":
    sys.exit(main())
