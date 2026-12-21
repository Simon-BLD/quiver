"""Command line: validate a case, print its SI summary, or set its checksum.

    python tools/aerocase/cli.py validate cases/agard445_6/agard445_6_R.case.json [--json] [--no-files]
    python tools/aerocase/cli.py checksum <case> [--write]

Exit code: 0 valid (supported or unsupported), 1 invalid, 2 usage error. Read-only unless --write.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerocase import canonical  # noqa: E402
from aerocase.validate import validate_file  # noqa: E402


def _print(rep):
    print(f"case:   {rep.path}")
    print(f"status: {rep.status}")
    if rep.checksum:
        print(f"canonical sha256: {rep.checksum}")
    for d in rep.diagnostics:
        print(f"  [{d['level']:7s}] {d['code']:30s} {d['path']}\n            {d['message']}" + (f"\n            fix: {d['hint']}" if d["hint"] else ""))
    if rep.capabilities:
        print("capabilities:")
        for c in rep.capabilities:
            print(f"  {c['level']:22s} {c['feature']}  ({c['message']})")
    if rep.readiness:
        print(f"readiness: {rep.readiness['level']}")
        for r in rep.readiness.get("reasons", []):
            print(f"  - {r}")
    print("note: case-driven execution is not implemented (M9.1/M9.2 = definition, validation and modal import only)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("case")
    v.add_argument("--json", action="store_true")
    v.add_argument("--no-files", action="store_true", help="skip input-file existence, checksum and dataset checks")
    c = sub.add_parser("checksum")
    c.add_argument("case")
    c.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "validate":
        rep = validate_file(a.case, check_files=not a.no_files)
        if a.json:
            print(json.dumps(rep.as_dict(), indent=1))
        else:
            _print(rep)
        return 1 if rep.status == "invalid" else 0
    p = Path(a.case)
    case = canonical.load_strict(p.read_text(encoding="utf-8"))
    h = canonical.case_checksum(case)
    print(h)
    if a.write:
        p.write_bytes(canonical.file_text(canonical.with_checksum(case)).encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
