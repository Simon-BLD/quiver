"""Deterministic stand-in for `tools/aerocase/run_flutter.py run <run file> --out <dir>` in the M10.2 GUI execution tests.

    python gui_mock_worker.py MODE RUN_FILE OUT_DIR [TEMPLATE]

It never computes anything (no DLM, GAF or p-k). Modes:
  success    one result per requested sweep: the TEMPLATE result's arrays and metadata with the run identity (id, sha256
             of RUN_FILE) of the staged run, written by flutterio.write (checksummed)
  badprov    as success, but the recorded run sha256 is wrong (provenance mismatch)
  aborted    as success, but the sweep status is aborted_error (the M9.5 CLI exits 0 in that case too)
  inconclusive  as success, but the driver assessment is inconclusive (unresolved continuation evidence; M17, OI-86)

M17: the TEMPLATE (an M9.5 result written before the M11.2 driver assessment) is completed with the assessment and the
outcome block the current driver writes (flutterrun.postprocess), so that a mock result is not a legacy-unassessed file
(Amendment A-6: such a file is never conclusive and never registered).
  partial    exit 0 without writing any result
  fail       a message on stderr, exit code 3
  hang       sleep (timeout / cancel / double-start tests)
  tree       start a sleeping child, write its PID to OUT_DIR/child.pid, sleep (process-tree termination)
  flood      write to stdout without limit (log-size limit)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


def _assess(meta: dict, inconclusive: bool) -> None:
    from aerocase import outcome as O
    fl = meta["flutter"]
    grid = meta["flight_condition"]["V_grid_m_s"]
    Vc = float(fl["critical"]["V"]) if fl.get("critical") else None
    first = None if Vc is None else {"kind": "flutter", "V_m_s": Vc, "evidence": "p-k g = 0 onset (refined)",
                                     "upper_bound_only": False}
    if fl["status"].startswith("aborted"):
        a = {"classification": "aborted", "first_instability": None, "unresolved": [], "n_unresolved": 0,
             "reason_codes": [], "V_grid_m_s": grid, "note": f"{fl['status']}: no stability statement"}
    elif inconclusive:
        unres = [{"V_m_s": float(grid[0]), "reason": "density continuation unresolved steps: 3 in rho/rho_sweep [0.5, 1] "
                  "at V_start (mock)"}]
        a = {"classification": "inconclusive", "first_instability": first, "unresolved": unres, "n_unresolved": 1,
             "reason_codes": ["CONTINUATION_UNRESOLVED"], "V_grid_m_s": grid,
             "note": "mock: unresolved evidence at V_start; NOT a stability statement"}
    else:
        a = {"classification": "flutter" if first else "no_instability_in_sweep", "first_instability": first,
             "unresolved": [], "n_unresolved": 0, "reason_codes": [], "V_grid_m_s": grid, "note": "mock assessment"}
    fl["assessment"] = a
    fl["outcome"] = O.derive(fl["status"], a, grid)


def _write(run_file: Path, out: Path, template: Path, wrong_sha: bool, aborted: bool = False,
           inconclusive: bool = False) -> None:
    from aerocase import flutterio
    run = json.loads(run_file.read_text(encoding="utf-8"))
    sha = hashlib.sha256(run_file.read_bytes()).hexdigest()
    for sw in run["sweeps"]:
        arrays, meta = flutterio.read(template)
        meta["run"]["id"] = run["id"]
        meta["run"]["sha256"] = ("0" * 64) if wrong_sha else sha
        if aborted:
            meta["flutter"].update({"status": "aborted_error", "error": "mock: simulated solver error", "critical": None})
        _assess(meta, inconclusive)
        flutterio.write(out, f"{run['id']}__{sw}", arrays, meta)


def main() -> int:
    mode, run_file, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if mode in ("success", "badprov", "aborted", "inconclusive"):
        _write(run_file, out, Path(sys.argv[4]), mode == "badprov", mode == "aborted", mode == "inconclusive")
        print("mock worker: results written (no computation)")
        return 0
    if mode == "partial":
        print("mock worker: exit 0 without results")
        return 0
    if mode == "fail":
        print("mock worker: simulated failure", file=sys.stderr)
        return 3
    if mode == "tree":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        (out / "child.pid").write_text(str(child.pid), encoding="utf-8")
    if mode == "flood":
        while True:
            sys.stdout.write("x" * 4096 + "\n")
            sys.stdout.flush()
    print("mock worker: sleeping", flush=True)
    time.sleep(600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
