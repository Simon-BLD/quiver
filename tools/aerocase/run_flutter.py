"""Command line: execute a supported aeroelastic case (M9.5; docs/flutter_execution.md).

    python tools/aerocase/run_flutter.py plan  <run.json> [--json]          validation + preparation; prints the execution
                                                                           plan (reused datasets, missing matrices with
                                                                           cost estimates); NO numerical work
    python tools/aerocase/run_flutter.py run   <run.json> [--out DIR] [--authorize-dlm]
                                                                           executes; writes <out>/<run>__<sweep>.flutter.npz
                                                                           and .summary.md (default: the run's output.dir)
    python tools/aerocase/run_flutter.py check <run.json> [--out DIR]      re-executes in memory and compares with the
                                                                           written results (everything except the declared
                                                                           run-environment block)
Exit codes: 0 success, 1 rejected / failed / differs, 2 usage error. ``--authorize-dlm`` is the explicit authorisation
to compute missing aerodynamic matrices above the run's estimated-cost budget (computation must still be allowed by the
run file). Nothing outside the output directory and the run's aero-matrix store is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerocase import flutterio  # noqa: E402
from aerocase.flutterrun import RunError, _resolve, execute, plan_text, prepare  # noqa: E402


class Progress:
    """M17 (OI-87): flushed, rate-limited progress lines on stdout (the GUI job panel shows the log tail). Step counts
    only, never a percentage: the cost of a step is not uniform and the p-k work is not known in advance."""

    def __init__(self, min_interval_s: float = 2.0):
        import time
        self.clock, self.min_dt, self.last = time.monotonic, min_interval_s, -1e9

    def __call__(self, d: dict) -> None:
        ph = d.get("phase", "")
        sw = f"{d['sweep']}: " if "sweep" in d else ""
        if ph == "density_continuation":
            txt = (f"density continuation at V_start: coarse step {d['step']} of {d['of']} (rho/rho_sweep "
                   f"{d['rho_fraction']:.3g}; bisections {d['bisections']}, unresolved {d['unresolved']}, events {d['events']})")
        elif ph == "pk_sweep":
            txt = f"p-k sweep: speed {d['speed']} of {d['of']} (V {d['V_m_s']:.6g} m/s; bisections {d['bisections']})"
        elif ph == "pk_sweep_certified_continuation":
            txt = f"p-k sweep: frozen tracking unresolved at V {d['V_m_s']:.6g} m/s; certified continuation engaged"
        elif ph == "dlm_start":
            txt = f"DLM: computing Q_ss for M {d['mach']}"
        elif ph == "dlm_done":
            txt = f"DLM: done ({d['wall_s']:.1f} s)"
        elif ph == "sweep_start":
            txt = f"sweep {d['index']} of {d['of']} started"
        elif ph == "assessment":
            txt = "assessment (stability records, unresolved evidence, outcome) and results file"
        elif ph == "sweep_done":
            txt = f"sweep done: {d['outcome']}"
        else:
            txt = ph.replace("_", " ")
        routine = ph in ("density_continuation", "pk_sweep")
        last_step = d.get("step") == d.get("of") or d.get("speed") == d.get("of")
        now = self.clock()
        if routine and not last_step and now - self.last < self.min_dt:
            return
        self.last = now
        print(f"[progress] {sw}{txt}", flush=True)


def _rejected(e: RunError) -> int:
    print("REJECTED")
    for p in e.problems:
        print(f"  {p['code']:32s} {p['where']}: {p['message']}")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "run", "check"])
    ap.add_argument("run_file")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--authorize-dlm", action="store_true")
    a = ap.parse_args(argv)
    try:
        prep = prepare(a.run_file)
    except RunError as e:
        return _rejected(e)
    if a.command == "plan":
        print(json.dumps(prep.plan, indent=1, default=str) if a.json else plan_text(prep))
        return 0
    try:
        recs = execute(prep, out_dir=a.out, authorize=a.authorize_dlm, write=(a.command == "run"),
                       progress=Progress() if a.command == "run" else None)
    except RunError as e:
        return _rejected(e)
    bad = 0
    for r in recs:
        m = r["meta"]
        c = m["flutter"]["critical"]
        from aerocase.outcome import critical_role, headline, of_meta   # M17 (OI-86): the outcome first, legacy after
        oc = of_meta(m)
        role = critical_role(m, oc)                       # review C F1: a crossing that is not the onset is named so
        line = (f"{r['sweep']}: {headline(oc)} | legacy status {m['flutter']['status']}"
                + ((" | tracked crossing (NOT the first instability):" if role == "not_onset" else "")
                   + f"  V {c['V']:.6f} m/s  f {c['f_hz']:.6f} Hz  k {c['k']:.6f}  branch {c['branch']}" if c else ""))
        if a.command == "run":
            print(line + f"  -> {r['files']['results']}")
        else:
            od = Path(a.out) if a.out else _resolve(prep.run_path.parent, prep.run["output"]["dir"])
            p = od / f"{prep.run['id']}__{r['sweep']}.flutter.npz"
            ok = p.exists()
            if ok:
                arr, meta = flutterio.read(p)
                new = flutterio.to_bytes(r["arrays"], m)
                import io

                import numpy as np
                with np.load(io.BytesIO(new), allow_pickle=False) as d:
                    na = {k: d[k] for k in d.files if k != "meta_json"}
                    nm = json.loads(str(d["meta_json"][()]))
                ok = (set(na) == set(arr) and all(np.array_equal(na[k], arr[k], equal_nan=na[k].dtype.kind in "fc")
                                                  for k in na)
                      and flutterio.comparable(nm) == flutterio.comparable(meta))
            bad += not ok
            print(("OK      " if ok else "DIFFERS " if p.exists() else "MISSING ") + line)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
