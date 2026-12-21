"""Compare the flutter results of the light-aircraft wing example with the documented expected results.

    python examples/public/light_aircraft_wing/check_results.py                  compare both meshes with expected_results.json
    python examples/public/light_aircraft_wing/check_results.py --mesh baseline  compare only the baseline mesh
    python examples/public/light_aircraft_wing/check_results.py --record   (maintainer) write expected_results.json

The results are those written by ``tools/aerocase/run_flutter.py run runs/lawing_<mesh>.run.json --authorize-dlm``
(default output folder ``work/examples/light_aircraft_wing/<mesh>/``). Compared: the outcome and whether it is
conclusive (exactly), the kind and branch of the first instability (exactly), the onset speed, frequency and reduced
frequency and the divergence speed (relative tolerance 1e-5: the same numerical method on another platform or
BLAS can change the last digits, never the result), and the velocity grid. A non-finite value never matches. Exit code
0 = all match; 2 = a results file is missing (run the corresponding run file first).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]

MESHES = ("baseline", "r2")
SWEEP = "vg_M0p3"
RTOL = 1e-5


def result_of(mesh: str, out_root: Path) -> dict:
    from aerocase import flutterio, outcome as O
    p = out_root / mesh / f"lawing_{mesh}__{SWEEP}.flutter.npz"
    if not p.is_file():
        raise FileNotFoundError(f"no results for mesh '{mesh}': {p} (run tools/aerocase/run_flutter.py run "
                                f"examples/public/light_aircraft_wing/runs/lawing_{mesh}.run.json --authorize-dlm)")
    _, meta = flutterio.read(p)
    oc = O.of_meta(meta)
    fl = meta["flutter"]
    crit = fl.get("critical") or {}
    div = [c["V_m_s"] for c in fl["assessment"]["instability_candidates"] if c["kind"] == "divergence"]
    return {"outcome": oc["outcome"], "conclusive": oc["conclusive"], "statement": oc["statement"],
            "first_instability_kind": oc["first_instability"]["kind"] if oc.get("first_instability") else None,
            "onset_V_m_s": crit.get("V"), "onset_f_hz": crit.get("f_hz"), "onset_k": crit.get("k"), "onset_branch": crit.get("branch"),
            "divergence_V_m_s": min(div) if div else None,
            "V_range_m_s": fl["assessment"]["V_grid_m_s"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--mesh", choices=("baseline", "r2", "both"), default="both")
    ap.add_argument("--out-root", type=Path, default=ROOT / "work/examples/light_aircraft_wing")
    a = ap.parse_args(argv)
    meshes = MESHES if a.mesh == "both" or a.record else (a.mesh,)
    try:
        got = {m: result_of(m, a.out_root) for m in meshes}
    except FileNotFoundError as e:
        print(f"MISSING: {e}")
        return 2
    exp_p = HERE / "expected_results.json"
    if a.record:
        doc = {"schema": "quiver-example-expected-results/1", "example": "light_aircraft_wing", "sweep": SWEEP,
               "status": "numerical prediction of the stated synthetic model; NOT validated (no experiment exists)",
               "relative_tolerance": RTOL, "results": got}
        exp_p.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(got, indent=1))
        return 0
    exp = json.loads(exp_p.read_text(encoding="utf-8"))["results"]
    bad = []
    for m in meshes:
        for key in ("outcome", "conclusive", "first_instability_kind", "onset_branch"):
            if got[m][key] != exp[m][key]:
                bad.append(f"{m}: {key} {got[m][key]!r} != expected {exp[m][key]!r}")
        for key in ("onset_V_m_s", "onset_f_hz", "onset_k", "divergence_V_m_s"):
            g, e = got[m][key], exp[m][key]
            if (g is None) != (e is None) or (e is not None and not (math.isfinite(g) and abs(g / e - 1) <= RTOL)):
                bad.append(f"{m}: {key} {g} != expected {e} (rtol {RTOL})")
        gv, ev = got[m]["V_range_m_s"], exp[m]["V_range_m_s"]
        if len(gv) != len(ev) or not all(math.isfinite(x) and abs(x - y) <= RTOL * abs(y) for x, y in zip(gv, ev)):
            bad.append(f"{m}: V_range_m_s {gv} != expected {ev} (rtol {RTOL})")
        print(f"{m:8s} {got[m]['statement']}")
    print("MATCH" if not bad else "DIFFERENT:\n  " + "\n  ".join(bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
