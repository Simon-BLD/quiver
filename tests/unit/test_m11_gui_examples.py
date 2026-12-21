"""M11 GUI example library (tools/gui/examples.py, GET /api/examples, POST /api/examples/copy).

The application tree is never written: copies go to a temporary SEPARATE workspace (WS.WORKSPACE patched). Checked:
catalogue annotation; missing catalogue (optional installer component); copy of the public Goland example (byte-equal
files, rewritten run paths that resolve to the copy's case / coupling, the workspace aero-matrix store and an output
folder inside the copy); a second copy never replaces the first; local-only and referenced entries are refused; the copy
is listed in the GUI run catalogue as family "example"; the M9.5 driver plans the copied run (no numerical work).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gui import data as D  # noqa: E402
from gui import examples as XL  # noqa: E402
from gui import server as srv  # noqa: E402
from gui import workspace as WS  # noqa: E402

GOLAND = ROOT / "examples" / "goland_wing"


def _tree(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


@pytest.fixture()
def ws(tmp_path, monkeypatch):
    w = tmp_path / "ws & ü"
    w.mkdir()
    monkeypatch.setattr(WS, "WORKSPACE", w)
    return w


def test_catalog_annotation():
    c = XL.catalog()
    assert c["available"]
    e = {x["id"]: x for x in c["examples"]}
    assert e["goland_wing"]["installed"] and e["goland_wing"]["copyable"]
    assert not e["pazy"]["copyable"] and not e["bscw"]["copyable"]           # local only: never copied / distributed
    assert not e["agard445_6"]["copyable"]                                     # referenced, no folder
    for x in c["examples"]:                                                    # the two status fields stay separate
        assert {"structural_verification", "aeroelastic_validation"} <= set(x["status"])


def test_missing_catalog_is_not_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(XL, "CATALOG", tmp_path / "absent" / "catalog.json")
    c = XL.catalog()
    assert c == {"available": False, "examples": [], "message": c["message"]}
    with pytest.raises(XL.ExampleError) as ei:
        XL.copy("goland_wing")
    assert ei.value.code == "EXAMPLES_NOT_INSTALLED"


def test_copy_goland(ws):
    before = _tree(GOLAND)
    r = XL.copy("goland_wing")
    assert r["status"] == "copied" and r["dir"] == "work/examples/goland_wing"
    dst = ws / "work" / "examples" / "goland_wing"
    after = _tree(dst)
    assert _tree(GOLAND) == before                                             # application tree untouched
    runs = set(r["runs"])
    assert runs == {"quiver/runs/goland_S1_baseline.run.json", "quiver/runs/goland_S1_r2.run.json"}
    for k, h in before.items():                                                # everything else byte-equal
        if k not in runs:
            assert after[k] == h, k
    for rel in runs:
        rp = dst / rel
        run = json.loads(rp.read_text(encoding="utf-8"))
        orig = json.loads((GOLAND / rel).read_text(encoding="utf-8"))
        assert run["case"] == orig["case"] and run["coupling"] == orig["coupling"]   # inside the folder: unchanged
        assert (rp.parent / run["case"]).resolve().is_file()
        assert (rp.parent / run["output"]["dir"]).resolve() == (dst / "output" / run["id"]).resolve()
        store = (rp.parent / run["aero_matrices"]["sources"][0]["path"]).resolve()
        assert store == (ws / "work" / "m11" / "aero_matrices").resolve()          # the workspace store, not the copy
    m = json.loads((dst / XL.MARKER).read_text(encoding="utf-8"))
    assert m["source_tree_sha256"] == {x["id"]: x for x in XL.catalog()["examples"]}["goland_wing"]["tree_sha256"]
    assert not list((ws / "work" / "examples").glob(".*partial*"))
    again = XL.copy("goland_wing")                                             # never replaced
    assert again["status"] == "exists" and _tree(dst) == after
    c = {x["id"]: x for x in XL.catalog()["examples"]}["goland_wing"]["copy"]
    assert c["dir"] == "work/examples/goland_wing" and c["source_changed"] is False


@pytest.mark.parametrize("eid,code", [("pazy", "EXAMPLE_NOT_COPYABLE"), ("bscw", "EXAMPLE_NOT_COPYABLE"),
                                      ("agard445_6", "EXAMPLE_NOT_COPYABLE"), ("nope", "UNKNOWN_EXAMPLE")])
def test_copy_refusals(ws, eid, code):
    with pytest.raises(XL.ExampleError) as ei:
        XL.copy(eid)
    assert ei.value.code == code
    assert not (ws / "work" / "examples").exists() or not any((ws / "work" / "examples").iterdir())


def test_copied_runs_in_gui_catalogue_and_routes(ws):
    XL.copy("goland_wing")
    ids = XL.copied_runs()
    assert set(ids) == {"goland_S1_baseline", "goland_S1_r2"}
    files = D.run_files()
    assert files["goland_S1_baseline"] == ids["goland_S1_baseline"]
    assert D.family("goland_S1_baseline", "benchmark") == "example"
    assert D.family("agard445_6_R", "benchmark") == "agard"                    # unchanged
    st, body = srv.route("GET", "/api/examples", None, None)
    assert st == 200 and body["available"]
    st, body = srv.route("POST", "/api/examples/copy", {"id": "goland_wing"}, None)
    assert st == 200 and body["status"] == "exists"


def test_driver_plans_the_copy(ws):
    """The rewritten run file is accepted by the M9.5 driver (plan only: no DLM, GAF or p-k computation)."""
    XL.copy("goland_wing")
    rp = ws / "work" / "examples" / "goland_wing" / "quiver" / "runs" / "goland_S1_baseline.run.json"
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "aerocase" / "run_flutter.py"), "plan", str(rp)],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "goland_S1_baseline" in p.stdout


def test_installer_offers_examples_as_optional_component():
    """M11 packaging: examples/ is exported from the commit; the installer installs it only with the optional component
    'examples' (the main component excludes it); local-only benchmark data and the M11 translation tools are never bundled."""
    sys.path.insert(0, str(ROOT / "tools" / "packaging"))
    import build_windows as BW
    assert "examples" in BW.INCLUDE
    assert not any(p.startswith(("local_benchmarks", "tools/m11")) for p in BW.INCLUDE)
    iss = (ROOT / "tools" / "packaging" / "quiver.iss").read_text(encoding="utf-8")
    assert '[Components]' in iss and 'Name: "examples";' in iss
    main_line = next(ln for ln in iss.splitlines() if ln.startswith("Source:") and "Components: main" in ln)
    ex_line = next(ln for ln in iss.splitlines() if ln.startswith("Source:") and "Components: examples" in ln)
    assert r'Excludes: "\_internal\app\examples\*,\_internal\app\examples,' in main_line   # files AND the folder
    # (a directory-only pattern "\_internal\app\examples\" did NOT exclude the files: measured with install_test --components main)
    assert r'Source: "{#DistDir}\_internal\app\examples\*"' in ex_line
    assert 'Name: "compact"' in iss                                            # program without the examples


def test_concurrent_copies_give_one_complete_copy(ws):
    """Review A F1: the server is threaded; concurrent copies of one example must yield exactly one complete copy."""
    import threading
    res, errs = [], []

    def go():
        try:
            res.append(XL.copy("goland_wing")["status"])
        except Exception as e:                     # noqa: BLE001 - collected for the assertion
            errs.append(e)
    th = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not errs and sorted(res) == ["copied", "exists", "exists", "exists"]
    root = ws / "work" / "examples"
    assert [p.name for p in root.iterdir()] == ["goland_wing"]                  # no staging folder left behind
    assert _tree(root / "goland_wing").keys() >= _tree(GOLAND).keys()


def test_failed_copy_leaves_nothing_and_staging_is_never_listed(ws, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full (simulated)")
    monkeypatch.setattr(XL, "_rewrite_run", boom)
    with pytest.raises(OSError):
        XL.copy("goland_wing")
    root = ws / "work" / "examples"
    assert not any(root.iterdir())                                             # review A F4: staging removed
    stage = root / ".goland_wing.partial-x"                                    # a leftover from a killed process
    stage.mkdir()
    (stage / XL.MARKER).write_text(json.dumps({"schema": XL.MARKER_SCHEMA, "runs": []}), encoding="utf-8")
    assert XL.copied_runs() == {}


def test_bad_ids_and_incomplete_run_files(ws):
    for bad in ("..", ".", "...", ""):
        with pytest.raises(XL.ExampleError):
            XL.copy_dir(bad)
    XL.copy("goland_wing")
    rp = ws / "work" / "examples" / "goland_wing" / "quiver" / "runs" / "goland_S1_r2.run.json"
    run = json.loads(rp.read_text(encoding="utf-8"))
    del run["output"]
    rp.write_text(json.dumps(run), encoding="utf-8")                           # a user edit left it incomplete
    ids = XL.copied_runs()
    assert "goland_S1_baseline" in ids and "goland_S1_r2" not in ids           # review A F2 / F3
    assert "goland_S1_baseline" in [p["id"] for p in D.catalog()["projects"]]  # the catalogue still loads
