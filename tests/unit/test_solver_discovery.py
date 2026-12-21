"""M8.3 / CP-001 / OI-47: portable CalculiX discovery (pre-registered tests D1-D13, docs/m8_3_preregistration.md §3).

Mock executables are empty files in temporary directories; no solver is executed (subprocess.run is monkeypatched
where a call would happen)."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

from agard_flutter import solver_discovery as sd
from agard_flutter.reference_cases import ROOT
from agard_flutter.structure import calculix as cx

EXT = ".exe" if os.name == "nt" else ""


def fake(d, name="ccx_dynamic"):
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}{EXT}"
    p.write_bytes(b"MZ fake solver " + name.encode())
    if os.name != "nt":
        p.chmod(0o755)
    return p


@pytest.fixture
def env(tmp_path):
    """Isolated environment: empty project root, no AGARD_CCX, PATH pointing only to an empty directory."""
    (tmp_path / "proj").mkdir()
    (tmp_path / "empty").mkdir()
    return {"PATH": str(tmp_path / "empty"), "PATHEXT": ".COM;.EXE;.BAT;.CMD"}


def find(tmp_path, environ, exe=None):
    return sd.find_ccx(exe, environ=environ, project_root=tmp_path / "proj")


def test_D1_explicit_argument_wins(tmp_path, env):
    a, b = fake(tmp_path / "a"), fake(tmp_path / "b")
    sel = find(tmp_path, dict(env, AGARD_CCX=str(b)), exe=a)
    assert sel.path == a.resolve() and sel.source == "argument"


@pytest.mark.parametrize("bad", ["missing", "directory", "empty"])
def test_D2_explicit_invalid_never_falls_back(tmp_path, env, bad):
    good = fake(tmp_path / "good")
    exe = {"missing": tmp_path / "nope" / "ccx.exe", "directory": tmp_path / "good", "empty": ""}[bad]
    with pytest.raises(sd.SolverPathInvalid, match="No other source was tried"):
        find(tmp_path, dict(env, AGARD_CCX=str(good)), exe=exe)


def test_D3_env_precedes_config_and_path(tmp_path, env):
    e, c, p = fake(tmp_path / "e"), fake(tmp_path / "c"), fake(tmp_path / "p")
    (tmp_path / "proj" / "local_config.json").write_text(json.dumps({"ccx_exe": str(c)}), encoding="utf-8")
    sel = find(tmp_path, dict(env, AGARD_CCX=str(e), PATH=str(p.parent)))
    assert sel.path == e.resolve() and sel.source == "env:AGARD_CCX"


def test_D4_invalid_env_never_falls_back(tmp_path, env):
    c, p = fake(tmp_path / "c"), fake(tmp_path / "p")
    (tmp_path / "proj" / "local_config.json").write_text(json.dumps({"ccx_exe": str(c)}), encoding="utf-8")
    with pytest.raises(sd.SolverPathInvalid, match="AGARD_CCX"):
        find(tmp_path, dict(env, AGARD_CCX=str(tmp_path / "missing.exe"), PATH=str(p.parent)))


def test_D5_empty_env_counts_as_unset(tmp_path, env):
    p = fake(tmp_path / "p")
    sel = find(tmp_path, dict(env, AGARD_CCX="  ", PATH=str(p.parent)))
    assert sel.source == "PATH"


@pytest.mark.parametrize("relative", [False, True])
def test_D6_local_config_absolute_and_relative(tmp_path, env, relative):
    c = fake(tmp_path / "proj" / "solver")
    val = "solver/" + c.name if relative else str(c)
    (tmp_path / "proj" / "local_config.json").write_text(json.dumps({"ccx_exe": val}), encoding="utf-8")
    sel = find(tmp_path, env)
    assert sel.path == c.resolve() and sel.source == "local_config.json"


@pytest.mark.parametrize("content,exc", [
    ("{not json", sd.SolverConfigError),
    ("[1, 2]", sd.SolverConfigError),
    ('{"ccx_exe": ""}', sd.SolverConfigError),
    ('{"ccx_exe": 5}', sd.SolverConfigError),
    ('{"ccx_exe": "C:/definitely/not/here/ccx.exe"}', sd.SolverPathInvalid),
])
def test_D7_invalid_local_config_never_falls_back(tmp_path, env, content, exc):
    p = fake(tmp_path / "p")
    (tmp_path / "proj" / "local_config.json").write_text(content, encoding="utf-8")
    with pytest.raises(exc):
        find(tmp_path, dict(env, PATH=str(p.parent)))


def test_D7b_config_without_key_does_not_configure_ccx(tmp_path, env):
    p = fake(tmp_path / "p")
    (tmp_path / "proj" / "local_config.json").write_text('{"other_setting": 1}', encoding="utf-8")
    assert find(tmp_path, dict(env, PATH=str(p.parent))).source == "PATH"


def test_D8_path_name_precedence_order_and_no_cwd(tmp_path, env, monkeypatch):
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    plain = fake(d1, "ccx")
    dyn = fake(d2, "ccx_dynamic")
    path = os.pathsep.join([str(d1), str(d2)])
    assert find(tmp_path, dict(env, PATH=path)).path == dyn.resolve()          # ccx_dynamic preferred over ccx
    fake(d1, "ccx_dynamic")
    assert find(tmp_path, dict(env, PATH=path)).path == (d1 / f"ccx_dynamic{EXT}").resolve()   # PATH order
    assert find(tmp_path, dict(env, PATH=f'"{d2}"')).path == dyn.resolve()     # quoted PATH entries
    cwd = tmp_path / "cwd"
    fake(cwd)
    monkeypatch.chdir(cwd)
    with pytest.raises(sd.SolverNotConfigured):                                 # current directory is never searched
        find(tmp_path, env)
    del plain


def test_D9_nothing_configured_gives_actionable_error(tmp_path, env):
    with pytest.raises(sd.SolverNotConfigured) as e:
        find(tmp_path, env)
    msg = str(e.value)
    assert "AGARD_CCX" in msg and "local_config.json" in msg and "calculix_executable.md" in msg
    assert isinstance(e.value, FileNotFoundError)            # regression tests skip on FileNotFoundError


def test_D10_no_downloads_fallback(tmp_path, env, monkeypatch):
    home = tmp_path / "home"
    fake(home / "Downloads" / "PrePoMax v3.0.0" / "PrePoMax v3.0.0" / "Solver")
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(home))
    with pytest.raises(sd.SolverNotConfigured):
        find(tmp_path, dict(env, HOME=str(home), USERPROFILE=str(home)))
    assert not hasattr(cx, "DEFAULT_CCX")


def test_D11_calculix_passes_exe_through_and_reports_provenance(tmp_path, monkeypatch):
    exe = fake(tmp_path / "x")
    calls = []

    class Done:
        stdout, stderr, returncode = "This is Version 2.22\n", "", 0

    def fake_run(argv, **kw):
        calls.append(argv)
        if "-i" in argv:
            (kw["cwd"] / f"{argv[-1]}.frd").write_text("", encoding="ascii")
        return Done()

    monkeypatch.setattr(cx.subprocess, "run", fake_run)
    monkeypatch.delenv("AGARD_CCX", raising=False)
    assert cx.ccx_version(exe) == "2.22" and calls[-1][0] == str(exe.resolve())
    inp = tmp_path / "job" / "m.inp"
    inp.parent.mkdir()
    inp.write_text("*HEADING\n", encoding="ascii")
    cx.run(inp, exe=exe)
    assert calls[-1][0] == str(exe.resolve()) and calls[-1][1:] == ["-i", "m"]
    prov = cx.ccx_provenance(exe)
    assert prov["source"] == "argument" and prov["bytes"] == exe.stat().st_size and prov["version"] == "2.22"
    assert prov["sha256"] == hashlib.sha256(exe.read_bytes()).hexdigest()
    with pytest.raises(sd.SolverPathInvalid):
        cx.run(inp, exe=tmp_path / "missing.exe")


def test_D12_verify_all_and_runtime_select_the_same_executable(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    import verify_all as va
    exe = fake(tmp_path / "x")
    monkeypatch.setenv("AGARD_CCX", str(exe))
    assert cx.ccx_exe() == exe.resolve() and cx.ccx_selection().source == "env:AGARD_CCX"
    rep = va.run(["calculix"])
    row = rep.rows[-1]
    assert "env:AGARD_CCX" in row[1] and row[2] == va.CHECKSUM      # a fake build is never accepted as the recorded one
    monkeypatch.setenv("AGARD_CCX", str(tmp_path / "missing.exe"))
    rep = va.run(["calculix"])
    assert rep.rows[-1][2] == va.OPTIONAL and "INVALID" in rep.rows[-1][1]


def test_D13_no_machine_specific_solver_path_in_code():
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "src", "tools", "tests"], capture_output=True, text=True)
    if files.returncode != 0:
        pytest.skip("git not available")
    tracked = [ROOT / f for f in files.stdout.split() if f.endswith(".py")]
    # tracked + new (not yet committed) python files of this change
    tracked += [p for p in (ROOT / "src").rglob("*.py")] + [p for p in (ROOT / "tools").rglob("*.py") if "__pycache__" not in p.parts]
    me = os.path.basename(__file__)
    bad = []
    for p in set(tracked):
        if not p.exists() or p.name == me:
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        if "PrePoMax v3.0.0" in t or '"Downloads"' in t or "C:\\Users\\" in t or "C:/Users/" in t:
            bad.append(str(p.relative_to(ROOT)))
    assert not bad, bad
