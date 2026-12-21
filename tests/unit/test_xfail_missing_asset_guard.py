"""An expected failure (xfail) is never satisfied by an absent file or module (M18.0, OI-101; tests/conftest.py).

The guard turns such an xfail into a failure with an explanation, and leaves a genuine xfail (an assertion) and a plain
missing-file error untouched. Run in a separate pytest process on a throw-away test file, with this repository's
conftest loaded as a plugin.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CASES = '''
import pytest

@pytest.mark.xfail(strict=True, reason="documented shortfall")
def test_genuine():
    assert 1 == 2

@pytest.mark.xfail(strict=True, reason="documented shortfall")
def test_missing_file():
    open("this/file/does/not/exist.npz", "rb")

@pytest.mark.xfail(strict=True, reason="documented shortfall")
def test_missing_module():
    import a_module_that_does_not_exist  # noqa: F401

@pytest.fixture
def asset():
    raise FileNotFoundError("fixture asset absent")

@pytest.mark.xfail(strict=True, reason="documented shortfall")
def test_missing_in_fixture(asset):
    pass
'''


def test_xfail_needs_its_documented_reason(tmp_path):
    f = tmp_path / "test_cases.py"
    f.write_text(CASES, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "tests"), str(ROOT / "src")]))
    env.pop("QUIVER_FULL_DATA", None)
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "conftest", "-p", "no:cacheprovider", "-q", "-rxfE",
                        "--rootdir", str(tmp_path), "-c", os.devnull, str(f)],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    out = r.stdout
    assert "XFAIL test_cases.py::test_genuine" in out, out
    for name in ("test_missing_file", "test_missing_module", "test_missing_in_fixture"):
        assert f"test_cases.py::{name}" in out and f"XFAIL test_cases.py::{name}" not in out, out
    assert out.count("XFAIL SATISFIED BY A MISSING ASSET") >= 3, out
    assert "1 xfailed" in out and r.returncode == 1, out
