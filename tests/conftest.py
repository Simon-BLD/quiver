"""Shared fixtures: the NASA TP-2015-218765 standard case loaded from data/ (no hard-coded numbers)."""
import functools

import numpy as np
import pytest

from agard_flutter.aeroelastic_system import typical_section_system
from agard_flutter.k_method import k_flutter_points, k_sweep
from agard_flutter.pk_solver import pk_flutter_points, pk_sweep
from agard_flutter.reference_cases import load_tp2015_standard_case


@pytest.fixture(scope="session")
def case():
    return load_tp2015_standard_case()


@pytest.fixture(scope="session")
def system(case):
    return typical_section_system(case.section, case.rho, "project")


@pytest.fixture(scope="session")
def k_result(system):
    sw = k_sweep(system, np.linspace(0.05, 3.0, 300))
    return sw, k_flutter_points(system, sw)


@pytest.fixture(scope="session")
def pk_result(system):
    sw = pk_sweep(system, np.linspace(1.0, 80.0, 80))
    return sw, pk_flutter_points(system, sw)


# ------------------------------------------------------------------------------------------------ full-data profile (M10.4)
# A clean clone skips the tests whose Git-excluded assets (A0 / B0 CalculiX .frd results, Q_ss caches, aero-matrix
# stores, the source artwork folder) are absent; every such skip names the missing asset. On a developer machine that
# HAS the complete datasets, set QUIVER_FULL_DATA=1: a skip for a missing asset then FAILS, so lost coverage cannot pass
# unnoticed. Environment skips (no Firefox, no pywebview / WebView2, not Windows, no git) stay skips.
import os  # noqa: E402
import re  # noqa: E402

_ASSET_SKIP = re.compile(r"not (available|present|found)|unavailable|does not exist|no such file|missing|absent|"
                         r"Git-excluded|cache|store", re.I)
_ENV_SKIP = re.compile(r"Firefox|pywebview|WebView2|\bgit\b(?!-excluded)|Windows only|not installed", re.I)


#: an expected failure (xfail) documents a known numerical or behavioural shortfall; it must never be satisfied by an
#: absent file or module (M18.0, OI-101: in a tree without internal assets such an xfail would "pass" for the wrong reason)
_MISSING_ASSET_ERRORS = (FileNotFoundError, ModuleNotFoundError, ImportError)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if hasattr(rep, "wasxfail") and call.excinfo is not None and call.excinfo.errisinstance(_MISSING_ASSET_ERRORS):
        rep.outcome = "failed"
        rep.longrepr = (f"XFAIL SATISFIED BY A MISSING ASSET ({call.excinfo.typename}: {call.excinfo.value}); an expected "
                        f"failure must fail on its documented reason. Register the test in tests/internal_assets.json "
                        f"if the asset is internal. xfail reason: {rep.wasxfail}")
        del rep.wasxfail
        return
    if os.environ.get("QUIVER_FULL_DATA") != "1" or not rep.skipped or hasattr(rep, "wasxfail"):
        return
    reason = str(rep.longrepr[2]) if isinstance(rep.longrepr, tuple) else str(rep.longrepr)
    msg = full_data_failure(reason)
    if msg:
        rep.outcome = "failed"
        rep.longrepr = msg


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """The same rule for a module skipped as a whole at collection time (pytest.skip(..., allow_module_level=True))."""
    outcome = yield
    rep = outcome.get_result()
    if os.environ.get("QUIVER_FULL_DATA") != "1" or not rep.skipped:
        return
    reason = str(rep.longrepr[2]) if isinstance(rep.longrepr, tuple) else str(rep.longrepr)
    msg = full_data_failure(reason)
    if msg:
        rep.outcome = "failed"
        rep.longrepr = msg


def full_data_failure(reason: str) -> str | None:
    """Failure message of the full-data profile for a skip REASON, or None when the skip is not about a data asset.
    A skip from tests/internal_assets.json always fails here, whatever words its reason contains (M18.0 review C F1)."""
    if "internal asset not present in this tree" in reason:
        return f"FULL-DATA PROFILE (QUIVER_FULL_DATA=1): a required asset is missing - {reason}"
    if _ASSET_SKIP.search(reason) and not _ENV_SKIP.search(reason):
        return f"FULL-DATA PROFILE (QUIVER_FULL_DATA=1): a required asset is missing - {reason}"
    return None


# ------------------------------------------------------------------------------------------------ desktop tests (M14.2)
# The desktop program keeps its window lock, window profile and display settings in the workspace, which is the repository in
# development. A Quiver window that the developer has open holds that lock, so tests of the window failed (M14.1 full run), and
# tests could write into the developer's settings. Every test module that uses the desktop program gets its own files.
@pytest.fixture(scope="module")
def _desktop_profile(tmp_path_factory):
    return tmp_path_factory.mktemp("desktop_profile")


@pytest.fixture(autouse=True)
def _own_desktop_files(request, tmp_path_factory, monkeypatch):
    if "desktop_paths" in request.keywords or "desktop" not in _source(request.node.path):
        return
    import sys
    tools = str(request.config.rootpath / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from gui import desktop as DT
    own = tmp_path_factory.mktemp("desktop")
    monkeypatch.setattr(DT, "LOCK_FILE", own / "desktop.lock")
    monkeypatch.setattr(DT, "SETTINGS_FILE", own / "settings.json")
    monkeypatch.setattr(DT, "PROFILE_DIR", request.getfixturevalue("_desktop_profile"))


@functools.lru_cache(maxsize=None)
def _source(path) -> str:
    return path.read_text(encoding="utf-8")


def pytest_configure(config):
    config.addinivalue_line("markers", "desktop_paths: the test checks the real file locations of the desktop program")


# ------------------------------------------------------------------------------------------------ public tree (M18.0)
# The public source repository is exported from this repository without the AGARD 445.6 data, the frozen evidence and
# the internal tools (release/public/allowlist.json). Tests that need such an internal asset are listed, with the
# reason, in tests/internal_assets.json. They run unchanged wherever the internal data are present (the sentinel
# below). Only in a tree WITHOUT the internal data are they skipped, and every skip names the missing asset; the
# full-data profile (QUIVER_FULL_DATA=1) turns such a skip into a failure, so lost coverage cannot pass unnoticed.
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_TESTS = _Path(__file__).resolve().parent
INTERNAL_SENTINEL = _TESTS.parent / "data" / "benchmark_register.csv"
INTERNAL_REGISTRY = _TESTS / "internal_assets.json"


def internal_registry() -> dict[str, str]:
    """Test node id (or module path) -> reason, from tests/internal_assets.json."""
    if not INTERNAL_REGISTRY.exists():
        return {}
    doc = _json.loads(INTERNAL_REGISTRY.read_text(encoding="utf-8"))
    return {e["test"]: e["reason"] for e in doc["tests"]}


def pytest_collection_modifyitems(config, items):
    if INTERNAL_SENTINEL.exists():
        return
    reg = internal_registry()
    for item in items:
        nid = item.nodeid.replace("\\", "/")
        base = nid.split("[", 1)[0]
        reason = reg.get(nid) or reg.get(base) or reg.get(nid.split("::", 1)[0])   # exact parameter, test, module
        if reason:
            item.add_marker(pytest.mark.skip(reason=f"internal asset not present in this tree: {reason}"))
