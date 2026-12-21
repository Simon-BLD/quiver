"""Full-data test profile (M10.4, tests/conftest.py): with QUIVER_FULL_DATA=1 a skip for a missing data asset fails."""
import conftest


def test_asset_skips_become_failures():
    for reason in ("A0 .frd not available (Git-excluded FE output)", "Q_ss cache missing", "aero-matrix store absent",
                   "quiver-brand/ not present",
                   "FE results not found", "Q_ss table unavailable", "A0 .frd does not exist"):
        assert conftest.full_data_failure(reason).startswith("FULL-DATA PROFILE")


def test_environment_skips_stay_skips():
    for reason in ("Firefox not installed", "pywebview not available", "WebView2 runtime missing", "Windows only",
                   "git not available", "git binary missing"):
        assert conftest.full_data_failure(reason) is None


def test_registered_internal_asset_skips_always_fail():
    """A skip from tests/internal_assets.json fails in the full-data profile even when its reason names an environment
    word (M18.0, Codex review C F1: "internal Git history" matched the git environment exemption)."""
    for reason in ("internal asset not present in this tree: internal Git history and internal tool x.py",
                   "internal asset not present in this tree: needs Firefox profile data",
                   "internal asset not present in this tree: AGARD 445.6 run agard445_6_R (class 5 data, local only)"):
        assert conftest.full_data_failure(reason).startswith("FULL-DATA PROFILE")
