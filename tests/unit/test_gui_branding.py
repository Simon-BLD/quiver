"""Quiver branding of the GUI (gui/web/brand/, user guide section 12). No numerical content.

Covers: every brand asset referenced by the page exists and is served (relative path, correct MIME, no-store like the
rest of the UI, the ICO included); the SVGs are self-contained (no script, no external reference); the application
copy equals the supplied source folder quiver-brand/ when that folder is present; the API identity is unchanged and
reports the product; desktop window title / icon selection per platform; in a real browser (headless Firefox): the
wordmark variant follows the theme switch without a reload, both variants load, the header stays compact, the About
block (head of the status dialog) shows the signature variant of the active theme, no page errors.
"""
from __future__ import annotations

import hashlib
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "viewer"))

from gui import desktop as DT  # noqa: E402
from gui import server as srv  # noqa: E402

BRAND = ROOT / "gui" / "web" / "brand"
SOURCE = ROOT / "quiver-brand"                       # supplied artwork (untracked source folder, optional)


def _page_refs() -> list[str]:
    html = (ROOT / "gui" / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "gui" / "web" / "js" / "app.js").read_text(encoding="utf-8")
    return sorted(set(re.findall(r"""brand/[\w./-]+\.(?:svg|png|ico)""", html + js)))


@pytest.fixture(scope="module")
def server():
    httpd, jobs = srv.open_server(0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()
    srv.close_server(httpd, jobs)


def test_page_references_resolve_and_are_served_with_the_right_type(server):
    refs = _page_refs()
    need = {"brand/wordmark-light.svg", "brand/wordmark-dark.svg", "brand/wordmark-light.png", "brand/wordmark-dark.png",
            "brand/signature-light.svg", "brand/signature-dark.svg", "brand/icons/quiver.ico", "brand/icons/quiver-32.png"}
    assert need <= set(refs), sorted(need - set(refs))
    types = {".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}
    for r in refs:
        assert (ROOT / "gui" / "web" / r).is_file(), r
        with urllib.request.urlopen(server + r, timeout=10) as resp:
            body = resp.read()
            assert resp.status == 200 and resp.headers["Content-Type"] == types[Path(r).suffix], r
            assert resp.headers["Cache-Control"] == "no-store"                  # never a stale UI asset
            assert body == (ROOT / "gui" / "web" / r).read_bytes()
    with urllib.request.urlopen(server + "brand/icons/quiver.ico", timeout=10) as resp:
        ico = resp.read()
    n = int.from_bytes(ico[4:6], "little")
    sizes = {ico[6 + 16 * i] or 256 for i in range(n)}                     # directory entries; 0 means 256 px
    assert ico[:4] == b"\x00\x00\x01\x00" and {16, 32, 48, 256} <= sizes   # multi-size, high-DPI Windows icon


def test_svg_artwork_is_self_contained():
    for p in BRAND.glob("*.svg"):
        s = p.read_text(encoding="utf-8")
        assert "<script" not in s and "<image" not in s and "<foreignObject" not in s, p.name
        assert not re.search(r"""(?:href|src)\s*=\s*["'](?!#)""", s), p.name          # internal #ids only


@pytest.mark.skipif(not SOURCE.is_dir(), reason="supplied source folder quiver-brand/ not present (clean clone)")
def test_application_assets_are_the_supplied_artwork_unchanged():
    def digest(d):
        return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob("*") if p.is_file()}
    assert digest(BRAND) == digest(SOURCE)


def test_api_identity_kept_and_product_reported():
    v = srv.version_info()
    assert v["app"] == "aeroelastic-workbench" and v["product"] == "Quiver"


def test_desktop_title_and_icon_selection():
    assert DT.APP_TITLE == "Quiver"
    assert DT.window_icon("win32").name == "quiver.ico"
    assert DT.window_icon("linux").name == "quiver-256.png"
    assert DT.window_icon("win32").is_relative_to(ROOT)                # located from the code, not the working dir


def test_invalid_or_missing_icon_never_stops_the_window(tmp_path, monkeypatch):
    (tmp_path / "quiver.ico").write_bytes(b"not an icon")
    monkeypatch.setattr(DT, "BRAND_ICONS", tmp_path)
    assert DT.window_icon("win32") is None                              # corrupt: default icon instead
    assert DT.window_icon("linux") is None                              # missing


# ------------------------------------------------------------------------------------------------- real browser
def _firefox():
    try:
        from marionette import Firefox, find_firefox
    except ImportError:
        return None, None
    return Firefox, find_firefox()


STATE = """const shown = s => [...document.querySelectorAll(s)].filter(i => i.getClientRects().length > 0);
const w = shown('.topbar .brand-mark'), sig = shown('#modal .brand-sig');
return {theme: document.documentElement.dataset.theme, marker: window.__brandMarker || null, title: document.title,
        mark: w.map(i => i.getAttribute('src')), loaded: [...document.querySelectorAll('.brand-mark')].every(i => i.complete && i.naturalWidth > 0),
        h: w.length ? w[0].getBoundingClientRect().height : 0, wpx: w.length ? w[0].getBoundingClientRect().width : 0,
        sig: sig.map(i => i.getAttribute('src')), sigLoaded: sig.every(i => i.complete && i.naturalWidth > 0),
        errors: window.__guiErrors || []};"""


def test_theme_switch_swaps_the_brand_variant_without_reload(server):
    Firefox, exe = _firefox()
    if exe is None:
        pytest.skip("Firefox not installed")
    with Firefox(width=1600, height=950) as ff:
        ff.navigate(server)
        ff.script("localStorage.clear()")
        ff.navigate(server)
        t0 = time.time()
        while not ff.script("return !!(window.__gui && window.__gui.S.res)") and time.time() - t0 < 120:
            time.sleep(0.2)
        ff.script("window.__brandMarker = 'same-document'")
        s0 = ff.script(STATE)
        assert s0["title"].startswith("Quiver") and s0["theme"] == "dark"
        assert s0["mark"] == ["brand/wordmark-dark.svg"] and s0["loaded"]
        assert 24 <= s0["h"] <= 36 and s0["wpx"] < 100                       # compact; M14.1: 26 px in the 34 px menu bar
        ff.click("#btn-theme")
        s1 = ff.script(STATE)
        assert s1["theme"] == "light" and s1["mark"] == ["brand/wordmark-light.svg"]
        assert s1["marker"] == "same-document"                              # no reload, no restart
        ff.click("#btn-status")
        t0 = time.time()                                                    # the image loads asynchronously
        while not ff.script(STATE)["sigLoaded"] and time.time() - t0 < 5:
            time.sleep(0.1)
        s2 = ff.script(STATE)
        assert s2["sig"] == ["brand/signature-light.svg"] and s2["sigLoaded"]
        assert "BlueLeaf Dynamics GmbH" in ff.script("return document.querySelector('#modal-body .about').textContent")
        assert ff.script("return document.querySelector('#modal-title').textContent").startswith("About Quiver")
        ff.script("document.querySelector('#btn-theme').click()")         # switch while the dialog is open
        s3 = ff.script(STATE)
        assert s3["theme"] == "dark" and s3["sig"] == ["brand/signature-dark.svg"] and s3["mark"] == ["brand/wordmark-dark.svg"]
        assert s3["marker"] == "same-document" and s3["errors"] == []
        ff.script("document.querySelector('#btn-theme').click()")
        ff.navigate(server)                                                 # the choice persists (existing aw.theme)
        s4 = ff.script(STATE)
        assert s4["theme"] == "light" and s4["mark"] == ["brand/wordmark-light.svg"] and s4["marker"] is None


@pytest.mark.skipif(not DT.webview_available(), reason="optional pywebview (requirements-desktop.lock.txt) not installed")
@pytest.mark.skipif(sys.platform != "win32", reason="WebView2 window: Windows only")
def test_webview2_window_carries_the_quiver_title_and_icon():
    seen, logs = {}, []

    def hook(win):
        t0 = time.time()
        while time.time() - t0 < 90 and not win.evaluate_js("!!(window.__gui && window.__gui.S.res)"):
            time.sleep(0.3)
        seen["doc"] = win.evaluate_js("document.title")
        seen["mark"] = win.evaluate_js("[...document.querySelectorAll('.topbar .brand-mark')]"
                                       ".filter(i => i.getClientRects().length && i.naturalWidth > 0).map(i => i.getAttribute('src'))")
        seen["title"] = win.title
        ic = win.native.Icon
        seen["icon"] = (int(ic.Width), int(ic.Height)) if ic is not None else None
        import webview
        seen["icon_file"] = webview._state["icon"]                     # what the WinForms form loaded (pywebview 6.2)
        win.destroy()

    rc = DT.run(0, "webview", log=logs.append, webview_hook=hook, webview_hidden=True)
    assert rc == 0 and seen["title"] == "Quiver" and seen["doc"].startswith("Quiver")
    assert seen["mark"] == ["brand/wordmark-dark.svg"] or seen["mark"] == ["brand/wordmark-light.svg"]
    assert seen["icon"] is not None and seen["icon"][0] >= 16
    assert Path(seen["icon_file"]) == DT.window_icon()                  # the Quiver ICO, not python.exe's icon
    assert any(x.startswith(f"Quiver {DT.VERSION} desktop") for x in logs)


def test_client_disconnects_are_not_reported_as_server_errors(capsys):
    httpd, jobs = srv.open_server(0)
    try:
        for exc, reported in ((ConnectionAbortedError(10053, "aborted"), False), (BrokenPipeError(), False),
                              (ValueError("real defect"), True)):
            try:
                raise exc
            except Exception:
                httpd.handle_error(None, ("127.0.0.1", 1))
            err = capsys.readouterr().err
            assert ("Traceback" in err) is reported, type(exc).__name__
    finally:
        srv.close_server(httpd, jobs)
