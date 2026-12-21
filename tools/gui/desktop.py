"""M10.3 / M10.3a desktop shell (Quiver): the existing GUI in a dedicated application window whose lifetime owns the server.

    .venv\\Scripts\\python tools\\gui\\desktop.py [--port 8766] [--browser auto|webview|edge|chrome|firefox] [--check]
    launch_desktop.cmd

The local server (tools/gui/server.py, unchanged API and security rules: 127.0.0.1 only, Host and Origin checks,
X-AGARD-GUI header on POST, M10.2 execution authorisation and limits) runs in THIS process. Window engines:
  * webview (M10.3a, proof of concept): a native window with an embedded Microsoft Edge WebView2 control, through the
    OPTIONAL packages of requirements-desktop.lock.txt (pywebview, EdgeChromium backend only - never the legacy IE
    control). It loads the server URL; the page can call one Python function, quiver_exit (a close request without
    arguments, decided by close_guard.py); no js_api, pywebview's own file server is not used. Display settings: work/gui/settings.json (M13.2, OI-71), not the web storage, which belongs to a
    port; the profile (cache) is in work/gui/desktop_profile/webview/.
  * Edge / Chrome (Chromium): --app=<url> --user-data-dir=<profile>   (window without browser UI)
  * Firefox: -no-remote -new-instance -wait-for-browser -profile <profile> <url>, with a profile userChrome.css that
    hides the tab and navigation bars
The port (8766, else a free one) carries no state. 'auto' uses webview when pywebview is installed, else Edge, Chrome, Firefox. Profiles: work/gui/desktop_profile/
(Git-ignored). When the window is closed the launcher cancels running jobs (process-tree termination, job records and
logs kept), closes the socket and exits: no orphaned server. If a browser engine returns immediately (an already
running instance took over the URL), the launcher says so and keeps serving until Ctrl+C - it never leaves a server
running silently. The browser launch (launch_gui.cmd) remains available.
"""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gui import server as srv  # noqa: E402
from gui import settings as ST  # noqa: E402
from gui.close_guard import CloseGuard, ask_native  # noqa: E402
from gui.filelock import FileLock  # noqa: E402
from gui.version import VERSION  # noqa: E402

DEFAULT_PORT = 8766                                     # not the browser-launch port: both can run side by side
PROFILE_DIR = srv.D.WORKSPACE / "work" / "gui" / "desktop_profile"   # M10.4: workspace
SETTINGS_FILE = srv.D.WORKSPACE / "work" / "gui" / "settings.json"     # M13.2: shared by all window engines
READY_S = 30.0                                          # time for the own server to identify itself
QUICK_EXIT_S = 5.0                                      # an engine that returns faster did not keep a window
#: Quiver branding (gui/web/brand/README.md): window title and icon. The webview engine is EdgeChromium (Windows) only:
#: the multi-size ICO (16-256 px, simplified small-size mark). The PNG choice for other platforms is kept for a future
#: GTK / Qt engine and is not used today. The Chromium --app windows take the page favicon (gui/web/index.html).
APP_TITLE = srv.PRODUCT
APP_USER_MODEL_ID = "BlueLeafDynamics.Quiver"           # own taskbar group and icon instead of python.exe's
BRAND_ICONS = srv.WEB / "brand" / "icons"

FIREFOX_PREFS = """// written by tools/gui/desktop.py (M10.3): dedicated Quiver window profile
user_pref("toolkit.legacyUserProfileCustomizations.stylesheets", true);
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("browser.aboutwelcome.enabled", false);
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);
user_pref("browser.tabs.warnOnClose", false);
user_pref("browser.sessionstore.resume_from_crash", false);
"""
FIREFOX_CHROME_CSS = """/* M10.3 desktop window: no tab strip / navigation bar (F5 reloads, Ctrl+Shift+I developer tools) */
#TabsToolbar, #nav-bar, #PersonalToolbar { visibility: collapse !important; }
"""


def _candidates() -> dict[str, list[Path]]:
    pf = [os.environ.get(k) for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
    pf = [Path(p) for p in pf if p]
    return {
        "edge": [p / "Microsoft" / "Edge" / "Application" / "msedge.exe" for p in pf],
        "chrome": [p / "Google" / "Chrome" / "Application" / "chrome.exe" for p in pf],
        "firefox": [p / "Mozilla Firefox" / "firefox.exe" for p in pf],
    }


def webview_available() -> bool:
    """pywebview importable (optional requirements-desktop.lock.txt); the WebView2 runtime is checked when it starts."""
    return importlib.util.find_spec("webview") is not None


def find_engine(prefer: str = "auto") -> tuple[str, Path | None] | None:
    """(engine, executable) of an installed window engine: the embedded WebView2 first, then the Chromium engines (true
    app window), then Firefox. The webview engine has no executable (None)."""
    order = ["webview", "edge", "chrome", "firefox"] if prefer == "auto" else [prefer]
    cand = _candidates()
    for name in order:
        if name == "webview":
            if webview_available():
                return "webview", None
            continue
        for p in cand.get(name, []):
            if p.is_file():
                return name, p
        w = shutil.which({"edge": "msedge", "chrome": "chrome", "firefox": "firefox"}[name])
        if w:
            return name, Path(w)
    return None


def engine_argv(engine: str, exe: Path, url: str, profile: Path) -> list[str]:
    profile.mkdir(parents=True, exist_ok=True)
    if engine in ("edge", "chrome"):
        return [str(exe), f"--app={url}", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
                "--window-size=1600,950"]
    (profile / "user.js").write_text(FIREFOX_PREFS, encoding="utf-8")
    (profile / "chrome").mkdir(exist_ok=True)
    (profile / "chrome" / "userChrome.css").write_text(FIREFOX_CHROME_CSS, encoding="utf-8")
    return [str(exe), "-no-remote", "-new-instance", "-wait-for-browser", "-profile", str(profile), url]


def window_icon(platform: str = sys.platform) -> Path | None:
    """Brand icon for the native window: the ICO on Windows, a 256 px PNG elsewhere; None if the asset is missing or
    not a valid ICO / PNG file (the window then opens with the default icon: a cosmetic asset never stops the window)."""
    p = BRAND_ICONS / ("quiver.ico" if platform.startswith("win") else "quiver-256.png")
    magic = b"\x00\x00\x01\x00" if p.suffix == ".ico" else b"\x89PNG\r\n\x1a\n"
    try:
        with open(p, "rb") as f:
            return p if f.read(len(magic)) == magic else None
    except OSError:
        return None


def set_app_user_model_id() -> bool:
    """Windows: give this process its own AppUserModelID so the taskbar groups the window as Quiver with the window icon
    rather than under python.exe. No-op elsewhere; returns whether it was set."""
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes
        return ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID) == 0
    except (AttributeError, OSError, ImportError):
        return False


def run_webview(url: str, *, hidden: bool = False, on_start=None, log=print) -> None:
    """Native window with the embedded WebView2 control; returns when the window is closed (blocks the calling thread,
    which must be the main thread). EdgeChromium only: a missing WebView2 runtime raises instead of falling back to the
    legacy IE control. on_start(window) (tests) runs in pywebview's worker thread after the start.
    M14.2: every way of closing the window goes through close_guard.py (unsaved project changes)."""
    import webview
    win = webview.create_window(APP_TITLE, url, width=1600, height=950, min_size=(900, 600),
                                hidden=hidden, text_select=True)
    guard = CloseGuard(win.evaluate_js, win.destroy, ready=win.events.loaded.is_set, log=log,
                       question=None if hidden else lambda text: ask_native(win.native.Handle.ToInt64(), APP_TITLE, text))
    win.events.closing += guard.closing
    _expose_exit(win)
    store = PROFILE_DIR / "webview"
    store.mkdir(parents=True, exist_ok=True)
    icon = window_icon()
    set_app_user_model_id()
    webview.start(on_start, win, gui="edgechromium", private_mode=False, storage_path=str(store), debug=False,
                  icon=str(icon) if icon else None)


def _expose_exit(win) -> None:
    """File > Exit: the only function of this program that the page can call. It takes nothing, returns nothing and does what a
    click on the X does, so the guard decides. (Not window.close(): the page would first show its own "leave" question, and the
    browser would abort its running requests, e.g. a save, even if the user then cancels.)"""
    def quiver_exit(*_ignored) -> None:
        win.destroy()
    win.expose(quiver_exit)


ALREADY_RUNNING = 4
ENGINE_LOST = 5                 # the window engine handed the window away and no console exists (frozen build)
LOCK_FILE = srv.D.WORKSPACE / "work" / "gui" / "desktop.lock"


class InstanceLock(FileLock):
    """One desktop window per workspace (M10.4): two windows would share one job folder and aero-matrix store through two
    servers. Held for the lifetime of the window (filelock.py). The browser launch (launch_gui.cmd) is not affected."""

    def __init__(self, path: Path = None):
        super().__init__(path or LOCK_FILE)


def run(port: int = DEFAULT_PORT, prefer: str = "auto", window_argv: list[str] | None = None, log=print,
        webview_hook=None, webview_hidden: bool = False) -> int:
    """Start the server, open the window, stop everything when the window closes. window_argv (tests): a command with
    '{url}' placeholders used instead of a browser engine. webview_hook / webview_hidden (tests): see run_webview.
    A second start for the same workspace is refused (ALREADY_RUNNING) while the first window is open."""
    lock = InstanceLock()
    if not lock.acquire():
        log(f"{APP_TITLE} is already running for this workspace: use its open window (or close it first).")
        return ALREADY_RUNNING
    try:
        return _run_unlocked(port, prefer, window_argv, log, webview_hook, webview_hidden)
    except (ServerNotReady, OSError) as e:               # no port at all, or the server does not answer
        log(f"ERROR: the local server could not start ({type(e).__name__}: {e})")
        return 2
    finally:
        lock.release()


def _interactive_console() -> bool:
    """True only when a person can interrupt the process (a console with a TTY); False in the windowed packaged build."""
    try:
        return (not getattr(sys, "frozen", False)) and sys.stdin is not None and sys.stdin.isatty()
    except (OSError, ValueError):
        return False


def _run_unlocked(port, prefer, window_argv, log, webview_hook, webview_hidden) -> int:
    if window_argv is None:
        eng = find_engine(prefer)
        if eng is None:
            log("ERROR: no window engine found (WebView2 via pywebview, Edge, Chrome or Firefox). "
                "Use launch_gui.cmd (browser launch) instead.")
            return 2
        if eng[0] == "webview":
            return _run_with_webview(port, log, webview_hook, webview_hidden)
    httpd, jobs, url, th = _start_server(port, log)
    if window_argv is None:
        argv = engine_argv(eng[0], eng[1], url, PROFILE_DIR / eng[0])
        log(f"{APP_TITLE} {VERSION} desktop (API {srv.API_VERSION}, pid {os.getpid()}) on {url}; window: {eng[0]} ({eng[1]})")
    else:
        argv = [a.replace("{url}", url) for a in window_argv]
    t0 = time.monotonic()
    code = 0
    try:
        win = subprocess.Popen(argv)
        rc = win.wait()
        if time.monotonic() - t0 < QUICK_EXIT_S and window_argv is None:
            if _interactive_console():
                log(f"the window engine returned after {time.monotonic() - t0:.1f} s (exit {rc}): it did not keep its own "
                    f"window (an instance with this profile may already run). Open {url} manually; the server runs until "
                    f"Ctrl+C.")
                while th.is_alive():
                    th.join(0.5)
            else:                       # windowed / packaged: nobody could press Ctrl+C; never keep a hidden server
                log(f"the window engine returned after {time.monotonic() - t0:.1f} s (exit {rc}): it did not keep its own "
                    f"window and there is no console: server stopped (exit {ENGINE_LOST})")
                code = ENGINE_LOST
    except KeyboardInterrupt:
        pass
    except OSError as e:
        log(f"ERROR: cannot start the window engine: {e}")
        code = 2
    finally:
        httpd.shutdown()
        cancelled = srv.close_server(httpd, jobs)
        log(f"window closed: server stopped{', cancelled jobs ' + ', '.join(cancelled) if cancelled else ''} "
            f"(job records and logs kept under work/)")
    return code


class ServerNotReady(RuntimeError):
    """The server of this process did not answer with this process's identity: no window is opened on it."""


def wait_ready(port: int, timeout_s: float = READY_S) -> None:
    """/api/version of 127.0.0.1:port must answer with THIS process's random identity (never another local program's
    server). Direct connection: system proxy settings are not used."""
    t0, why = time.monotonic(), "no answer"
    while time.monotonic() - t0 < timeout_s:
        c = http.client.HTTPConnection(srv.HOST, port, timeout=5)
        try:
            c.request("GET", "/api/version", headers={"Host": f"{srv.HOST}:{port}"})
            r = c.getresponse()
            got = json.loads(r.read(65536))
            if r.status == 200 and isinstance(got, dict) and got.get("instance") == srv.INSTANCE:
                return
            why = "another program answered"
        except (OSError, http.client.HTTPException, ValueError) as e:
            why = f"{type(e).__name__}: {e}"
        finally:
            c.close()
        time.sleep(0.1)
    raise ServerNotReady(f"the local server on port {port} is not ready after {timeout_s:g} s ({why})")


def _start_server(port: int, log, window: str = ""):
    """Server on the preferred port, else on a free one; nothing depends on which (settings: workspace file, OI-71).
    Returns (server, jobs, url, thread) after the server has identified itself."""
    store = ST.SettingsStore(SETTINGS_FILE)
    if store.message:
        log(store.message)
    try:
        httpd, jobs = srv.open_server(port, settings=store, window=window)
    except OSError:
        log(f"port {port} is in use by another program: using a free port instead")
        httpd, jobs = srv.open_server(0, settings=store, window=window)
    th = threading.Thread(target=httpd.serve_forever, name="gui-server", daemon=True)
    th.start()
    try:
        wait_ready(httpd.server_address[1])
    except BaseException:
        httpd.shutdown()
        srv.close_server(httpd, jobs)
        raise
    return httpd, jobs, f"http://{srv.HOST}:{httpd.server_address[1]}/", th


def _run_with_webview(port: int, log, hook, hidden: bool) -> int:
    httpd, jobs, url, _th = _start_server(port, log, "webview")
    log(f"{APP_TITLE} {VERSION} desktop (API {srv.API_VERSION}, pid {os.getpid()}) on {url}; window: embedded WebView2 (pywebview)")
    code = 0
    try:
        run_webview(url, hidden=hidden, on_start=hook, log=log)
    except KeyboardInterrupt:
        pass
    except Exception as e:                       # e.g. no WebView2 runtime: say so; never fall back to the IE control
        log(f"ERROR: the embedded WebView2 window could not start ({type(e).__name__}: {e}). "
            f"Use --browser edge|chrome|firefox or launch_gui.cmd.")
        code = 2
    finally:
        httpd.shutdown()
        cancelled = srv.close_server(httpd, jobs)
        log(f"window closed: server stopped{', cancelled jobs ' + ', '.join(cancelled) if cancelled else ''} "
            f"(job records and logs kept under work/)")
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--browser", choices=["auto", "webview", "edge", "chrome", "firefox"], default="auto")
    ap.add_argument("--check", action="store_true", help="report the window engine that would be used and exit")
    a = ap.parse_args(argv)
    if a.check:
        eng = find_engine(a.browser)
        print(f"{APP_TITLE} {VERSION}")
        print(f"window engine: {eng[0]} ({eng[1] or 'embedded WebView2 via pywebview'})" if eng
              else "window engine: none found (use launch_gui.cmd)")
        return 0 if eng else 2
    return run(a.port, a.browser)


if __name__ == "__main__":
    raise SystemExit(main())
