"""Minimal Marionette (WebDriver-over-TCP) client for headless Firefox, standard library only (M8.4 browser tests).

Firefox's built-in remote protocol is used so that no driver or package has to be installed. A temporary profile is
created per session (downloads disabled, no telemetry, no network): the browser only opens local file:// pages.

    with Firefox() as ff:
        ff.navigate(Path("viewer/agard_results_explorer.html").resolve().as_uri())
        ff.script("return document.title")
        ff.click_at(element_id, 10, 10)     # real pointer input (WebDriver actions)

Firefox is located via the FIREFOX environment variable, then the standard Windows install folders, then PATH.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

ELEMENT = "element-6066-11e4-a52e-4f735466cecf"
PREFS = {
    "browser.shell.checkDefaultBrowser": False, "browser.startup.page": 0, "browser.startup.homepage": "about:blank",
    "datareporting.policy.dataSubmissionEnabled": False, "toolkit.telemetry.enabled": False,
    "app.update.disabledForTesting": True, "browser.download.folderList": 2, "browser.download.useDownloadDir": True,
    "browser.download.always_ask_before_handling_new_types": False, "network.proxy.type": 0,
    "browser.safebrowsing.malware.enabled": False, "browser.safebrowsing.phishing.enabled": False,
    "extensions.update.enabled": False, "browser.aboutwelcome.enabled": False, "remote.prefs.recommended": True,
    "network.captive-portal-service.enabled": False, "network.connectivity-service.enabled": False,
    "layout.css.devPixPerPx": "1.0",
}


def find_firefox() -> str | None:
    cands = [os.environ.get("FIREFOX", "")]
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
        cands.append(str(Path(base) / "Mozilla Firefox" / "firefox.exe"))
    cands.append(shutil.which("firefox") or "")
    return next((c for c in cands if c and Path(c).is_file()), None)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MarionetteError(RuntimeError):
    pass


class Firefox:
    def __init__(self, width: int = 1500, height: int = 950, exe: str | None = None, timeout: float = 60.0,
                 headless: bool = True, prefs: dict | None = None):
        self.exe = exe or find_firefox()
        if not self.exe:
            raise FileNotFoundError("Firefox not found (set FIREFOX)")
        self.size, self.timeout, self._id = (width, height), timeout, 0
        self.headless, self.prefs = headless, prefs or {}      # headless=False: a real window (M14 frame-rate measurements)
        self.proc = self.sock = None
        self.profile = Path(tempfile.mkdtemp(prefix="agx_ff_"))
        self.downloads = self.profile / "downloads"
        self.downloads.mkdir()

    # ---- lifecycle ----
    def __enter__(self):
        port = _free_port()
        prefs = dict(PREFS, **{"marionette.port": port, "browser.download.dir": str(self.downloads)}, **self.prefs)
        (self.profile / "user.js").write_text("".join(f"user_pref({json.dumps(k)}, {json.dumps(v)});\n" for k, v in prefs.items()), encoding="utf-8")
        env = dict(os.environ)
        if self.headless:
            env.update(MOZ_HEADLESS="1", MOZ_HEADLESS_WIDTH=str(self.size[0]), MOZ_HEADLESS_HEIGHT=str(self.size[1]))
        self.proc = subprocess.Popen([self.exe, *(["--headless"] if self.headless else []), "--marionette", "--no-remote", "--profile", str(self.profile)],
                                     env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
                break
            except OSError:
                if time.time() - t0 > self.timeout or self.proc.poll() is not None:
                    self.close()
                    raise MarionetteError("Marionette did not start")
                time.sleep(0.25)
        self.sock.settimeout(self.timeout)
        self._buf = b""
        self._read()                                             # server hello
        self.cmd("WebDriver:NewSession", {"capabilities": {"alwaysMatch": {"acceptInsecureCerts": False}}})
        self.cmd("WebDriver:SetWindowRect", {"width": self.size[0], "height": self.size[1]})
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            if self.sock:
                try:
                    self.cmd("Marionette:Quit", {"flags": ["eForceQuit"]})
                except Exception:
                    pass
                self.sock.close()
        finally:
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            shutil.rmtree(self.profile, ignore_errors=True)

    # ---- protocol: "<len>:<json>" frames; request [0, id, name, params], response [1, id, error, result] ----
    def _read(self):
        while b":" not in self._buf:
            self._recv()
        n, rest = self._buf.split(b":", 1)
        n = int(n)
        self._buf = rest
        while len(self._buf) < n:
            self._recv()
        msg, self._buf = self._buf[:n], self._buf[n:]
        return json.loads(msg)

    def _recv(self):
        chunk = self.sock.recv(1 << 20)
        if not chunk:
            raise MarionetteError("connection closed")
        self._buf += chunk

    def cmd(self, name: str, params: dict | None = None):
        self._id += 1
        data = json.dumps([0, self._id, name, params or {}]).encode()
        self.sock.sendall(str(len(data)).encode() + b":" + data)
        while True:
            r = self._read()
            if isinstance(r, list) and r[0] == 1 and r[1] == self._id:
                if r[2]:
                    raise MarionetteError(f"{name}: {r[2].get('error')}: {r[2].get('message')}")
                res = r[3]
                return res.get("value", res) if isinstance(res, dict) else res

    # ---- helpers ----
    def navigate(self, url: str):
        self.cmd("WebDriver:Navigate", {"url": url})

    def script(self, js: str, *args):
        return self.cmd("WebDriver:ExecuteScript", {"script": js, "args": list(args)})

    def find(self, css: str) -> dict:
        return self.cmd("WebDriver:FindElement", {"using": "css selector", "value": css})

    def eid(self, css: str) -> str:
        e = self.find(css)
        return e[ELEMENT] if isinstance(e, dict) else e

    def click(self, css: str):
        self.cmd("WebDriver:ElementClick", {"id": self.eid(css)})

    def send_keys(self, css: str, text: str):
        self.cmd("WebDriver:ElementSendKeys", {"id": self.eid(css), "text": text})

    def actions(self, actions: list):
        self.cmd("WebDriver:PerformActions", {"actions": actions})
        self.cmd("WebDriver:ReleaseActions")

    def _origin(self, css):
        return {ELEMENT: self.eid(css)}

    def click_at(self, css: str, x: float, y: float):
        """Real pointer click at offset (x, y) from the element's centre (WebDriver element origin)."""
        self.actions([{"type": "pointer", "id": "mouse", "parameters": {"pointerType": "mouse"}, "actions": [
            {"type": "pointerMove", "duration": 0, "origin": self._origin(css), "x": int(round(x)), "y": int(round(y))},
            {"type": "pointerDown", "button": 0}, {"type": "pointerUp", "button": 0}]}])

    def hover_at(self, css: str, x: float, y: float):
        self.actions([{"type": "pointer", "id": "mouse", "parameters": {"pointerType": "mouse"}, "actions": [
            {"type": "pointerMove", "duration": 0, "origin": self._origin(css), "x": int(round(x)), "y": int(round(y))}]}])

    def drag(self, css: str, dx: float, dy: float, steps: int = 8):
        acts = [{"type": "pointerMove", "duration": 0, "origin": self._origin(css), "x": 0, "y": 0}, {"type": "pointerDown", "button": 0}]
        acts += [{"type": "pointerMove", "duration": 20, "origin": "pointer", "x": int(dx / steps), "y": int(dy / steps)} for _ in range(steps)]
        acts.append({"type": "pointerUp", "button": 0})
        self.actions([{"type": "pointer", "id": "mouse", "parameters": {"pointerType": "mouse"}, "actions": acts}])

    def keys(self, *keys: str):
        acts = []
        for k in keys:
            acts += [{"type": "keyDown", "value": k}, {"type": "keyUp", "value": k}]
        self.actions([{"type": "key", "id": "kbd", "actions": acts}])

    def screenshot(self, path: Path | None = None, css: str | None = None) -> bytes:
        p = {"full": False, "hash": False}
        if css:
            p["id"] = self.eid(css)
        png = base64.b64decode(self.cmd("WebDriver:TakeScreenshot", p))
        if path:
            Path(path).write_bytes(png)
        return png
