"""M10 aeroelastic analysis GUI preview: local web server (Python standard library only; no network access).

    .venv\\Scripts\\python tools\\gui\\server.py [--port 8765] [--no-browser]

Serves gui/web/ and a read-only JSON API over the existing records (tools/gui/data.py) plus bounded, cancellable
execution of catalogued M9.5 runs (tools/gui/jobs.py). Listens on 127.0.0.1 only; requests with another Host header are
refused (DNS rebinding), state-changing requests (POST) need the header X-AGARD-GUI: 1 (cross-site requests) and,
when the browser sends an Origin header, an Origin of this server (M10.3; defence in depth). M13.2: the API also refuses
requests that the browser marks as sent by another site or another local port (Sec-Fetch-Site), and the page cannot be
framed.

API (JSON):
  GET  /api/catalog                      projects (run files), sweeps, result availability and classification, status
  GET  /api/project/<run>                case provenance, coupling method / quality / capability ladder / warnings
  GET  /api/geometry/<run>               interface points, DLM panel mesh, structural mode shapes on both
  GET  /api/results/<run>/<sweep>        V-g / V-f, candidates, eigenvectors, GAF, stability, references, provenance
  POST /api/validate/<run>               M9.1 case validation (no numerical work)
  POST /api/plan/<run>                   M9.5 plan: reused / missing aerodynamic matrices (no numerical work)
  POST /api/jobs        {"run", "timeout_s"}   bounded execution (only if the plan needs no DLM computation)
  GET  /api/jobs, /api/jobs/<id>;  POST /api/jobs/<id>/cancel
  GET  /api/version                      server identity (API generation, pid, start time)
  GET  /api/docs/user_guide              M14.1: text of docs/gui/user_guide.md for Help > User Guide
  GET  /api/fullfem/<run>                M10.3: FE model linked to the run by record + modal-basis check (tools/gui/fullfem.py)
  POST /api/exec/plan  {project, budget_s}        M10.2: execution plan + authorisation dialog data of a saved project
  POST /api/exec/start {project, plan_hash, budget_s, authorize_compute, acknowledge_unverified}
                                         M10.2: authorised run of a saved GUI project (tools/gui/execution.py)
  M10.1 FEM viewer and FEM-DLM preprocessor: /api/fem/*, /api/prep/* (tools/gui/prep_api.py)
  GET  /api/examples                     M11: example library (examples/catalog.json; {"available": false} if not installed)
  GET  /api/post/{availability,pressure,work,diagnostics,sync}/<run>/<sweep>, /api/post/field/<run>/<sweep>/<point>
                                         M12 postprocessing of stored results (tools/gui/post.py; src postproc SR-006)
  POST /api/post/export {run, sweep, kind, format, point, theta_deg}; POST /api/post/image {run, sweep, format, data, ...}
                                         M12 exports to the workspace work/exports/ (tools/gui/post_export.py)
  POST /api/settings {set, remove, legacy}   M13.2: display settings of the desktop window (tools/gui/settings.py); only when the
                                         desktop shell opened the server with a settings store, else NOT_FOUND
  POST /api/examples/copy {id[, new_folder]}  M11: copy a public example to work/examples/<id>/ (never replaces; M13: new_folder
                                         true -> <id>-2, ... with suffixed run ids; tools/gui/examples.py)
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import os
import secrets
import socket
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gui import data as D  # noqa: E402
from gui import examples as XL  # noqa: E402
from gui import execution as EX  # noqa: E402
from gui import fullfem as FF  # noqa: E402
from gui import post as PO  # noqa: E402  (M12 postprocessing)
from gui import post_export as PX  # noqa: E402
from gui import prep_api  # noqa: E402
from gui import settings as ST  # noqa: E402
from gui import version as VER  # noqa: E402
from gui.jobs import JobError, JobManager  # noqa: E402

WEB = ROOT / "gui" / "web"
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json",
                ".ico": "image/x-icon"}              # .ico: the Quiver favicon (gui/web/brand/icons/quiver.ico)
HOST = "127.0.0.1"
#: user-facing product name (branding, gui/web/brand/README.md); the API identity "app" below stays unchanged
PRODUCT = "Quiver"
#: API generation served by this process; the page compares it with its own (gui/web/js/app.js API_EXPECTED) and refuses
#: to work against a different server (e.g. a stale older server still listening on the port)
API_VERSION = "m13"
#: random identity of this process: the desktop launcher opens its window only on the server that answers with it
INSTANCE = secrets.token_hex(16)
BOOT = b'<script id="quiver-boot" type="application/json">{}</script>'      # in gui/web/index.html; filled when served
STARTED_UTC = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
MAX_BODY = 4 * 1024 * 1024                             # POST bodies: job requests and preprocessor recipes (node lists)


def route(method: str, path: str, body: dict | None, jobs: JobManager):
    """Dispatch one API request; returns (status, payload). Raises GuiDataError / JobError for refusals."""
    parts = [unquote(p) for p in path.strip("/").split("/")][1:]          # after "api"
    r = prep_api.route(method, parts, body)                                 # M10.1 FEM viewer / preprocessor
    if r is not None:
        return r
    if method == "GET":
        if parts == ["version"]:
            return 200, version_info()
        if parts == ["docs", "user_guide"]:                                 # M14.1 Help > User Guide: this one file, read-only
            return 200, {"file": "docs/gui/user_guide.md", "text": (ROOT / "docs" / "gui" / "user_guide.md").read_text(encoding="utf-8")}
        if parts == ["catalog"]:
            return 200, D.catalog()
        if parts == ["examples"]:                                       # M11: example library (read only)
            return 200, XL.catalog()
        if parts == ["status"]:
            return 200, D.status()
        if len(parts) == 2 and parts[0] == "project":
            return 200, D.project(parts[1])
        if len(parts) == 2 and parts[0] == "geometry":
            return 200, D.geometry(parts[1])
        if len(parts) == 2 and parts[0] == "fullfem":                 # M10.3: actual FE mesh of the run's model
            return 200, FF.info(parts[1])
        if len(parts) == 3 and parts[0] == "results":
            return 200, D.results(parts[1], parts[2])
        if len(parts) == 4 and parts[0] == "post" and parts[1] in ("availability", "pressure", "work", "diagnostics", "sync"):
            return 200, getattr(PO, parts[1])(parts[2], parts[3])
        if len(parts) in (4, 5) and parts[:2] == ["post", "field"]:
            return 200, PO.field(parts[2], parts[3], parts[4] if len(parts) == 5 else "crit")
        if parts == ["jobs"]:
            return 200, {"jobs": jobs.list()}
        if len(parts) == 2 and parts[0] == "jobs":
            return 200, jobs.get(parts[1])
    if method == "POST":
        if parts == ["post", "export"]:                                  # M12: CSV / VTK export to work/exports/
            return 200, PX.export(body or {})
        if parts == ["post", "image"]:                                   # M12: PNG / SVG figure with metadata
            return 200, PX.image(body or {})
        if parts == ["examples", "copy"]:                               # M11: copy a public example to the workspace
            return 200, XL.copy(str((body or {}).get("id", "")), new_folder=(body or {}).get("new_folder") is True)
        if len(parts) == 2 and parts[0] == "validate":
            return 200, D.validate_case(parts[1])
        if len(parts) == 2 and parts[0] == "plan":
            return 200, D.plan(parts[1])
        if parts == ["jobs"]:
            b = body or {}
            return 200, jobs.start(str(b.get("run", "")), b.get("timeout_s"))
        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "cancel":
            return 200, jobs.cancel(parts[1])
        if parts == ["exec", "plan"]:                       # M10.2: plan + confirmation of a SAVED GUI project (no work)
            b = body or {}
            return 200, EX.execution_plan(str(b.get("project", "")), b.get("budget_s"))
        if parts == ["exec", "start"]:                      # M10.2: authorised start (plan hash re-checked server-side)
            b = body or {}
            return 200, EX.start(jobs, str(b.get("project", "")), b.get("plan_hash"), b.get("budget_s"),
                                 authorize_compute=b.get("authorize_compute") is True,
                                 acknowledge_unverified=b.get("acknowledge_unverified") is True)
    return 404, {"error": "NOT_FOUND", "message": f"no API route {method} {path} in this server (API {API_VERSION}); "
                 "if the page is newer than the server, a stale server may be answering on this port: stop it and restart"}


def version_info() -> dict:
    return {"app": "aeroelastic-workbench", "product": PRODUCT, "api_version": API_VERSION, "version": VER.VERSION,
            "build": VER.build_info(), "instance": INSTANCE, "pid": os.getpid(),
            "workspace": "separate" if D.WS.separate() else "repository", "packaged": D.WS.packaged(),
            "started_utc": STARTED_UTC, "server_file_sha256": D.sha256_file(Path(__file__)), "python": sys.version.split()[0]}


def page_bytes(settings: ST.SettingsStore | None, window: str = "") -> bytes:
    """index.html with the product version and, in the desktop window, the saved display settings as inert JSON."""
    boot = {"product": PRODUCT, "version": VER.VERSION, "api_version": API_VERSION, "window": window,
            "settings": settings.page() if settings else {"enabled": False}}
    js = json.dumps(boot).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")       # never ends the element
    return (WEB / "index.html").read_bytes().replace(BOOT, BOOT.replace(b"{}", js.encode("ascii")), 1)


class ExclusiveServer(ThreadingHTTPServer):
    """No address reuse: on Windows SO_REUSEADDR lets a SECOND server bind a port that is already listening, and the two
    processes then share the requests (reproduced in M10.2: a stale M10 server answered /api/fem/* with NOT_FOUND).
    SO_EXCLUSIVEADDRUSE (Windows) makes the second bind fail instead."""
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address):
        """A client that drops its connection mid-answer (window closed or page reloaded while a request was being
        served) is normal, not a server error: no traceback. Every other exception is reported as before."""
        if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def make_handler(jobs: JobManager, port: int, settings: ST.SettingsStore | None = None, window: str = ""):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://{h}" for h in allowed_hosts}

    class Handler(BaseHTTPRequestHandler):
        server_version = "AGARD-GUI/1"

        def log_message(self, fmt, *args):            # quiet console: only errors are printed
            pass

        def _send(self, status: int, payload: bytes, ctype: str):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, status: int, obj):
            try:
                payload = json.dumps(obj, allow_nan=False, default=str)
            except ValueError as e:                    # a non-finite number in the payload: report it, never coerce it
                status, payload = 500, json.dumps({"error": "NON_FINITE_PAYLOAD", "message": str(e)})
            self._send(status, payload.encode("utf-8"), "application/json")

        def _host_ok(self) -> bool:
            if self.headers.get("Host") not in allowed_hosts:
                self._json(403, {"error": "FORBIDDEN_HOST", "message": "the GUI answers only on 127.0.0.1 / localhost"})
                return False
            return True

        def _site_ok(self) -> bool:
            """Browsers state who sends a request: another local port is 'same-site', any other page 'cross-site'."""
            if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
                self._json(403, {"error": "FORBIDDEN_SITE", "message": "the API answers only to the page of this server"})
                return False
            return True

        def do_GET(self):
            if not self._host_ok():
                return
            path = urlparse(self.path).path
            if path.startswith("/api/"):
                if not self._site_ok():
                    return
                return self._api("GET", path, None)
            name = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
            f = (WEB / name).resolve()
            if WEB.resolve() not in f.parents or not f.is_file() or f.suffix not in STATIC_TYPES:
                return self._json(404, {"error": "NOT_FOUND", "message": path})
            if name == "index.html":
                return self._send(200, page_bytes(settings, window), STATIC_TYPES[".html"])
            self._send(200, f.read_bytes(), STATIC_TYPES.get(f.suffix) or mimetypes.guess_type(f.name)[0])

        def do_POST(self):
            if not self._host_ok():
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 <= n <= MAX_BODY:
                    raise ValueError(n)
            except ValueError:
                return self._json(400, {"error": "BAD_LENGTH", "message": f"Content-Length must be 0-{MAX_BODY}"})
            raw = self.rfile.read(n) if n else b""            # read first: a refusal then reaches the client cleanly
            if self.headers.get("X-AGARD-GUI") != "1":
                return self._json(403, {"error": "FORBIDDEN", "message": "missing X-AGARD-GUI header"})
            if not self._site_ok():
                return
            origin = self.headers.get("Origin")
            if origin is not None and origin not in allowed_origins:
                return self._json(403, {"error": "FORBIDDEN_ORIGIN", "message": f"POST from origin {origin!r} refused"})
            try:
                body = json.loads(raw.decode("utf-8")) if n else None
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": "BAD_JSON", "message": "request body is not JSON"})
            if body is not None and not isinstance(body, dict):
                return self._json(400, {"error": "BAD_JSON", "message": "request body must be a JSON object"})
            self._api("POST", urlparse(self.path).path, body)

        def _api(self, method, path, body):
            try:
                if settings is not None and (method, path) == ("POST", "/api/settings"):
                    st, obj = 200, settings.update(body or {})
                else:
                    st, obj = route(method, path, body, jobs)
            except ST.SettingsNotSaved as e:
                st, obj = 500, {"error": e.code, "message": str(e)}
            except (D.GuiDataError, JobError, prep_api.ApiError, XL.ExampleError, ST.SettingsError) as e:
                st, obj = 400, {"error": e.code, "message": str(e)}
            except EX.ExecError as e:
                st, obj = 400, {"error": e.code, "message": str(e), "problems": e.problems}
            except Exception as e:                     # noqa: BLE001 - reported to the user, never silently ignored
                traceback.print_exc()
                st, obj = 500, {"error": "INTERNAL", "message": f"{type(e).__name__}: {e}"}
            self._json(st, obj)

    return Handler


def open_server(port: int, jobs: JobManager | None = None,
                settings: ST.SettingsStore | None = None, window: str = "") -> tuple[ExclusiveServer, JobManager]:
    """Bind 127.0.0.1:port exclusively (OSError if taken; port 0 = a free port) and recover the jobs of dead servers.
    Shared by the browser launch (serve) and the desktop shell (tools/gui/desktop.py); window: "webview" for the embedded
    window, whose page then offers File > Exit (M14.2)."""
    D.WS.ensure()                                      # M10.4: separate workspace (packaged build); idempotent; no-op in the repository
    jobs = jobs or JobManager()                        # no job side effect before the port is ours
    httpd = ExclusiveServer((HOST, port), make_handler(jobs, port, settings, window))
    if port == 0:                                      # the Host / Origin checks need the real port
        real = httpd.server_address[1]
        httpd.RequestHandlerClass = make_handler(jobs, real, settings, window)
    for pid in prep_api.PREP.recover_saves():          # M14.2: a save was interrupted when the program was ended by force
        print(f"project {pid}: an interrupted save was found; the last complete version is in place")
    jobs.recover()                                     # jobs of a server process that no longer exists (requests wait in
    return httpd, jobs                                 # the listen backlog until serve_forever)


def close_server(httpd: ExclusiveServer, jobs: JobManager, wait_s: float = 20) -> list[str]:
    """Cancel running jobs (process-tree termination), wait for them, close the socket. Returns the cancelled job ids.
    Job records and logs stay in work/ (nothing is deleted). M14.2: a running project save finishes first."""
    if not prep_api.PREP.wait_for_saves():
        print("a project save did not finish before the program ended; it is settled at the next start")
    cancelled = []
    for j in jobs.list():
        if j["state"] == "running":
            jobs.cancel(j["id"])
            jobs.wait(j["id"], wait_s)
            cancelled.append(j["id"])
    httpd.server_close()
    return cancelled


def serve(port: int = 8765, open_browser: bool = True) -> int:
    try:
        httpd, jobs = open_server(port)
    except OSError as e:
        print(f"ERROR: port {port} on {HOST} is already in use ({e}).\n"
              f"Another GUI server (possibly an older version) may still be running: open http://127.0.0.1:{port}/api/version "
              f"to identify it, stop it (close its window / Ctrl+C), or start this one with --port N.", file=sys.stderr)
        return 3
    url = f"http://127.0.0.1:{port}/"
    print(f"{PRODUCT} {VER.VERSION} - Computational aeroelasticity, by BlueLeaf Dynamics (API {API_VERSION}, pid {os.getpid()}) on {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        close_server(httpd, jobs)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    return serve(a.port, not a.no_browser)


if __name__ == "__main__":
    raise SystemExit(main())
