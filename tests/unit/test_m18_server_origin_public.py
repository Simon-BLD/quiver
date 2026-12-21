"""Local GUI server protections that every tree can check (M18.0, Codex review C F2).

The full live-server test (`test_gui_m10_3.py::test_open_server_on_a_free_port_answers_and_checks_host_and_origin`)
uses the AGARD 445.6 runs and is skipped where those data are absent. The protections themselves do not depend on any
data; this test checks them with the synthetic plate run that every tree contains:
* the server answers on a free loopback port (version endpoint);
* a POST from a foreign origin, and from another local port, is refused (FORBIDDEN_ORIGIN, 403);
* a POST without the GUI request header is refused;
* a same-origin POST is accepted;
* a request with a foreign Host header is refused (DNS-rebinding guard, 403);
* a path outside the web root is not served.
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from gui import server as srv  # noqa: E402

RUN = "synthetic_plate"


@pytest.fixture
def port():
    httpd, jobs = srv.open_server(0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield httpd.server_address[0], httpd.server_address[1]
    finally:
        httpd.shutdown()
        srv.close_server(httpd, jobs)


def _post(port, path, origin, header=True, body=b"{}"):
    h = {"Origin": origin, "Content-Type": "application/json"}
    if header:
        h["X-AGARD-GUI"] = "1"
    return urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method="POST", headers=h)


def test_loopback_only_and_origin_host_checks(port):
    host, p = port
    assert host == "127.0.0.1"
    v = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{p}/api/version", timeout=10).read())
    assert v["api_version"] == srv.API_VERSION
    for origin in ("http://evil.example", "http://127.0.0.1:1"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(_post(p, f"/api/validate/{RUN}", origin), timeout=10)
        assert e.value.code == 403 and json.loads(e.value.read())["error"] == "FORBIDDEN_ORIGIN"
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(_post(p, f"/api/validate/{RUN}", f"http://127.0.0.1:{p}", header=False), timeout=10)
    assert e.value.code in (400, 403)
    assert urllib.request.urlopen(_post(p, f"/api/validate/{RUN}", f"http://127.0.0.1:{p}"), timeout=120).status == 200
    req = urllib.request.Request(f"http://127.0.0.1:{p}/api/version", headers={"Host": f"example.com:{p}"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    assert e.value.code == 403


def test_static_files_stay_inside_the_web_root(port):
    _, p = port
    for path in ("/../README.md", "/%2e%2e/README.md", "/..%2fREADME.md", "/js/../../README.md"):
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{p}{path}", timeout=10)
            body = r.read().decode("utf-8", "replace")
            assert "Quiver: an open-source" not in body and "Apache" not in body[:2000], path
        except urllib.error.HTTPError as e:
            assert e.code in (400, 403, 404), (path, e.code)
