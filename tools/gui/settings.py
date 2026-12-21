"""M13.2 (OI-71): display settings of the desktop window in a file of the workspace, independent of the server port.

Web storage belongs to a page origin (scheme, host, PORT). The desktop window gets another port when its usual one is
taken, hence another, empty storage. The settings are therefore kept in  <workspace>/work/gui/settings.json :

    {"schema": "quiver-gui-settings/1", "revision": n, "updated_utc": ..., "values": {key: string},
     "taken_over": {"origin", "utc", "keys": [...]}, "legacy_conflicts": {key: old value}}

Display settings only (theme, layers, panel sizes, colour maps and presets); no numerical input reads them.
Rules:
  * values are opaque strings under the keys the page already used (KEY); sizes are limited;
  * writing is atomic (temporary file, flush, os.replace); the previous good file is kept as settings.json.bak;
  * an unreadable file is renamed to settings.corrupt-<time>.json (kept) and the .bak is used, else defaults; the page
    reports it. A file of a NEWER schema is neither read nor written: the session then keeps its changes in memory only;
  * take-over of the old web storage (pages of earlier builds, origin http://127.0.0.1:8766 only, the one origin that is
    certainly Quiver's window): fills missing keys; a key with a different value in the file KEEPS the file value and the
    old value is recorded under legacy_conflicts. The old storage is not deleted.
One window per workspace (desktop.InstanceLock), so one writer; a lock serialises the server threads.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

SCHEMA = "quiver-gui-settings/1"
KEY = re.compile(r"(aw\.|agard-gui-)[A-Za-z0-9._:\-]{1,120}")
MAX_VALUE, MAX_KEYS, MAX_TOTAL = 65536, 1000, 1024 * 1024
LEGACY_ORIGIN = "http://127.0.0.1:8766"


class SettingsError(ValueError):
    code = "BAD_SETTINGS"


class SettingsNotSaved(OSError):
    code = "SETTINGS_NOT_SAVED"                          # the page keeps the change and sends it again later


def _check(values) -> dict:
    if not isinstance(values, dict):
        raise SettingsError("settings must be an object of strings")
    for k, v in values.items():
        if not isinstance(k, str) or not KEY.fullmatch(k):
            raise SettingsError(f"setting key {str(k)[:60]!r} is not allowed")
        if not isinstance(v, str) or len(v) > MAX_VALUE:
            raise SettingsError(f"setting {k!r} must be a string of at most {MAX_VALUE} characters")
    if len(values) > MAX_KEYS or sum(len(k) + len(v) for k, v in values.items()) > MAX_TOTAL:
        raise SettingsError("too many settings")
    return dict(values)


def _replace(src: Path, dst: Path) -> None:
    for i in range(10):                                  # a virus scanner or backup may hold the target for a moment
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(0.05)


class SettingsStore:
    def __init__(self, path: Path):
        self.path, self.bak = Path(path), Path(str(path) + ".bak")
        self.lock = threading.Lock()
        self.status, self.message, self.writable = "ok", "", True
        self.doc = self._empty()
        self._load()

    @staticmethod
    def _empty() -> dict:
        return {"schema": SCHEMA, "revision": 0, "updated_utc": None, "values": {}}

    @staticmethod
    def _read(p: Path) -> dict:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or not isinstance(d.get("schema"), str):
            raise SettingsError("not a settings file")
        if d["schema"] == SCHEMA:
            _check(d.get("values"))
            if not isinstance(d.get("revision"), int):
                raise SettingsError("no revision")
            for k in ("legacy_conflicts", "taken_over"):
                if not isinstance(d.get(k, {}), dict):
                    raise SettingsError(f"{k} is not an object")
        return d

    def _load(self) -> None:
        if not self.path.is_file() and not self.bak.is_file():
            self.status = "new"
            return
        try:
            d = self._read(self.path)
        except OSError as e:                             # missing (only .bak left) or temporarily unreadable
            if self.path.is_file():                      # present but not readable: never replace what could not be read
                self.status, self.writable = "unreadable", False
                self.message = f"settings file not readable ({type(e).__name__}): defaults are used and changes are not saved in this session"
                return
            d = None
        except (ValueError, RecursionError):             # not JSON, not UTF-8, or not a valid settings document
            d = None
        if d is None:
            kept = ""
            if self.path.is_file():
                q = self.path.with_name(f"settings.corrupt-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{os.getpid()}.json")
                try:
                    _replace(self.path, q)
                    kept = f"; the damaged file is kept as {q.name}"
                except OSError:
                    self.writable = False
                    kept = "; it could not be moved, changes are not saved in this session"
            try:
                d = self._read(self.bak)
                self.status, self.message = "recovered", "settings file damaged: the previous saved state is used" + kept
            except (OSError, ValueError, RecursionError):
                self.status, self.message = "reset", "settings file damaged and no usable previous state: defaults are used" + kept
                return
        if d["schema"] != SCHEMA:
            self.status, self.writable = "other_schema", False
            self.message = (f"settings file has the format {d['schema']!r}, written by another Quiver version: it is left "
                            "unchanged, defaults are used and changes are not saved in this session")
            return
        self.doc = d

    def _write(self, doc: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        data = json.dumps(doc, indent=1, ensure_ascii=False).encode("utf-8")
        try:
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            if self.path.is_file():
                shutil.copyfile(self.path, self.bak)     # the last good state; settings.json itself exists at every moment
            _replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)

    def page(self) -> dict:
        """What the page gets with index.html (synchronously: the theme is applied before the first paint)."""
        with self.lock:
            return {"enabled": True, "values": dict(self.doc["values"]), "legacy_origin": LEGACY_ORIGIN,
                    "status": self.status, "message": self.message, "saved": self.writable}

    def update(self, body: dict) -> dict:
        """{"set": {key: value}, "remove": [key], "legacy": {key: old value}}; all or nothing."""
        new, gone, old = _check(body.get("set") or {}), body.get("remove") or [], _check(body.get("legacy") or {})
        if not isinstance(gone, list) or not all(isinstance(k, str) and KEY.fullmatch(k) for k in gone):
            raise SettingsError("remove must be a list of setting keys")
        with self.lock:
            v = dict(self.doc["values"])
            adopted = [k for k in old if k not in v]
            conflicts = {k: x for k, x in old.items() if k in v and v[k] != x}
            v.update({k: old[k] for k in adopted})
            v.update(new)
            for k in gone:
                v.pop(k, None)
            _check(v)
            doc = {**self.doc, "values": v}
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if "legacy" in body:
                doc["taken_over"] = {"origin": LEGACY_ORIGIN, "utc": now, "keys": sorted(adopted)}
                if conflicts:
                    doc["legacy_conflicts"] = {**doc.get("legacy_conflicts", {}), **conflicts}
            if doc != self.doc:
                doc["revision"], doc["updated_utc"] = self.doc["revision"] + 1, now
                if self.writable:
                    try:
                        self._write(doc)
                    except OSError as e:
                        raise SettingsNotSaved(f"settings file not written ({type(e).__name__}: {e.strerror})") from None
                self.doc = doc
            return {"saved": self.writable, "revision": self.doc["revision"], "adopted": adopted, "conflicts": sorted(conflicts)}
