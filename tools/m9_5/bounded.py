"""M9.5 DEV-5: run a command with a hard wall-clock limit that terminates the WHOLE process tree (Windows; stdlib only).

Why a tree: a ``.venv\\Scripts\\python.exe`` is a launcher that starts the base interpreter as a CHILD process. Killing
only the direct child (``Popen.kill``) can leave the interpreter running and consuming CPU. On timeout every descendant
(found with a Toolhelp32 process snapshot, parent links) is terminated deepest-first with ``TerminateProcess``, and each
PID is then verified to have exited (``GetExitCodeProcess`` != STILL_ACTIVE, or the process no longer opens).
The verification result is returned and must be recorded by the caller; a survivor is an error, never ignored.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from ctypes import wintypes

_k32 = ctypes.WinDLL("kernel32", use_last_error=True) if sys.platform == "win32" else None
TH32CS_SNAPPROCESS = 0x2
PROCESS_TERMINATE, PROCESS_QUERY_LIMITED_INFORMATION, SYNCHRONIZE = 0x1, 0x1000, 0x100000
STILL_ACTIVE = 259


class _PE32(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                ("szExeFile", ctypes.c_wchar * 260)]


def _snapshot() -> dict[int, int]:
    """{pid: parent pid} of all processes."""
    if _k32 is None:
        raise OSError("bounded.py: the process-tree kill is implemented for Windows only")
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    h = _k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if h in (None, wintypes.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    out, e = {}, _PE32()
    e.dwSize = ctypes.sizeof(_PE32)
    try:
        ok = _k32.Process32FirstW(h, ctypes.byref(e))
        while ok:
            out[int(e.th32ProcessID)] = int(e.th32ParentProcessID)
            ok = _k32.Process32NextW(h, ctypes.byref(e))
    finally:
        _k32.CloseHandle(h)
    return out


def _ftime(ft) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def now_filetime() -> int:
    """Current system time as a FILETIME integer (100 ns units, UTC), the scale of process creation times."""
    ft = wintypes.FILETIME()
    _k32.GetSystemTimeAsFileTime(ctypes.byref(ft))
    return _ftime(ft)


def _creation(h) -> int | None:
    c, e, k, u = (wintypes.FILETIME() for _ in range(4))
    if not _k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
        return None
    return _ftime(c)


def creation_time(pid: int) -> int | None:
    _k32.OpenProcess.restype = wintypes.HANDLE
    h = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None
    try:
        return _creation(h)
    finally:
        _k32.CloseHandle(h)


def descendants(pid: int, not_before: int) -> list[int]:
    """Descendant PIDs of ``pid``, deepest first. Windows keeps a process's ORIGINAL parent PID and reuses PIDs, so a
    process is accepted as a descendant only if it was created at or after ``not_before`` (FILETIME taken before the
    worker was launched): an older, unrelated process whose dead parent once had the same PID is never selected."""
    tree, out, frontier = _snapshot(), [], [pid]
    while frontier:
        nxt = []
        for c, p in tree.items():
            if p in frontier and c not in out and c != pid:
                ct = creation_time(c)
                if ct is not None and ct >= not_before:
                    nxt.append(c)
        out.extend(nxt)
        frontier = nxt
    return out[::-1]


def alive(pid: int, created: int | None = None) -> bool:
    """True if ``pid`` is running (and, if ``created`` is given, is the same process: same creation time)."""
    _k32.OpenProcess.restype = wintypes.HANDLE
    h = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    try:
        code = wintypes.DWORD()
        _k32.GetExitCodeProcess(h, ctypes.byref(code))
        return code.value == STILL_ACTIVE and (created is None or _creation(h) == created)
    finally:
        _k32.CloseHandle(h)


def _terminate(pid: int, created: int | None) -> None:
    """Terminate ``pid`` only if it is still the process created at ``created`` (the open handle pins it)."""
    _k32.OpenProcess.restype = wintypes.HANDLE
    h = _k32.OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if h:
        try:
            if created is None or _creation(h) == created:
                _k32.TerminateProcess(h, 1)
                _k32.WaitForSingleObject(h, 5000)
        finally:
            _k32.CloseHandle(h)


def kill_tree(proc: subprocess.Popen, not_before: int) -> dict:
    """Terminate ``proc`` and all its descendants created at or after ``not_before``; verify.
    Returns {"killed": [...], "survivors": [...]} (survivors: same PID AND same creation time still running)."""
    pids = descendants(proc.pid, not_before) + [proc.pid]
    ct = {p: creation_time(p) for p in pids}
    for p in pids:
        _terminate(p, ct[p])
    # review r5 F3: a child spawned between the snapshot and its parent's termination keeps the dead parent's PID as
    # its parent PID; repeat the (creation-time filtered) descendant search from every terminated PID
    for _ in range(5):
        late = [c for p in list(pids) for c in descendants(p, not_before) if c not in pids]
        if not late:
            break
        ct.update({c: creation_time(c) for c in late})
        for c in late:
            _terminate(c, ct[c])
        pids = late + pids
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        pass
    t0 = time.monotonic()
    while any(alive(p, ct[p]) for p in pids) and time.monotonic() - t0 < 10:
        time.sleep(0.2)
    return {"killed": pids, "survivors": [p for p in pids if alive(p, ct[p])]}


def cpu_load_percent(interval_s: float = 1.0) -> float | None:
    """Whole-machine CPU load [%] over ``interval_s`` (GetSystemTimes). Diagnostic context for wall-clock limits."""
    if _k32 is None:
        return None

    def times():
        i, k, u = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        _k32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
        return [(t.dwHighDateTime << 32) | t.dwLowDateTime for t in (i, k, u)]
    a = times()
    time.sleep(interval_s)
    b = times()
    idle, kern, user = (y - x for x, y in zip(a, b))
    tot = kern + user                                   # kernel time includes idle time
    return round(100.0 * (tot - idle) / tot, 1) if tot else None


def run_bounded(argv: list[str], timeout_s: float, cwd=None) -> dict:
    """Run argv with a hard wall-clock limit [s]. Returns {"timed_out", "returncode", "stdout", "stderr", "elapsed_s",
    "tree"} where ``tree`` (timeouts only) is the kill_tree verification. stdout/stderr are text (UTF-8)."""
    t0, not_before = time.monotonic(), now_filetime()
    proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return {"timed_out": False, "returncode": proc.returncode, "stdout": out, "stderr": err,
                "elapsed_s": time.monotonic() - t0, "tree": None}
    except subprocess.TimeoutExpired:
        tree = kill_tree(proc, not_before)
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        return {"timed_out": True, "returncode": proc.returncode, "stdout": out, "stderr": err,
                "elapsed_s": time.monotonic() - t0, "tree": tree}
