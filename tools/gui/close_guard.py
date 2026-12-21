"""M14.2 (OI-74): the desktop window asks the page before it closes. Design: docs/gui/M14_2_CLOSE_PROTECTION.md.

The window program asks and reads one word. The page can only request closing (quiver_exit, desktop.py); no server route exists.

    closing()   handler of the window's FormClosing (X, Alt+F4, system menu, File > Exit, win.destroy). It runs on the window
                thread and never waits: False = keep the window open. It starts at most one worker.
    worker      polls the page: 'wait' (the user is being asked or a save is running) | 'close' | 'stay' | 'none' (this page has no
                project editor). No answer within SILENT_S, or any other text: the native question, whose default is No.

Every error means "do not close"; after a permission closing() lets the window go at once.
"""
from __future__ import annotations

import queue
import threading
import time
import traceback

SILENT_S = 5.0
POLL_S = 0.1
ANSWERS = ("wait", "close", "stay", "none")
#: evaluated in the page; n numbers the close request, so repeated polls belong to one question. The time lets a page that did not
#: react for a while ignore a poll that the program has given up.
SCRIPT = "(function () { var g = window.GUI && window.GUI.closeGuard; return g ? g.poll(%d, %d) : 'none'; })()"
QUESTION = ("Quiver does not answer. Changes of the project that are not saved may be lost.\n\nClose Quiver anyway?")


class CloseGuard:
    """evaluate(script) -> result of the page (may block); destroy() closes the window; question(text) -> True = close anyway,
    None = there is nobody to ask (hidden test window): close. ready() -> False while no page was loaded (nothing to lose)."""

    def __init__(self, evaluate, destroy, question=None, ready=lambda: True, log=print, silent_s: float = SILENT_S):
        self._evaluate, self._destroy, self._question, self._ready = evaluate, destroy, question, ready
        self._log, self._silent_s = log, silent_s
        self._lock = threading.Lock()
        self._allowed = self._running = False
        self._n = 0

    def closing(self) -> bool:
        try:
            with self._lock:
                if self._allowed:
                    return True
                if not self._running:
                    self._running = True
                    self._n += 1
                    try:
                        threading.Thread(target=self._decide, args=(self._n,), name="close-guard", daemon=True).start()
                    except BaseException:
                        self._running = False                           # the next request tries again
                        raise
        except Exception:                                               # noqa: BLE001 - an error never closes the window
            self._log(traceback.format_exc())
        return False

    def _decide(self, n: int) -> None:
        close = False
        try:
            close = self._ask(n)
        except Exception:                                               # noqa: BLE001 - reported; the window stays open
            self._log(traceback.format_exc())
        with self._lock:
            self._allowed, self._running = close, False
        if close:
            try:
                self._destroy()
            except Exception:                                           # noqa: BLE001 - reported; the window is still open
                self._log(traceback.format_exc())
            with self._lock:                                            # one permission closes once: a window that is still there asks again
                self._allowed = False

    def _ask(self, n: int) -> bool:
        if not self._ready():
            return True
        while True:
            a = self._poll(n)
            if a in ("close", "none"):
                return True
            if a == "stay":
                return False
            if a is None:
                self._log("close: the page does not answer")
                return True if self._question is None else bool(self._question(QUESTION))
            time.sleep(POLL_S)

    def _poll(self, n: int) -> str | None:
        """One bounded question to the page; None = no valid answer. A hanging call stays behind in its daemon thread."""
        q: queue.Queue = queue.Queue()

        def call():
            try:
                q.put(self._evaluate(SCRIPT % (n, (time.time() + self._silent_s) * 1000)))
            except Exception as e:                                      # noqa: BLE001 - an answer that is not valid
                q.put(e)
        threading.Thread(target=call, name="close-guard-poll", daemon=True).start()
        try:
            a = q.get(timeout=self._silent_s)
        except queue.Empty:
            return None
        return a if isinstance(a, str) and a in ANSWERS else None


def ask_native(hwnd, title: str, text: str) -> bool:
    """Yes / No message box of Windows, default No."""
    import ctypes
    from ctypes import wintypes
    f = ctypes.windll.user32.MessageBoxW
    f.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
    return f(hwnd, text, title, 0x4 | 0x30 | 0x100) == 6                # MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2; IDYES
