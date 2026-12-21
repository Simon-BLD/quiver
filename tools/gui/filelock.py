"""One-byte OS file lock between processes (Windows: msvcrt, else fcntl). The OS releases it when the process ends, also
after a crash, so a stale lock file never blocks anything. Used for: one desktop window per workspace (desktop.py), one
project save at a time per workspace (prep.py)."""
from __future__ import annotations

import os
import sys
from pathlib import Path


class FileLock:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.f = None

    def acquire(self) -> bool:
        """True when this object now holds the lock; never waits."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+b")                                     # noqa: SIM115 - held until release()
        try:
            f.seek(0)
            if sys.platform.startswith("win"):
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        f.seek(0)
        f.truncate()
        f.write(f"{os.getpid()}\n".encode())
        f.flush()
        self.f = f
        return True

    def release(self) -> None:
        if self.f is not None:
            try:
                self.f.seek(0)
                if sys.platform.startswith("win"):
                    import msvcrt
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            self.f.close()
            self.f = None
