"""Single-instance guard (named mutex) and "already running" signalling for the voice/tray app.

The mutex is per Windows user *and* per data directory, so test runs with a temporary ``--data-dir`` never collide
with the user's running Jarvice, while two normal starts (same data dir) always do.
"""

from __future__ import annotations

import ctypes
import getpass
import hashlib
import os
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any, Protocol

ERROR_ALREADY_EXISTS = 183
TRAY_WINDOW_CLASS = "JarviceTray"
# Posted to the running instance's tray window; it answers with the "already running" balloon.
WM_APP_ALREADY_RUNNING = 0x8000 + 0x21


def instance_key(data_dir: Path | str) -> str:
    """Stable short hash of (Windows user, resolved data dir), safe for kernel object names."""
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USERNAME", "user")
    try:
        resolved = str(Path(data_dir).resolve()).lower()
    except Exception:
        resolved = str(data_dir).lower()
    return hashlib.sha1(f"{user.lower()}|{resolved}".encode("utf-8", "replace")).hexdigest()[:16]


def mutex_name(key: str) -> str:
    return f"Local\\JarviceSingleInstance_{key}"


def tray_window_title(key: str) -> str:
    return f"JarviceTray_{key}"


class MutexBackend(Protocol):
    def create(self, name: str) -> tuple[int, bool]:
        """Create/open the named mutex; return (handle, already_existed)."""

    def close(self, handle: int) -> None: ...


class Win32MutexBackend:
    """Real CreateMutexW/CloseHandle backend."""

    def __init__(self) -> None:
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self._k32.CreateMutexW.restype = wintypes.HANDLE
        self._k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._k32.CloseHandle.restype = wintypes.BOOL

    def create(self, name: str) -> tuple[int, bool]:
        ctypes.set_last_error(0)
        handle = self._k32.CreateMutexW(None, False, name)
        err = ctypes.get_last_error()
        if not handle:
            raise ctypes.WinError(err)
        return int(handle), err == ERROR_ALREADY_EXISTS

    def close(self, handle: int) -> None:
        if handle:
            self._k32.CloseHandle(handle)


def _default_backend() -> MutexBackend | None:
    if sys.platform != "win32":
        return None
    try:
        return Win32MutexBackend()
    except Exception:
        return None


class SingleInstance:
    """Holds the named mutex for the lifetime of the voice/tray app."""

    def __init__(self, key: str, backend: MutexBackend | None = None) -> None:
        self.key = key
        self.name = mutex_name(key)
        self._backend = backend if backend is not None else _default_backend()
        self._handle = 0
        self.acquired = False

    def acquire(self) -> bool:
        """Return True when this process is the first instance (mutex owned until release())."""
        if self._backend is None:
            self.acquired = True
            return True
        handle, existed = self._backend.create(self.name)
        if existed:
            self._backend.close(handle)
            self.acquired = False
            return False
        self._handle = handle
        self.acquired = True
        return True

    def release(self) -> None:
        if self._backend is not None and self._handle:
            self._backend.close(self._handle)
        self._handle = 0
        self.acquired = False

    def __enter__(self) -> "SingleInstance":
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


def is_instance_running(key: str, backend: MutexBackend | None = None) -> bool:
    """Probe without keeping the mutex (used by --reset-user-data)."""
    be = backend if backend is not None else _default_backend()
    if be is None:
        return False
    handle, existed = be.create(mutex_name(key))
    be.close(handle)
    return existed


def signal_running_instance(key: str) -> bool:
    """Ask the running instance's tray window to show "Jarvice is already running". Returns True if posted."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user32.FindWindowW.restype = wintypes.HWND
        user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostMessageW.restype = wintypes.BOOL
        hwnd = user32.FindWindowW(TRAY_WINDOW_CLASS, tray_window_title(key))
        if not hwnd:
            return False
        return bool(user32.PostMessageW(hwnd, WM_APP_ALREADY_RUNNING, 0, 0))
    except Exception:
        return False
