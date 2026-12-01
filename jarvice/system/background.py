"""Background (no-console) mode: route print()/stderr into a rotating logs\\console.log; one fatal message box."""

from __future__ import annotations

import ctypes
import io
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

CONSOLE_LOG_NAME = "console.log"
_MB_OK_ICONERROR = 0x00000010 | 0x00010000  # MB_ICONERROR | MB_SETFOREGROUND


class RotatingConsoleWriter(io.TextIOBase):
    """Thread-safe text stream: appends to ``path``, rotating at ``max_bytes`` keeping ``backups`` old files."""

    def __init__(self, path: Path, max_bytes: int = 1_000_000, backups: int = 3) -> None:
        super().__init__()
        self.path = Path(path)
        self.max_bytes = max(1024, int(max_bytes))
        self.backups = max(1, int(backups))
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8", errors="replace")  # noqa: SIM115

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def write(self, s: str) -> int:
        if not s:
            return 0
        with self._lock:
            if self._fh.closed:
                return 0
            self._fh.write(s)
            self._fh.flush()
            try:
                if self._fh.tell() >= self.max_bytes:
                    self._rotate()
            except OSError:
                pass
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.flush()

    def _rotate(self) -> None:
        self._fh.close()
        for i in range(self.backups - 1, 0, -1):
            src = self.path.with_name(f"{self.path.name}.{i}")
            dst = self.path.with_name(f"{self.path.name}.{i + 1}")
            if src.exists():
                try:
                    src.replace(dst)
                except OSError:
                    pass
        try:
            self.path.replace(self.path.with_name(f"{self.path.name}.1"))
        except OSError:
            pass
        self._fh = open(self.path, "a", encoding="utf-8", errors="replace")  # noqa: SIM115

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()
        super().close()


def install_background_stdio(logs_dir: Path) -> RotatingConsoleWriter:
    """Replace sys.stdout/sys.stderr (which are None under a windowed PyInstaller exe) with the log writer."""
    writer = RotatingConsoleWriter(Path(logs_dir) / CONSOLE_LOG_NAME)
    sys.stdout = writer  # type: ignore[assignment]
    sys.stderr = writer  # type: ignore[assignment]
    return writer


def console_window_handle() -> int:
    """GetConsoleWindow(): 0 when the process has no console (what smoke test 9 checks)."""
    if sys.platform != "win32":
        return 0
    try:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetConsoleWindow.restype = ctypes.c_void_p
        return int(k32.GetConsoleWindow() or 0)
    except Exception:
        return 0


def _win32_message_box(text: str, title: str) -> None:
    try:
        u32 = ctypes.WinDLL("user32")
        u32.MessageBoxW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
        u32.MessageBoxW(None, text, title, _MB_OK_ICONERROR)
    except Exception:
        pass


class FatalNotifier:
    """Shows at most ONE message box per process (background mode has no console to read errors from)."""

    def __init__(self, box_fn: Callable[[str, str], None] | None = None) -> None:
        self._box_fn = box_fn or _win32_message_box
        self._shown = False
        self._lock = threading.Lock()
        self.messages: list[str] = []

    def __call__(self, text: str, title: str = "Jarvice") -> bool:
        with self._lock:
            self.messages.append(text)
            if self._shown:
                return False
            self._shown = True
        self._box_fn(text, title)
        return True


def setup_command(frozen: bool | None = None) -> list[str]:
    """Command that runs the setup wizard in a console (Jarvice.exe --setup, or python.exe -m jarvice --setup)."""
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    exe = Path(sys.executable)
    if is_frozen:
        return [str(exe.parent / "Jarvice.exe"), "--setup"]
    py = exe.with_name("python.exe") if exe.name.lower() == "pythonw.exe" else exe
    return [str(py), "-m", "jarvice", "--setup"]


def run_setup_in_new_console(
    extra_args: list[str] | None = None,
    wait: bool = True,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
) -> int | None:
    """Start the wizard in its own console window (never block invisibly). Returns the exit code when waiting."""
    from jarvice.config import PROJECT_ROOT  # noqa: PLC0415

    cmd = setup_command() + list(extra_args or [])
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x10)
    proc = popen(cmd, creationflags=flags, cwd=str(PROJECT_ROOT), shell=False)
    if not wait:
        return None
    return proc.wait()
