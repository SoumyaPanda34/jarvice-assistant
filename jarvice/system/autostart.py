"""Start with Windows: per-user HKCU Run value (no admin). The registry is the source of truth (not YAML).

Only explicit user actions call enable()/disable(): the tray toggle, ``--autostart on|off``, the wizard answer.
Tests inject a fake backend; nothing here writes the registry at import time.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE_NAME = "Jarvice"
TRAY_EXE_NAME = "JarviceTray.exe"
SOURCE_LAUNCHER = "JarviceTray.pyw"


class RegistryBackend(Protocol):
    def get(self, name: str) -> str | None: ...

    def set(self, name: str, value: str) -> None: ...

    def delete(self, name: str) -> None: ...


class WinRegRunBackend:
    """Real HKCU\\...\\Run access via the stdlib winreg module."""

    def __init__(self, key_path: str = RUN_KEY) -> None:
        import winreg  # noqa: PLC0415 - Windows only

        self._winreg = winreg
        self._key_path = key_path

    def get(self, name: str) -> str | None:
        wr = self._winreg
        try:
            with wr.OpenKey(wr.HKEY_CURRENT_USER, self._key_path, 0, wr.KEY_READ) as key:
                value, _kind = wr.QueryValueEx(key, name)
                return str(value)
        except FileNotFoundError:
            return None
        except OSError:
            return None

    def set(self, name: str, value: str) -> None:
        wr = self._winreg
        with wr.CreateKeyEx(wr.HKEY_CURRENT_USER, self._key_path, 0, wr.KEY_SET_VALUE) as key:
            wr.SetValueEx(key, name, 0, wr.REG_SZ, value)

    def delete(self, name: str) -> None:
        wr = self._winreg
        try:
            with wr.OpenKey(wr.HKEY_CURRENT_USER, self._key_path, 0, wr.KEY_SET_VALUE) as key:
                wr.DeleteValue(key, name)
        except FileNotFoundError:
            return


def quote_path(path: Path | str) -> str:
    return f'"{path}"'


def expected_command(
    *,
    frozen: bool | None = None,
    executable: Path | str | None = None,
    project_root: Path | str | None = None,
) -> str:
    """Command line the Run value should hold for *this* install.

    Frozen: ``"<app_dir>\\JarviceTray.exe" --background``.
    Source: ``"<venv>\\Scripts\\pythonw.exe" "<project>\\JarviceTray.pyw" --background``; the launcher sets the
    working directory and sys.path itself, so the Run key's default cwd (System32) does not matter.
    """
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    exe = Path(executable) if executable is not None else Path(sys.executable)
    if is_frozen:
        return f"{quote_path(exe.parent / TRAY_EXE_NAME)} --background"
    pythonw = exe.with_name("pythonw.exe")
    if project_root is None:
        from jarvice.config import PROJECT_ROOT  # noqa: PLC0415

        project_root = PROJECT_ROOT
    return f"{quote_path(pythonw)} {quote_path(Path(project_root) / SOURCE_LAUNCHER)} --background"


def command_target(command: str | None) -> str:
    """Executable/script path a Run command points at (first quoted or bare token; the launcher for pythonw)."""
    if not command:
        return ""
    text = command.strip()
    tokens: list[str] = []
    while text:
        if text.startswith('"'):
            end = text.find('"', 1)
            if end < 0:
                tokens.append(text[1:])
                break
            tokens.append(text[1:end])
            text = text[end + 1 :].strip()
        else:
            part, _, rest = text.partition(" ")
            tokens.append(part)
            text = rest.strip()
    if not tokens:
        return ""
    if tokens[0].lower().endswith(("pythonw.exe", "python.exe")) and len(tokens) > 1:
        return f"{tokens[0]}|{tokens[1]}"
    return tokens[0]


@dataclass(slots=True)
class AutostartStatus:
    enabled: bool
    command: str
    points_to_this_install: bool

    @property
    def stale(self) -> bool:
        """Enabled, but pointing at another (moved/old) install."""
        return self.enabled and not self.points_to_this_install

    def describe(self) -> str:
        if not self.enabled:
            return "Start with Windows: off"
        if self.points_to_this_install:
            return f"Start with Windows: on ({self.command})"
        return f"Start with Windows: on, but it points to another location: {self.command}"


class Autostart:
    def __init__(
        self,
        backend: RegistryBackend | None = None,
        expected_fn: Callable[[], str] = expected_command,
    ) -> None:
        self._backend = backend
        self._expected_fn = expected_fn

    @property
    def backend(self) -> RegistryBackend:
        if self._backend is None:
            self._backend = WinRegRunBackend()
        return self._backend

    def expected(self) -> str:
        return self._expected_fn()

    def is_enabled(self) -> bool:
        return bool(self.backend.get(VALUE_NAME))

    def enable(self) -> AutostartStatus:
        self.backend.set(VALUE_NAME, self.expected())
        return self.status()

    def disable(self) -> AutostartStatus:
        self.backend.delete(VALUE_NAME)
        return self.status()

    def status(self) -> AutostartStatus:
        current = self.backend.get(VALUE_NAME) or ""
        if not current:
            return AutostartStatus(False, "", False)
        same = command_target(current).lower() == command_target(self.expected()).lower()
        return AutostartStatus(True, current, same)


def run_autostart_cli(action: str, autostart: Autostart | None = None, print_fn: Callable[[str], None] = print) -> int:
    """``--autostart on|off|status`` one-shot handler. Only on/off write the registry (explicit user action)."""
    auto = autostart or Autostart()
    act = (action or "status").strip().lower()
    try:
        if act == "on":
            st = auto.enable()
        elif act == "off":
            st = auto.disable()
        elif act == "status":
            st = auto.status()
        else:
            print_fn(f"Unknown --autostart action '{action}'. Use on, off or status.")
            return 2
    except OSError as exc:
        print_fn(f"Start with Windows: could not access the registry ({type(exc).__name__}).")
        return 1
    print_fn(st.describe())
    if act == "status":
        print_fn(f"Expected command for this install: {auto.expected()}")
    return 0
