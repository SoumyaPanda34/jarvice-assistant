"""Frozen-aware app, resource, user-data, log and model directories (Phase 4.5 portable foundation).

Importing this module never creates directories, writes files, or starts processes. All filesystem
probing happens inside `resolve_paths()` / `ensure_runtime_dirs()`, which callers run at startup.

Layout:
- app_dir:      folder holding the EXE when frozen, else the project root (read-only is fine).
- resource_dir: bundled read-only files (`sys._MEIPASS` / `<app_dir>\\_internal` when frozen).
- data_dir:     writable personal state (tokens, databases, user_config.yaml, samples, logs).
    1. --data-dir flag
    2. running from source -> <project>\\data (logs stay in <project>\\logs, exactly as before)
    3. frozen -> <app_dir>\\user_data if a create+delete write test passes, else %LOCALAPPDATA%\\Jarvice
- models_dir:   bundled/downloaded models (default <app_dir>\\models).
"""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

SOURCE_ROOT = Path(__file__).resolve().parent.parent
APP_FOLDER_NAME = "Jarvice"
INSTALLED_MARKER = "jarvice_installed.marker"  # written by the per-user installer next to Jarvice.exe
DEFAULT_CONFIG_NAME = "config.yaml"
USER_CONFIG_NAME = "user_config.yaml"
_FOLDERID_LOCAL_APPDATA = "{F1B32785-6FBA-4FCF-9D55-7B8E7F157091}"


def is_frozen() -> bool:
    """Return True when running inside a frozen (PyInstaller) executable."""
    return bool(getattr(sys, "frozen", False))


def get_app_dir(
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
    source_root: Path | None = None,
) -> Path:
    """Folder of the EXE when frozen, otherwise the project root."""
    fz = is_frozen() if frozen is None else frozen
    if fz:
        return Path(executable or sys.executable).resolve().parent
    return Path(source_root or SOURCE_ROOT)


def get_resource_dir(
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
    meipass: str | Path | None = None,
    source_root: Path | None = None,
) -> Path:
    """Folder holding bundled read-only resources (sys._MEIPASS or <app_dir>\\_internal when frozen)."""
    fz = is_frozen() if frozen is None else frozen
    if not fz:
        return Path(source_root or SOURCE_ROOT)
    mp = meipass if meipass is not None else getattr(sys, "_MEIPASS", None)
    if mp:
        return Path(mp)
    app = get_app_dir(frozen=True, executable=executable)
    internal = app / "_internal"
    return internal if internal.is_dir() else app


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _known_folder_path(folder_id: str) -> Path | None:
    """Resolve a Windows Known Folder via SHGetKnownFolderPath (None when unavailable)."""
    if sys.platform != "win32":
        return None
    try:
        guid = _GUID()
        if ctypes.oledll.ole32.CLSIDFromString(ctypes.c_wchar_p(folder_id), ctypes.byref(guid)) != 0:
            return None
        out = ctypes.c_wchar_p()
        hr = ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(out))
        if hr != 0 or not out.value:
            return None
        value = out.value
        ctypes.windll.ole32.CoTaskMemFree(out)
        return Path(value)
    except Exception:
        return None


def get_local_appdata_dir() -> Path:
    """%LOCALAPPDATA% via the Known-Folder API, falling back to the env var and the home folder."""
    known = _known_folder_path(_FOLDERID_LOCAL_APPDATA)
    if known is not None:
        return known
    env = os.environ.get("LOCALAPPDATA", "").strip()
    if env:
        return Path(env)
    return Path.home() / "AppData" / "Local"


def is_dir_writable(path: Path) -> bool:
    """Create `path` if needed, then create and delete a temp file in it. Never raises."""
    try:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".jarvice_write_test_{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp"
        with open(probe, "wb") as handle:
            handle.write(b"ok")
        probe.unlink()
        return True
    except OSError:
        return False


@dataclass(frozen=True, slots=True)
class AppPaths:
    """Resolved directory layout for one Jarvice run."""

    app_dir: Path
    resource_dir: Path
    data_dir: Path
    logs_dir: Path
    models_dir: Path
    default_config_path: Path
    frozen: bool = False
    data_dir_source: str = "source"

    @property
    def user_config_path(self) -> Path:
        return self.data_dir / USER_CONFIG_NAME

    def model_search_dirs(self) -> list[Path]:
        """Folders searched (in order) for models: <app>\\models, <resources>\\models, <data>\\models.

        <data_dir>\\models is where runtime downloads land when <app_dir> is read-only, so it must be
        searched too (otherwise a downloaded model is never found again). Package folders come last.
        """
        out: list[Path] = []
        for cand in (self.models_dir, self.resource_dir / "models", self.data_dir / "models"):
            if cand not in out:
                out.append(cand)
        return out

    def describe(self) -> str:
        lines = [
            f"mode:        {'frozen' if self.frozen else 'source'}",
            f"app_dir:     {self.app_dir}",
            f"resources:   {self.resource_dir}",
            f"data_dir:    {self.data_dir}  ({self.data_dir_source})",
            f"logs_dir:    {self.logs_dir}",
            f"models_dir:  {self.models_dir}",
            f"config:      {self.default_config_path}",
            f"user_config: {self.user_config_path}",
        ]
        return "\n".join(lines)


def resolve_paths(
    data_dir_override: str | Path | None = None,
    models_dir_override: str | Path | None = None,
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
    meipass: str | Path | None = None,
    source_root: Path | None = None,
    local_appdata_fn: Callable[[], Path] | None = None,
    writable_fn: Callable[[Path], bool] = is_dir_writable,
) -> AppPaths:
    """Resolve app/resource/data/logs/models directories following the documented order."""
    fz = is_frozen() if frozen is None else frozen
    root = Path(source_root or SOURCE_ROOT)
    app = get_app_dir(frozen=fz, executable=executable, source_root=root)
    res = get_resource_dir(frozen=fz, executable=executable, meipass=meipass, source_root=root)

    if data_dir_override:
        data = Path(data_dir_override).expanduser().resolve()
        logs = data / "logs"
        source = "--data-dir flag"
    elif not fz:
        data = root / "data"
        logs = root / "logs"
        source = "running from source"
    elif (app / INSTALLED_MARKER).is_file():
        # Installed by the per-user setup (Inno): keep data out of the program folder even though it is writable.
        data = (local_appdata_fn or get_local_appdata_dir)() / APP_FOLDER_NAME
        source = "installed copy -> %LOCALAPPDATA%"
        logs = data / "logs"
    else:
        portable = app / "user_data"
        if writable_fn(portable):
            data = portable
            source = "portable: app folder is writable"
        else:
            data = (local_appdata_fn or get_local_appdata_dir)() / APP_FOLDER_NAME
            source = "app folder is read-only -> %LOCALAPPDATA%"
        logs = data / "logs"

    models = Path(models_dir_override).expanduser().resolve() if models_dir_override else app / "models"

    if not fz:
        default_cfg = root / DEFAULT_CONFIG_NAME
    else:
        bundled_cfg = res / DEFAULT_CONFIG_NAME
        default_cfg = bundled_cfg if bundled_cfg.exists() else app / DEFAULT_CONFIG_NAME

    return AppPaths(
        app_dir=app,
        resource_dir=res,
        data_dir=data,
        logs_dir=logs,
        models_dir=models,
        default_config_path=default_cfg,
        frozen=fz,
        data_dir_source=source,
    )


def ensure_runtime_dirs(paths: AppPaths) -> tuple[AppPaths, bool, str]:
    """Create data_dir and logs_dir.

    Returns (paths, file_logging_ok, message). If data_dir cannot be created, falls back to a
    per-user temp folder for this session (so stores never crash) and reports console-only logging.
    """
    try:
        paths.data_dir.mkdir(parents=True, exist_ok=True)
        paths.logs_dir.mkdir(parents=True, exist_ok=True)
        return paths, True, ""
    except OSError as exc:
        reason = f"{type(exc).__name__}: {exc}"

    temp_data = Path(tempfile.gettempdir()) / f"{APP_FOLDER_NAME}-session"
    try:
        temp_data.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    fallback = AppPaths(
        app_dir=paths.app_dir,
        resource_dir=paths.resource_dir,
        data_dir=temp_data,
        logs_dir=temp_data / "logs",
        models_dir=paths.models_dir,
        default_config_path=paths.default_config_path,
        frozen=paths.frozen,
        data_dir_source=f"temporary session folder (could not create {paths.data_dir})",
    )
    msg = (
        f"[data] Cannot create the data folder {paths.data_dir} ({reason}). "
        f"Using a temporary session folder {temp_data}; settings will not persist and logging is console-only."
    )
    return fallback, False, msg


def writable_models_dir(paths: AppPaths) -> Path:
    """models_dir when writable, otherwise <data_dir>\\models (never site-packages)."""
    if is_dir_writable(paths.models_dir):
        return paths.models_dir
    return paths.data_dir / "models"


_ACTIVE_PATHS: AppPaths | None = None


def set_active_paths(paths: AppPaths | None) -> None:
    """Install the process-wide resolved paths (main() at startup; tests via conftest)."""
    global _ACTIVE_PATHS
    _ACTIVE_PATHS = paths


def get_active_paths() -> AppPaths:
    """Return the active paths, resolving (and caching) defaults on first use."""
    global _ACTIVE_PATHS
    if _ACTIVE_PATHS is None:
        _ACTIVE_PATHS = resolve_paths()
    return _ACTIVE_PATHS
