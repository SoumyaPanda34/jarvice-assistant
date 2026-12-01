"""Phase 4.5 audit & hardening: offline models, read-only fallback, reset safety, merge, worker exit."""

from __future__ import annotations

import logging
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import pytest
import yaml

import jarvice.main as main_mod
import jarvice.models as models_mod
from jarvice.audio.stt import WhisperSTT
from jarvice.audio.wakeword import WakeWordDetector
from jarvice.config import PROJECT_ROOT, STTConfig, WakeWordConfig, load_config
from jarvice.models import (
    SILERO_VAD_FILE,
    find_wake_model_files,
    install_silero_vad_path,
    installed_silero_vad_path,
    load_wake_detector,
    package_wake_dir,
    resolve_wake_model,
)
from jarvice.paths import AppPaths, get_active_paths, writable_models_dir
from jarvice.reset_data import plan_reset, run_reset_user_data
from jarvice.tools.settings import _ComSettingsWorker, _PersistentPowerShellHelper

WAKE_FILES = ("hey_jarvis_v0.1.onnx", "melspectrogram.onnx", "embedding_model.onnx")


def _copy_wake(dest: Path) -> None:
    pkg = package_wake_dir()
    assert pkg is not None
    dest.mkdir(parents=True, exist_ok=True)
    for name in WAKE_FILES:
        shutil.copy2(pkg / name, dest / name)


def _frozen_paths(tmp_path: Path, *, app_models_writable: bool = False) -> AppPaths:
    """Simulated frozen install: <app_dir> read-only (Program Files style) under a '!' username."""
    root = tmp_path / "Users" / "boss!"
    app = root / "Program Files" / "Jarvice"
    app.mkdir(parents=True)
    if app_models_writable:
        models = app / "models"
    else:
        blocker = app / "ro_marker"
        blocker.write_text("read-only stand-in", encoding="utf-8")
        models = blocker / "models"  # mkdir under a file always fails -> behaves read-only
    data = root / "AppData" / "Local" / "Jarvice"
    return AppPaths(
        app_dir=app,
        resource_dir=app / "_internal",
        data_dir=data,
        logs_dir=data / "logs",
        models_dir=models,
        default_config_path=app / "_internal" / "config.yaml",
        frozen=True,
        data_dir_source="test frozen",
    )


# ---------------------------------------------------------------------------
# Item 1: offline bundled models
# ---------------------------------------------------------------------------


def test_bundled_wake_model_reads_only_bundled_onnx_files(tmp_path: Path, monkeypatch) -> None:
    import onnxruntime as ort

    bundled = tmp_path / "boss!" / "models" / "openwakeword"
    _copy_wake(bundled)
    files = find_wake_model_files("hey_jarvis", [bundled.parent], package_dir=None)
    assert files is not None and files.source == "bundled"

    opened: list[str] = []
    real_session = ort.InferenceSession

    def recording_session(path, *args, **kwargs):
        opened.append(str(path))
        return real_session(path, *args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", recording_session)
    det = WakeWordDetector(WakeWordConfig())
    load_wake_detector(det, files)
    assert sorted(Path(p).name for p in opened) == sorted(WAKE_FILES)
    assert all(Path(p).parent == bundled for p in opened)
    pkg = package_wake_dir()
    assert pkg is not None and not any(str(pkg) in p for p in opened)
    assert det._model is not None


def test_silero_vad_hook_uses_bundled_copy_and_stt_vad_works(tmp_path: Path, monkeypatch) -> None:
    import faster_whisper.vad as fw_vad

    monkeypatch.setattr(fw_vad, "get_assets_path", fw_vad.get_assets_path)  # restored after the test
    src = installed_silero_vad_path()
    assert src is not None
    models = tmp_path / "boss!" / "models"
    (models / "silero_vad").mkdir(parents=True)
    shutil.copy2(src, models / "silero_vad" / SILERO_VAD_FILE)

    used = install_silero_vad_path([tmp_path / "missing", models])
    try:
        assert used == models / "silero_vad" / SILERO_VAD_FILE
        assert Path(fw_vad.get_assets_path()) == models / "silero_vad"
        assert fw_vad.get_vad_model() is not None
        # Real base.en transcription with vad_filter=True goes through the hooked VAD path.
        stt = WhisperSTT(STTConfig())
        assert stt.transcribe(np.zeros(16000, dtype=np.float32)).text == ""
    finally:
        fw_vad.get_vad_model.cache_clear()


def test_silero_vad_hook_falls_back_and_warns_when_missing(tmp_path: Path, monkeypatch) -> None:
    import faster_whisper.vad as fw_vad

    monkeypatch.setattr(fw_vad, "get_assets_path", fw_vad.get_assets_path)
    original = fw_vad.get_assets_path
    assert install_silero_vad_path([tmp_path]) == installed_silero_vad_path()
    assert fw_vad.get_assets_path is original  # untouched when nothing bundled

    monkeypatch.setattr(models_mod, "installed_silero_vad_path", lambda: None)
    printed: list[str] = []
    assert install_silero_vad_path([tmp_path], print_fn=printed.append) is None
    assert printed and "Silero VAD" in printed[0]


def test_fetch_models_dry_run_lists_wake_helpers_and_silero(tmp_path: Path) -> None:
    res = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "fetch_models.py"), "--dry-run", "--models-dir", str(tmp_path / "m!")],
        capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, res.stderr[-1000:]
    out = res.stdout
    for name in ("hey_jarvis_v0.1.onnx", "melspectrogram.onnx", "embedding_model.onnx"):
        assert str(tmp_path / "m!" / "openwakeword" / name) in out
    assert str(tmp_path / "m!" / "silero_vad" / SILERO_VAD_FILE) in out
    assert not (tmp_path / "m!").exists()  # dry run writes nothing


# ---------------------------------------------------------------------------
# Item 2: read-only <app_dir> -> downloads land in <data_dir>\models and are found again
# ---------------------------------------------------------------------------


def test_read_only_app_dir_download_goes_to_data_models_and_is_found_next_start(tmp_path: Path) -> None:
    p = _frozen_paths(tmp_path)
    assert p.model_search_dirs() == [p.models_dir, p.resource_dir / "models", p.data_dir / "models"]
    assert writable_models_dir(p) == p.data_dir / "models"

    downloaded: list[Path] = []
    pkg = package_wake_dir()

    def fake_download(url: str, dest: Path) -> None:
        downloaded.append(dest)
        shutil.copy2(pkg / dest.name, dest)

    first = resolve_wake_model(
        "hey_jarvis", p.model_search_dirs(), lambda: writable_models_dir(p),
        online_fn=lambda: True, download_fn=fake_download, package_dir=None, print_fn=lambda _m: None,
    )
    assert first.files is not None
    target = p.data_dir / "models" / "openwakeword"
    assert {d.parent for d in downloaded} == {target}
    assert not any(p.app_dir in d.parents for d in downloaded)
    assert not any(pkg in d.parents for d in downloaded)

    # Next start, offline: found in <data_dir>\models without any download attempt.
    second = resolve_wake_model(
        "hey_jarvis", p.model_search_dirs(), lambda: pytest.fail("no download needed"),
        online_fn=lambda: pytest.fail("no connectivity check needed"),
        download_fn=lambda *_a: pytest.fail("no download"), package_dir=None,
    )
    assert second.files is not None and second.files.model_path.parent == target
    det = WakeWordDetector(WakeWordConfig())
    load_wake_detector(det, second.files)
    assert det._model is not None


def test_model_lookup_precedence_app_resource_data_package(tmp_path: Path) -> None:
    p = _frozen_paths(tmp_path, app_models_writable=True)
    pkg = tmp_path / "pkg"
    _copy_wake(pkg)
    dirs = [p.models_dir / "openwakeword", p.resource_dir / "models" / "openwakeword", p.data_dir / "models" / "openwakeword"]
    for d in dirs:
        _copy_wake(d)
    for expected in dirs:
        found = find_wake_model_files("hey_jarvis", p.model_search_dirs(), package_dir=pkg)
        assert found is not None and found.model_path.parent == expected
        shutil.rmtree(expected)
    last = find_wake_model_files("hey_jarvis", p.model_search_dirs(), package_dir=pkg)
    assert last is not None and last.source == "package" and last.model_path.parent == pkg

    # Whisper uses the same order.
    from jarvice.models import WhisperModelResolver

    data_whisper = p.data_dir / "models" / "faster-whisper-base.en"
    data_whisper.mkdir(parents=True)
    (data_whisper / "model.bin").write_bytes(b"0")
    assert WhisperModelResolver(p.model_search_dirs(), print_fn=lambda _m: None)("base.en") == (
        str(data_whisper), {"local_files_only": True},
    )


# ---------------------------------------------------------------------------
# Item 3: --reset-user-data completeness & Windows file-lock safety
# ---------------------------------------------------------------------------


def _seed(data: Path, logs: Path) -> list[Path]:
    data.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    items = []
    for name in ("spotify_token", "music.db", "app_index.json", "app_choices.json", "user_config.yaml",
                 "reminders.db", "reminders.db-journal", "ducking_state.json"):
        (data / name).write_text("x", encoding="utf-8")
        items.append(data / name)
    (data / "wake_samples").mkdir()
    (data / "wake_samples" / "attempt_01.wav").write_bytes(b"RIFF")
    items.append(data / "wake_samples")
    for name in ("jarvice.log", "jarvice.log.1", "actions.log"):
        (logs / name).write_text("log", encoding="utf-8")
        items.append(logs / name)
    return items


def test_reset_runs_before_logging_and_sqlite_and_deletes_ducking_state(tmp_path: Path, monkeypatch, capsys) -> None:
    data = tmp_path / "boss!" / "user_data"
    items = _seed(data, data / "logs")
    models = tmp_path / "boss!" / "models"
    (models / "openwakeword").mkdir(parents=True)
    (models / "openwakeword" / "hey_jarvis_v0.1.onnx").write_bytes(b"onnx")

    restored: list[Path] = []
    monkeypatch.setattr(main_mod, "_restore_ducked_music_before_reset", lambda p: restored.append(p.data_dir))
    monkeypatch.setattr(main_mod, "setup_logging", lambda *a, **k: pytest.fail("logging must not start for reset"))
    monkeypatch.setattr(main_mod, "load_config", lambda *a, **k: pytest.fail("config/stores must not load for reset"))
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("no SQLite connection during reset"))
    monkeypatch.setattr("builtins.input", lambda _q: "YES")

    handlers_before = list(logging.getLogger("jarvice").handlers)
    rc = main_mod.main(["--data-dir", str(data), "--models-dir", str(models), "--reset-user-data"])
    assert rc == 0, capsys.readouterr().out
    assert not any(i.exists() for i in items)
    assert (models / "openwakeword" / "hey_jarvis_v0.1.onnx").exists()
    assert restored == [data.resolve()]  # ducked volume restored before ducking_state.json is removed
    assert logging.getLogger("jarvice").handlers == handlers_before
    for h in logging.getLogger("jarvice").handlers:
        assert str(data) not in str(getattr(h, "baseFilename", ""))


def test_reset_source_layout_logs_outside_data_dir_and_keeps_config(tmp_path: Path) -> None:
    project = tmp_path / "boss!" / "jarvis"
    p = AppPaths(
        app_dir=project, resource_dir=project, data_dir=project / "data", logs_dir=project / "logs",
        models_dir=project / "models", default_config_path=project / "config.yaml",
    )
    items = _seed(p.data_dir, p.logs_dir)
    p.default_config_path.write_text("assistant: {}\n", encoding="utf-8")
    (p.models_dir / "silero_vad").mkdir(parents=True)
    (p.models_dir / "silero_vad" / SILERO_VAD_FILE).write_bytes(b"1")
    assert set(plan_reset(p)) == set(items)
    assert run_reset_user_data(p, input_fn=lambda _q: "YES", print_fn=lambda _m: None) == 0
    assert not any(i.exists() for i in items)
    assert p.default_config_path.exists() and (p.models_dir / "silero_vad" / SILERO_VAD_FILE).exists()
    assert p.logs_dir.is_dir()  # source logs folder itself is kept, only its contents go


def test_reset_with_locked_log_file_reports_instead_of_crashing(tmp_path: Path) -> None:
    data = tmp_path / "data"
    p = AppPaths(app_dir=tmp_path, resource_dir=tmp_path, data_dir=data, logs_dir=data / "logs",
                 models_dir=tmp_path / "models", default_config_path=tmp_path / "config.yaml")
    _seed(data, p.logs_dir)
    out: list[str] = []
    handle = open(p.logs_dir / "jarvice.log", "a", encoding="utf-8")  # another Jarvice still running
    try:
        rc = run_reset_user_data(p, input_fn=lambda _q: "YES", print_fn=out.append)
    finally:
        handle.close()
    if sys.platform == "win32":
        assert rc == 1
        assert any("jarvice.log" in m and "PermissionError" in m for m in out)
        assert not (data / "ducking_state.json").exists() and not (data / "music.db").exists()
    else:  # pragma: no cover
        assert rc == 0


# ---------------------------------------------------------------------------
# Item 4: deep-merge list replacement & test isolation
# ---------------------------------------------------------------------------


def test_user_list_keys_replace_default_lists(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "config.yaml").write_text(
        "music_provider_order:\n  - spotify_uri\n  - youtube\nhibernate:\n  games: [a.exe, b.exe]\n"
        "apps:\n  protected_processes: [explorer.exe]\n",
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir()
    (data / "user_config.yaml").write_text(
        "music_provider_order: [youtube, spotify_uri]\nhibernate:\n  games: [b.exe]\n", encoding="utf-8"
    )
    p = AppPaths(app_dir=app, resource_dir=app, data_dir=data, logs_dir=data / "logs",
                 models_dir=app / "models", default_config_path=app / "config.yaml")
    cfg = load_config(paths=p)
    assert cfg.music.provider_order == ["youtube", "spotify_uri"]  # replaced, not appended
    assert cfg.hibernate.games == ["b.exe"]
    assert cfg.apps.protected_processes == ["explorer.exe"]  # untouched default list kept as-is

    (data / "user_config.yaml").write_text("music_provider_order: [spotify_api, spotify_uri, youtube]\n", encoding="utf-8")
    order = load_config(paths=p).music.provider_order
    assert order == ["spotify_api", "spotify_uri", "youtube"] and len(order) == len(set(order))


def test_pytest_never_reads_project_user_config() -> None:
    active = get_active_paths()
    assert active.data_dir != PROJECT_ROOT / "data"
    assert active.user_config_path != PROJECT_ROOT / "data" / "user_config.yaml"
    cfg = load_config()
    assert cfg.user_config_path is None
    assert Path(active.default_config_path).name == "test_config.yaml"


# ---------------------------------------------------------------------------
# Item 5: background workers exit cleanly
# ---------------------------------------------------------------------------


def test_com_worker_close_stops_sta_thread() -> None:
    worker = _ComSettingsWorker()
    assert worker.call(lambda: 41 + 1) == 42
    thread = worker._thread
    assert thread is not None and thread.is_alive()
    worker.close()
    assert not thread.is_alive()
    worker.close()  # idempotent
    assert worker.call(lambda: "restarts on demand") == "restarts on demand"
    worker.close()


def _wait_gone(pid: int, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return True
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.2)
    return False


def test_powershell_helper_close_terminates_process() -> None:
    helper = _PersistentPowerShellHelper()
    try:
        helper.prewarm()
    except Exception as exc:  # pragma: no cover - environment without WinRT PowerShell
        pytest.skip(f"PowerShell helper unavailable: {exc}")
    assert helper._proc is not None
    pid = helper._proc.pid
    assert psutil.pid_exists(pid)
    helper.close()
    assert _wait_gone(pid)


@pytest.mark.parametrize("ending", ["normal_exit", "hard_kill"])
def test_no_orphan_powershell_after_parent_exit_or_hard_kill(ending: str) -> None:
    script = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
        "from jarvice.tools.settings import _WindowsSettingsBackend\n"
        "b = _WindowsSettingsBackend()\n"
        "b._ps_helper.prewarm()\n"
        "b._com.call(lambda: 1)\n"
        "print('PID', b._ps_helper._proc.pid, flush=True)\n"
        + ("os._exit(0)\n" if ending == "hard_kill" else "sys.exit(0)\n")
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=90)
    pid_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("PID ")]
    if not pid_lines:  # pragma: no cover
        pytest.skip(f"helper did not start: {res.stderr[-500:]}")
    pid = int(pid_lines[-1].split()[1])
    # normal exit: atexit close(); hard kill (no atexit): helper sees stdin EOF and exits by itself.
    assert _wait_gone(pid), f"powershell.exe {pid} still running after parent {ending}"
