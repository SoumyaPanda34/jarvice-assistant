"""Phase 4.5 portable foundation: paths, config split/migration, model lookup, reset, requirements."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import jarvice.audio.stt as stt_mod
from jarvice import paths as paths_mod
from jarvice.audio.stt import SongSTT, WhisperSTT
from jarvice.audio.wakeword import WakeWordDetector
from jarvice.config import (
    PROJECT_ROOT,
    SongSTTConfig,
    STTConfig,
    WakeWordConfig,
    deep_merge,
    load_config,
)
from jarvice.config_migration import find_personal_values, migrate_personal_config
from jarvice.logger import log_action, set_logs_dir
from jarvice.main import get_build_stamp, main
from jarvice.models import (
    WAKE_MISSING_OFFLINE_MSG,
    WhisperModelResolver,
    download_wake_model_files,
    find_wake_model_files,
    load_wake_detector,
    package_wake_dir,
    resolve_wake_model,
)
from jarvice.paths import (
    AppPaths,
    ensure_runtime_dirs,
    get_resource_dir,
    is_dir_writable,
    resolve_paths,
    writable_models_dir,
)
from jarvice.reset_data import plan_reset, run_reset_user_data
from jarvice.tools.apps import AppEntry, AppManager

FIXTURE_CONFIG = Path(__file__).resolve().parent / "fixtures" / "test_config.yaml"


def _fake_frozen_app(tmp_path: Path) -> Path:
    """Simulated frozen install under a username containing '!' (C:\\Users\\user!\\...)."""
    app_dir = tmp_path / "Users" / "boss!" / "Apps" / "Jarvice"
    (app_dir / "_internal").mkdir(parents=True)
    exe = app_dir / "Jarvice.exe"
    exe.write_bytes(b"MZ fake exe")
    return exe


def _paths(tmp_path: Path, **overrides) -> AppPaths:
    base = dict(
        app_dir=tmp_path / "app",
        resource_dir=tmp_path / "app",
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "data" / "logs",
        models_dir=tmp_path / "app" / "models",
        default_config_path=tmp_path / "app" / "config.yaml",
        frozen=False,
        data_dir_source="test",
    )
    base.update(overrides)
    return AppPaths(**base)


# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------


def test_source_mode_paths_match_pre_45_layout() -> None:
    p = resolve_paths(frozen=False)
    assert p.app_dir == PROJECT_ROOT
    assert p.data_dir == PROJECT_ROOT / "data"
    assert p.logs_dir == PROJECT_ROOT / "logs"
    assert p.models_dir == PROJECT_ROOT / "models"
    assert p.default_config_path == PROJECT_ROOT / "config.yaml"
    assert p.user_config_path == PROJECT_ROOT / "data" / "user_config.yaml"


def test_frozen_writable_app_dir_uses_portable_user_data_with_bang_username(tmp_path: Path) -> None:
    exe = _fake_frozen_app(tmp_path)
    p = resolve_paths(frozen=True, executable=exe, meipass=None)
    assert p.frozen is True
    assert p.app_dir == exe.parent
    assert "boss!" in str(p.app_dir)
    assert p.resource_dir == exe.parent / "_internal"
    assert p.data_dir == exe.parent / "user_data"
    assert p.logs_dir == exe.parent / "user_data" / "logs"
    assert p.models_dir == exe.parent / "models"
    # Write test cleaned up after itself.
    assert [x.name for x in p.data_dir.iterdir()] == []


def test_frozen_read_only_app_dir_falls_back_to_localappdata(tmp_path: Path) -> None:
    exe = _fake_frozen_app(tmp_path)
    local = tmp_path / "Users" / "boss!" / "AppData" / "Local"
    probed: list[Path] = []

    def read_only(path: Path) -> bool:
        probed.append(path)
        return False

    p = resolve_paths(frozen=True, executable=exe, meipass=tmp_path / "mei", local_appdata_fn=lambda: local, writable_fn=read_only)
    assert probed == [exe.parent / "user_data"]
    assert p.data_dir == local / "Jarvice"
    assert p.logs_dir == local / "Jarvice" / "logs"
    assert p.resource_dir == tmp_path / "mei"
    assert not (exe.parent / "user_data").exists()


def test_real_unwritable_location_detected_and_runtime_dirs_fall_back(tmp_path: Path) -> None:
    blocker = tmp_path / "boss!" / "blocker"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("a file, not a folder", encoding="utf-8")
    assert is_dir_writable(blocker / "user_data") is False
    good = tmp_path / "boss!" / "ok"
    assert is_dir_writable(good) is True
    assert list(good.iterdir()) == []

    p = _paths(tmp_path, data_dir=blocker / "data", logs_dir=blocker / "data" / "logs")
    fixed, file_ok, msg = ensure_runtime_dirs(p)
    assert file_ok is False
    assert "console-only" in msg and str(blocker / "data") in msg
    assert fixed.data_dir.exists() and fixed.data_dir != p.data_dir

    ok_paths, ok, msg_ok = ensure_runtime_dirs(_paths(tmp_path))
    assert ok is True and msg_ok == "" and ok_paths.logs_dir.is_dir()


def test_data_dir_resolution_order(tmp_path: Path) -> None:
    exe = _fake_frozen_app(tmp_path)
    override = tmp_path / "custom!" / "data"
    p1 = resolve_paths(override, frozen=True, executable=exe, writable_fn=lambda _p: pytest.fail("no write test with --data-dir"))
    assert p1.data_dir == override.resolve() and p1.data_dir_source == "--data-dir flag"
    assert p1.logs_dir == override.resolve() / "logs"
    p2 = resolve_paths(override, frozen=False)
    assert p2.data_dir == override.resolve()
    p3 = resolve_paths(frozen=False)
    assert p3.data_dir == PROJECT_ROOT / "data"
    p4 = resolve_paths(frozen=True, executable=exe, writable_fn=lambda _p: True)
    assert p4.data_dir == exe.parent / "user_data"
    p5 = resolve_paths(frozen=True, executable=exe, writable_fn=lambda _p: False, local_appdata_fn=lambda: tmp_path / "LA")
    assert p5.data_dir == tmp_path / "LA" / "Jarvice"
    models = tmp_path / "m"
    assert resolve_paths(models_dir_override=models, frozen=False).models_dir == models.resolve()


def test_resource_dir_and_bundled_config_when_frozen(tmp_path: Path) -> None:
    exe = _fake_frozen_app(tmp_path)
    internal = exe.parent / "_internal"
    assert get_resource_dir(frozen=True, executable=exe, meipass=None) == internal
    (internal / "config.yaml").write_text("assistant:\n  user_title: boss\n", encoding="utf-8")
    p = resolve_paths(frozen=True, executable=exe, writable_fn=lambda _p: True)
    assert p.default_config_path == internal / "config.yaml"
    assert internal / "models" in p.model_search_dirs()


def test_imports_have_no_filesystem_or_process_side_effects(tmp_path: Path) -> None:
    probe = r"""
import builtins, inspect, os, pathlib, subprocess, sys
pkg = os.path.join(sys.argv[1], "jarvice")
calls = []
def from_jarvice():
    return any(f.filename.startswith(pkg) for f in inspect.stack()[2:])
def wrap(name, fn, write_check=None):
    def inner(*a, **k):
        if (write_check is None or write_check(a, k)) and from_jarvice():
            calls.append(f"{name}{a[:2]!r}")
        return fn(*a, **k)
    return inner
os.mkdir = wrap("os.mkdir", os.mkdir)
os.makedirs = wrap("os.makedirs", os.makedirs)
pathlib.Path.mkdir = wrap("Path.mkdir", pathlib.Path.mkdir)
pathlib.Path.write_text = wrap("Path.write_text", pathlib.Path.write_text)
subprocess.Popen.__init__ = wrap("Popen", subprocess.Popen.__init__)
builtins.open = wrap("open", builtins.open, lambda a, k: any(c in str(k.get("mode", a[1] if len(a) > 1 else "r")) for c in "wax+"))
sys.path.insert(0, sys.argv[1])
import jarvice.paths, jarvice.config, jarvice.logger, jarvice.models, jarvice.config_migration, jarvice.reset_data
import jarvice.main
print("CALLS=" + repr(calls))
"""
    res = subprocess.run(
        [sys.executable, "-c", probe, str(PROJECT_ROOT)],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        timeout=180,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    line = [ln for ln in res.stdout.splitlines() if ln.startswith("CALLS=")][-1]
    assert line == "CALLS=[]", line


def test_logger_never_crashes_on_unwritable_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    blocker = tmp_path / "boss!" / "file"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("x", encoding="utf-8")
    import jarvice.logger as logger_mod

    logger_mod._WRITE_FAILURE_REPORTED = False
    set_logs_dir(blocker / "logs", file_logging=True)
    log_action("a", "one")
    log_action("b", "two")
    out = capsys.readouterr().out
    assert out.count("console-only logging") == 1
    set_logs_dir(tmp_path / "off", file_logging=False)
    log_action("c", "three")
    assert not (tmp_path / "off").exists()
    good = tmp_path / "boss!" / "logs"
    set_logs_dir(good, file_logging=True)
    assert "d | x" in log_action("d", "x").read_text(encoding="utf-8")


def test_build_stamp_frozen_uses_exe_mtime_without_git_or_py_scan(tmp_path: Path, monkeypatch) -> None:
    exe = _fake_frozen_app(tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("git must not run when frozen"))
    stamp = get_build_stamp(tmp_path / "nonexistent", frozen=True, executable=exe)
    assert stamp.startswith("v0.1.0 | exe_mtime=")
    assert "src_mtime" not in stamp and "git=" not in stamp
    monkeypatch.undo()
    src = get_build_stamp(PROJECT_ROOT, frozen=False)
    assert "v0.1.0" in src and "src_mtime=" in src


# ---------------------------------------------------------------------------
# 2. Config split, merge and migration
# ---------------------------------------------------------------------------


def test_deep_merge_semantics() -> None:
    base = {"audio": {"sample_rate": 16000, "input_device": None}, "music_aliases": {}, "music_provider_order": ["a", "b"]}
    over = {"audio": {"input_device": 3}, "music_aliases": {"x": "Y"}, "music_provider_order": ["c"]}
    merged = deep_merge(base, over)
    assert merged == {"audio": {"sample_rate": 16000, "input_device": 3}, "music_aliases": {"x": "Y"}, "music_provider_order": ["c"]}
    assert base["audio"]["input_device"] is None  # inputs untouched


def test_user_config_is_deep_merged_over_shipped_defaults(tmp_path: Path, capsys) -> None:
    app = tmp_path / "boss!" / "app"
    app.mkdir(parents=True)
    (app / "config.yaml").write_text(
        'assistant:\n  name: "Jarvice"\n  user_title: "boss"\naudio:\n  sample_rate: 16000\n  input_device: null\n'
        "music_provider_order:\n  - spotify_uri\n  - youtube\nsong_stt_enabled: false\nmusic_aliases: {}\n",
        encoding="utf-8",
    )
    p = _paths(tmp_path, app_dir=app, resource_dir=app, default_config_path=app / "config.yaml")
    p.data_dir.mkdir(parents=True)
    neutral = load_config(paths=p)
    assert neutral.assistant.user_title == "boss"
    assert neutral.song_stt.enabled is False
    assert neutral.music.provider_order == ["spotify_uri", "youtube"]
    assert neutral.user_config_path is None

    p.user_config_path.write_text(
        'assistant:\n  user_title: "boss!"\naudio:\n  input_device: 2\nmusic_provider_order: [spotify_api, spotify_uri, youtube]\n'
        "song_stt_enabled: true\nmusic_aliases:\n  beliver: Believer Imagine Dragons\n",
        encoding="utf-8",
    )
    cfg = load_config(paths=p)
    assert cfg.assistant.user_title == "boss!"
    assert cfg.assistant.name == "Jarvice"  # sibling key kept from defaults
    assert cfg.audio.input_device == 2 and cfg.audio.sample_rate == 16000
    assert cfg.music.provider_order == ["spotify_api", "spotify_uri", "youtube"]
    assert cfg.song_stt.enabled is True
    assert cfg.music.aliases == {"beliver": "Believer Imagine Dragons"}
    assert "Believer Imagine Dragons" in cfg.stt.hotwords
    assert cfg.user_config_path == p.user_config_path
    assert cfg.data_dir == p.data_dir and cfg.project_root == app
    assert load_config(paths=p, use_user_config=False).assistant.user_title == "boss"

    p.user_config_path.write_text("assistant: [broken", encoding="utf-8")
    broken = load_config(paths=p)
    assert broken.assistant.user_title == "boss"
    assert "Ignoring unreadable user config" in capsys.readouterr().out


def test_custom_verifier_path_resolves_under_data_dir(tmp_path: Path) -> None:
    p = _paths(tmp_path)
    cfg = load_config(FIXTURE_CONFIG, paths=p)
    assert Path(cfg.wake_word.custom_verifier_path) == p.data_dir / "wake_verifier.pkl"
    assert Path(cfg.wake_word.custom_verifier_path).is_absolute()


def test_shipped_config_yaml_holds_only_neutral_defaults() -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert find_personal_values(raw) == {}
    assert raw["assistant"]["user_title"] == "boss"
    assert raw["music_aliases"] == {} and raw["artist_aliases"] == {}
    assert raw["music_spotify_client_id"] == ""
    assert raw["audio"]["input_device"] is None and raw["audio"]["output_device"] is None
    assert raw["music_provider_order"] == ["spotify_uri", "youtube"]
    assert raw["song_stt_enabled"] is False
    assert raw["power"]["dry_run"] is True


def _effective(cfg) -> dict:
    return {
        "user_title": cfg.assistant.user_title,
        "in": cfg.audio.input_device,
        "out": cfg.audio.output_device,
        "order": list(cfg.music.provider_order),
        "aliases": dict(cfg.music.aliases),
        "artist_aliases": dict(cfg.music.artist_aliases),
        "client_id": cfg.music.spotify_client_id,
        "song": (cfg.song_stt.enabled, cfg.song_stt.model, cfg.song_stt.device, cfg.song_stt.compute_type,
                 cfg.song_stt.idle_unload_s, cfg.song_stt.preload_at_startup, cfg.song_stt.timeout_s),
        "wake": (cfg.wake_word.threshold, cfg.wake_word.single_frame_threshold, cfg.wake_word.model),
        "stt": (cfg.stt.model, cfg.stt.device, cfg.stt.compute_type, cfg.stt.initial_prompt, cfg.stt.hotwords),
        "power": cfg.power.dry_run,
    }


def test_migration_moves_personal_values_preserves_behaviour_and_is_idempotent(tmp_path: Path) -> None:
    app = tmp_path / "boss!" / "jarvis"
    app.mkdir(parents=True)
    cfg_path = app / "config.yaml"
    personal_text = FIXTURE_CONFIG.read_text(encoding="utf-8").replace(
        'audio:\n  sample_rate: 16000\n  channels: 1\n  input_device: null           # null = default system microphone',
        'audio:\n  sample_rate: 16000\n  channels: 1\n  input_device: 3              # null = default system microphone',
    ) + 'artist_aliases:\n  "the weekend": "The Weeknd"\n'
    cfg_path.write_text(personal_text, encoding="utf-8")
    p = _paths(tmp_path, app_dir=app, resource_dir=app, default_config_path=cfg_path)
    p.data_dir.mkdir(parents=True)
    # An unrelated key the user already had must survive.
    p.user_config_path.write_text("tts:\n  voice: en-US-GuyNeural\n", encoding="utf-8")

    before = _effective(load_config(paths=p, use_user_config=False))
    before_voice = "en-US-GuyNeural"

    res = migrate_personal_config(cfg_path, p.user_config_path)
    assert res.changed is True
    backup = app / "config.yaml.bak"
    assert backup.read_text(encoding="utf-8") == personal_text

    new_cfg_text = cfg_path.read_text(encoding="utf-8")
    raw_new = yaml.safe_load(new_cfg_text)
    assert find_personal_values(raw_new) == {}
    assert raw_new["assistant"]["user_title"] == "boss"
    assert raw_new["music_aliases"] == {} and raw_new["artist_aliases"] == {}
    assert raw_new["music_provider_order"] == ["spotify_uri", "youtube"]
    assert raw_new["song_stt_enabled"] is False and raw_new["audio"]["input_device"] is None
    assert raw_new["power"]["dry_run"] is True
    assert "# null = default system microphone" in new_cfg_text  # comments preserved
    assert "SAFETY: defaults to ON" in new_cfg_text

    user = yaml.safe_load(p.user_config_path.read_text(encoding="utf-8"))
    assert user["assistant"]["user_title"] == "boss!"
    assert user["audio"]["input_device"] == 3
    assert user["music_provider_order"] == ["spotify_api", "spotify_uri", "youtube"]
    assert user["song_stt_enabled"] is True and user["song_stt_model"] == "large-v3-turbo"
    assert user["music_aliases"]["kangda tera nahi"] == "Kangna Tera Ni"
    assert user["artist_aliases"] == {"the weekend": "The Weeknd"}
    assert user["tts"]["voice"] == before_voice

    after_cfg = load_config(paths=p)
    after = _effective(after_cfg)
    assert after == before  # identical behaviour after the split
    assert after_cfg.tts.voice == before_voice

    snapshot = (cfg_path.read_bytes(), p.user_config_path.read_bytes(), backup.read_bytes())
    res2 = migrate_personal_config(cfg_path, p.user_config_path)
    assert res2.changed is False
    assert (cfg_path.read_bytes(), p.user_config_path.read_bytes(), backup.read_bytes()) == snapshot


def test_migration_noop_on_neutral_config_and_cli_flag(tmp_path: Path, capsys, monkeypatch) -> None:
    app = tmp_path / "app"
    app.mkdir()
    shipped = (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")
    (app / "config.yaml").write_text(shipped, encoding="utf-8")
    res = migrate_personal_config(app / "config.yaml", tmp_path / "data" / "user_config.yaml")
    assert res.changed is False
    assert not (tmp_path / "data" / "user_config.yaml").exists()
    assert not (app / "config.yaml.bak").exists()

    personal = app / "personal.yaml"
    personal.write_text('assistant:\n  user_title: "Sir"\n', encoding="utf-8")
    data = tmp_path / "cli_data"
    assert main(["--data-dir", str(data), "--config", str(personal), "--migrate-config"]) == 0
    assert "Moved 1 personal setting" in capsys.readouterr().out
    assert yaml.safe_load((data / "user_config.yaml").read_text(encoding="utf-8")) == {"assistant": {"user_title": "Sir"}}
    assert yaml.safe_load(personal.read_text(encoding="utf-8"))["assistant"]["user_title"] == "boss"


# ---------------------------------------------------------------------------
# 3. Models
# ---------------------------------------------------------------------------


def _make_whisper_folder(base: Path, name: str) -> Path:
    folder = base / f"faster-whisper-{name}"
    folder.mkdir(parents=True)
    (folder / "model.bin").write_bytes(b"0")
    return folder


def test_whisper_lookup_order_bundled_then_resource_then_name(tmp_path: Path) -> None:
    models = tmp_path / "boss!" / "models"
    res_models = tmp_path / "boss!" / "_internal" / "models"
    printed: list[str] = []
    resolver = WhisperModelResolver([models, res_models], print_fn=printed.append)

    assert resolver("base.en") == ("base.en", {})
    assert any("Hugging Face cache" in m for m in printed)

    res_folder = _make_whisper_folder(res_models, "base.en")
    assert resolver("base.en") == (str(res_folder), {"local_files_only": True})
    app_folder = _make_whisper_folder(models, "base.en")
    assert resolver("base.en") == (str(app_folder), {"local_files_only": True})
    (models / "faster-whisper-small").mkdir()  # folder without model.bin is ignored
    assert resolver("small") == ("small", {})


def test_stt_loaders_pass_bundled_folder_with_local_files_only(tmp_path: Path) -> None:
    models = tmp_path / "models"
    base_folder = _make_whisper_folder(models, "base.en")
    turbo_folder = _make_whisper_folder(models, "large-v3-turbo")
    resolver = WhisperModelResolver([models], print_fn=lambda _m: None)
    calls: list[tuple[str, dict]] = []

    class FakeModel:
        def __init__(self, model, **kwargs):
            calls.append((model, kwargs))

    stt = WhisperSTT(STTConfig(), model_factory=FakeModel, model_resolver=resolver)
    stt.load()
    assert calls[-1][0] == str(base_folder) and calls[-1][1]["local_files_only"] is True
    assert calls[-1][1]["device"] == "cpu" and calls[-1][1]["compute_type"] == "int8"

    plain = WhisperSTT(STTConfig(), model_factory=FakeModel)
    plain.load()
    assert calls[-1][0] == "base.en" and "local_files_only" not in calls[-1][1]

    song = SongSTT(SongSTTConfig(device="cpu", compute_type="int8"), model_factory=FakeModel, model_resolver=resolver, print_fn=lambda _m: None)
    song._load_sync()
    assert calls[-1][0] == str(turbo_folder) and calls[-1][1]["local_files_only"] is True


def _copy_package_wake_files(dest: Path) -> None:
    pkg = package_wake_dir()
    assert pkg is not None
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("hey_jarvis_v0.1.onnx", "melspectrogram.onnx", "embedding_model.onnx"):
        (dest / name).write_bytes((pkg / name).read_bytes())


def test_wake_lookup_order_bundled_package_download(tmp_path: Path) -> None:
    models = tmp_path / "models"
    pkg = tmp_path / "pkg"
    assert find_wake_model_files("hey_jarvis", [models], package_dir=None) is None

    _copy_package_wake_files(pkg)
    found_pkg = find_wake_model_files("hey_jarvis", [models], package_dir=pkg)
    assert found_pkg is not None and found_pkg.source == "package"

    _copy_package_wake_files(models / "openwakeword")
    found = find_wake_model_files("hey_jarvis", [models], package_dir=pkg)
    assert found is not None and found.source == "bundled"
    assert found.model_path == models / "openwakeword" / "hey_jarvis_v0.1.onnx"


def test_wake_download_goes_to_writable_models_dir_not_site_packages(tmp_path: Path) -> None:
    p = _paths(tmp_path)
    downloads: list[tuple[str, Path]] = []

    def fake_download(url: str, dest: Path) -> None:
        downloads.append((url, dest))
        dest.write_bytes(b"onnx")

    res = resolve_wake_model(
        "hey_jarvis", p.model_search_dirs(), lambda: writable_models_dir(p),
        online_fn=lambda: True, download_fn=fake_download, package_dir=None, print_fn=lambda _m: None,
    )
    assert res.files is not None and res.files.source == "downloaded"
    assert {d.parent for _, d in downloads} == {p.models_dir / "openwakeword"}
    assert all(u.startswith("https://github.com/dscripka/openWakeWord/releases/") for u, _ in downloads)
    pkg = package_wake_dir()
    assert pkg is not None and all(pkg not in d.parents for _, d in downloads)

    # Read-only models dir -> <data_dir>\models
    blocker = tmp_path / "ro"
    blocker.write_text("file", encoding="utf-8")
    p_ro = _paths(tmp_path, models_dir=blocker / "models")
    assert writable_models_dir(p_ro) == p_ro.data_dir / "models"

    # Offline -> spoken reason, no download attempt, no crash.
    off = resolve_wake_model(
        "hey_jarvis", [tmp_path / "empty"], lambda: pytest.fail("no download dir when offline"),
        online_fn=lambda: False, download_fn=lambda *_a: pytest.fail("no download offline"), package_dir=None,
    )
    assert off.files is None and off.message == WAKE_MISSING_OFFLINE_MSG

    # Download failure -> reason, no crash.
    def broken(url: str, dest: Path) -> None:
        raise OSError("blocked")

    fail = resolve_wake_model(
        "hey_jarvis", [tmp_path / "empty2"], tmp_path / "dl", online_fn=lambda: True,
        download_fn=broken, package_dir=None, print_fn=lambda _m: None,
    )
    assert fail.files is None and "couldn't download" in fail.message


def test_bundled_wake_model_loads_and_scores_with_unchanged_detector(tmp_path: Path) -> None:
    bundled = tmp_path / "boss!" / "models" / "openwakeword"
    _copy_package_wake_files(bundled)
    files = find_wake_model_files("hey_jarvis", [bundled.parent], package_dir=None)
    assert files is not None and files.source == "bundled"
    det = WakeWordDetector(WakeWordConfig())
    load_wake_detector(det, files)
    assert det._model_key == "hey_jarvis_v0.1"
    score, triggered, _hits = det.step_and_check(np.zeros(1280, dtype=np.int16))
    assert 0.0 <= score < 0.15 and triggered is False

    # Audit fix: the package source is also loaded with explicit paths, never via detector.load()
    # (whose fallback would download into site-packages).
    class NoLoad(WakeWordDetector):
        def load(self) -> None:  # pragma: no cover - must not be reached
            if self._model is None:
                pytest.fail("detector.load() must not be used by load_wake_detector")

    pkg_files = find_wake_model_files("hey_jarvis", [tmp_path / "none"])
    assert pkg_files is not None and pkg_files.source == "package"
    det_pkg = NoLoad(WakeWordConfig())
    load_wake_detector(det_pkg, pkg_files)
    assert det_pkg._model_key == "hey_jarvis_v0.1"
    assert det_pkg.predict_frame(np.zeros(1280, dtype=np.int16)) < 0.15


def test_download_wake_model_files_skips_existing(tmp_path: Path) -> None:
    target = tmp_path / "ow"
    target.mkdir()
    (target / "melspectrogram.onnx").write_bytes(b"m")
    got: list[str] = []
    files = download_wake_model_files("hey_jarvis", target, download_fn=lambda u, d: (got.append(d.name), d.write_bytes(b"x")))
    assert sorted(got) == ["embedding_model.onnx", "hey_jarvis_v0.1.onnx"]
    assert files.melspec_path.read_bytes() == b"m"


# ---------------------------------------------------------------------------
# 4. CUDA DLL search
# ---------------------------------------------------------------------------


def test_cuda_dll_search_includes_portable_nvidia_folders(tmp_path: Path, monkeypatch) -> None:
    exe = _fake_frozen_app(tmp_path)
    mei = tmp_path / "boss!" / "mei"
    (exe.parent / "nvidia" / "cublas" / "bin").mkdir(parents=True)
    (mei / "nvidia" / "cudnn" / "bin").mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(sys, "_MEIPASS", str(mei), raising=False)
    dirs = stt_mod._candidate_cuda_dll_dirs()
    assert (exe.parent / "nvidia" / "cublas" / "bin").resolve() in dirs
    assert (mei / "nvidia" / "cudnn" / "bin").resolve() in dirs


# ---------------------------------------------------------------------------
# 6. Other laptops: app index validation & Get-StartApps fallback
# ---------------------------------------------------------------------------


def test_app_index_validation_and_start_apps_fallback(tmp_path: Path) -> None:
    data = tmp_path / "boss!" / "data"
    lnk_dir = tmp_path / "lnks"
    lnk_dir.mkdir()
    lnks = []
    for i in range(10):
        f = lnk_dir / f"App{i}.lnk"
        f.write_text("x", encoding="utf-8")
        lnks.append(AppEntry(name=f"App{i}", kind="lnk", target=str(f), exe_hint=f"app{i}"))
    printed: list[str] = []
    scans = {"n": 0}

    def uwp_blocked():
        scans["n"] += 1
        return [], "exit code 1 (Get-StartApps is blocked by policy)"

    mgr = AppManager(data_dir=data, logs_dir=tmp_path / "logs", lnk_scan_fn=lambda: list(lnks),
                     uwp_scan_fn=uwp_blocked, machine_name_fn=lambda: "LAPTOP-A", print_fn=printed.append)
    entries = mgr.refresh_index()
    assert len(entries) == 10
    mgr.refresh_index()
    assert scans["n"] == 2
    assert len([m for m in printed if "Get-StartApps is unavailable" in m]) == 1
    saved = json.loads((data / "app_index.json").read_text(encoding="utf-8"))
    assert saved["machine"] == "LAPTOP-A" and saved["version"] == 2 and len(saved["entries"]) == 10

    assert len(mgr.load_cached_index()) == 10 and mgr.last_index_rejection == ""

    other = AppManager(data_dir=data, logs_dir=tmp_path / "logs", machine_name_fn=lambda: "OTHER-PC")
    assert other.load_cached_index() == []
    assert "machine name changed" in other.last_index_rejection

    for f in list(lnk_dir.iterdir())[:3]:
        f.unlink()
    assert len(mgr.load_cached_index()) == 10  # 30% missing is still OK
    next(iter(lnk_dir.iterdir())).unlink()
    assert mgr.load_cached_index() == []  # 40% missing -> rebuild
    assert "shortcut targets missing" in mgr.last_index_rejection

    legacy = data / "app_index.json"
    legacy.write_text(json.dumps([{"name": "Legacy", "kind": "uwp", "target": "X!App", "exe_hint": "legacy"}]), encoding="utf-8")
    assert [e.name for e in mgr.load_cached_index()] == ["Legacy"]


def test_get_start_apps_checked_reports_failures() -> None:
    from jarvice.tools.apps import scan_uwp_start_apps_checked

    class Res:
        def __init__(self, rc, out, err=""):
            self.returncode, self.stdout, self.stderr = rc, out, err

    assert scan_uwp_start_apps_checked(lambda *a, **k: Res(1, "", "blocked by policy\nmore"))[1] == "exit code 1 (blocked by policy)"

    def boom(*a, **k):
        raise FileNotFoundError("powershell.exe")

    entries, err = scan_uwp_start_apps_checked(boom)
    assert entries == [] and "FileNotFoundError" in err
    ok_entries, ok_err = scan_uwp_start_apps_checked(lambda *a, **k: Res(0, '[{"Name":"Spotify","AppID":"Spotify!App"}]'))
    assert ok_err is None and ok_entries[0].name == "Spotify"


# ---------------------------------------------------------------------------
# 7. --reset-user-data / --show-data-dir
# ---------------------------------------------------------------------------


def _seed_user_data(p: AppPaths) -> list[Path]:
    p.data_dir.mkdir(parents=True, exist_ok=True)
    p.logs_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for name in ("spotify_token", "music.db", "music.db-wal", "app_index.json", "app_choices.json", "user_config.yaml", "reminders.db"):
        f = p.data_dir / name
        f.write_text("x", encoding="utf-8")
        made.append(f)
    for d in ("wake_samples", "bench_samples_v2"):
        (p.data_dir / d).mkdir()
        (p.data_dir / d / "a.wav").write_bytes(b"RIFF")
        made.append(p.data_dir / d)
    (p.logs_dir / "jarvice.log").write_text("log", encoding="utf-8")
    made.append(p.logs_dir / "jarvice.log")
    return made


def test_reset_user_data_requires_yes_and_keeps_models_and_config(tmp_path: Path) -> None:
    app = tmp_path / "boss!" / "app"
    p = _paths(tmp_path, app_dir=app, models_dir=app / "models", default_config_path=app / "config.yaml",
               data_dir=tmp_path / "boss!" / "data", logs_dir=tmp_path / "boss!" / "data" / "logs")
    made = _seed_user_data(p)
    (p.models_dir / "openwakeword").mkdir(parents=True)
    model_file = p.models_dir / "openwakeword" / "hey_jarvis_v0.1.onnx"
    model_file.write_bytes(b"onnx")
    p.default_config_path.write_text("assistant: {}\n", encoding="utf-8")
    ducking = p.data_dir / "ducking_state.json"  # audit: now part of the reset
    ducking.write_text("{}", encoding="utf-8")
    made.append(ducking)
    keep = p.data_dir / "wake_verifier.pkl"  # not in the reset list
    keep.write_bytes(b"pkl")

    planned = plan_reset(p)
    assert set(planned) == set(made)

    out: list[str] = []
    assert run_reset_user_data(p, input_fn=lambda _q: "yes", print_fn=out.append) == 1
    assert all(m.exists() for m in made) and "Cancelled" in out[-1]

    assert run_reset_user_data(p, input_fn=lambda _q: "YES", print_fn=out.append) == 0
    assert not any(m.exists() for m in made)
    assert model_file.exists() and p.default_config_path.exists() and keep.exists()
    assert run_reset_user_data(p, input_fn=lambda _q: pytest.fail("no prompt"), print_fn=out.append) == 0


def test_reset_never_deletes_models_inside_data_dir(tmp_path: Path) -> None:
    data = tmp_path / "data"
    p = _paths(tmp_path, data_dir=data, logs_dir=data, models_dir=data / "models")
    (data / "models").mkdir(parents=True)
    (data / "models" / "m.onnx").write_bytes(b"1")
    (data / "jarvice.log").write_text("x", encoding="utf-8")
    planned = plan_reset(p)
    assert data / "jarvice.log" in planned and data / "models" not in planned


def test_cli_show_data_dir_and_reset(tmp_path: Path, capsys, monkeypatch) -> None:
    data = tmp_path / "boss!" / "cli"
    assert main(["--data-dir", str(data), "--show-data-dir"]) == 0
    out = capsys.readouterr().out
    assert f"data_dir:    {data.resolve()}" in out and "--data-dir flag" in out

    data.mkdir(parents=True)
    (data / "music.db").write_text("x", encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda _q: "YES")
    assert main(["--data-dir", str(data), "--reset-user-data"]) == 0
    assert not (data / "music.db").exists()


# ---------------------------------------------------------------------------
# 5. Requirements files
# ---------------------------------------------------------------------------


def _req_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]


def test_requirements_files_parse_and_split() -> None:
    from packaging.requirements import Requirement

    names: dict[str, set[str]] = {}
    for fname in ("requirements-lite.txt", "requirements-gpu.txt", "requirements-full.txt", "requirements-dev.txt", "requirements.txt"):
        path = PROJECT_ROOT / fname
        pkgs: set[str] = set()
        for ln in _req_lines(path):
            if ln.startswith("-r "):
                assert (PROJECT_ROOT / ln[3:].strip()).exists(), ln
                pkgs.add(ln)
            else:
                pkgs.add(Requirement(ln).name.lower())
        names[fname] = pkgs

    lite = names["requirements-lite.txt"]
    assert {"pywin32", "faster-whisper", "openwakeword", "apscheduler", "spotipy", "pyyaml"} <= lite
    assert not any(n.startswith("nvidia") for n in lite) and "pytest" not in lite
    assert names["requirements-gpu.txt"] == {"nvidia-cublas-cu12", "nvidia-cudnn-cu12"}
    assert names["requirements-full.txt"] == {"-r requirements-lite.txt", "-r requirements-gpu.txt"}
    assert names["requirements-dev.txt"] == {"-r requirements-lite.txt", "pytest"}
    assert "-r requirements-full.txt" in names["requirements.txt"]
