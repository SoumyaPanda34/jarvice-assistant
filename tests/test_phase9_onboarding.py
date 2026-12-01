"""Phase 9: first-run setup wizard, real-inference --check-models, shareable Lite distribution helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

import jarvice.main as main_mod
import jarvice.onboarding as ob
from jarvice.config import PROJECT_ROOT, JarviceConfig, load_config
from jarvice.main import parse_args
from jarvice.paths import INSTALLED_MARKER, AppPaths, resolve_paths

FIXTURE_CONFIG = Path(__file__).parent / "fixtures" / "test_config.yaml"


def _paths(tmp_path: Path) -> AppPaths:
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "config.yaml"
    if not cfg.exists():
        cfg.write_bytes(FIXTURE_CONFIG.read_bytes())
    return AppPaths(app_dir=tmp_path, resource_dir=tmp_path, data_dir=data, logs_dir=data / "logs",
                    models_dir=tmp_path / "models", default_config_path=cfg)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class _Script:
    """Feeds scripted answers; an Exception instance in the list is raised instead (Ctrl+C / EOF)."""

    def __init__(self, answers: list) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        nxt = self.answers.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


DEVICES = [
    ob.InputDevice(index=None, name="System default (Mic A)", config_value=None),
    ob.InputDevice(index=1, name="Mic A", config_value="Mic A, MME"),
    ob.InputDevice(index=2, name="USB Mic B", config_value="USB Mic B, MME"),
]


def _healthy(_dev, seconds, sr):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _wizard_kwargs(script: _Script, out: list[str], spoken: list[tuple[str, bool]], record_fn=_healthy) -> dict:
    return dict(
        input_fn=script,
        print_fn=out.append,
        devices_fn=lambda: DEVICES,
        record_fn=record_fn,
        speak_fn=lambda text, offline: spoken.append((text, offline)) or ("pyttsx3" if offline else "edge-tts(stream)"),
        wake_status_fn=lambda: (True, "bundled model"),
    )


# --- first-run detection --------------------------------------------------------------------------


def test_first_run_triggers_only_without_user_config(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    assert ob.should_run_first_time_setup(parse_args([]), paths, interactive=True) is True
    assert ob.should_run_first_time_setup(parse_args(["--no-wake"]), paths, interactive=True) is True
    assert ob.should_run_first_time_setup(parse_args([]), paths, interactive=False) is False  # no console
    paths.user_config_path.write_text("assistant:\n  user_title: boss!\n", encoding="utf-8")
    assert ob.needs_first_run_setup(paths) is False
    assert ob.should_run_first_time_setup(parse_args([]), paths, interactive=True) is False  # laptop case


@pytest.mark.parametrize("flags", [
    ["--no-setup"], ["--text"], ["--check-models"], ["--show-data-dir"], ["--reset-user-data"],
    ["--migrate-config"], ["--setup"], ["--list-devices"], ["--tts-test", "hi"], ["--wake-test"],
    ["--spotify-status"],
])
def test_first_run_skipped_for_non_voice_flags(tmp_path: Path, flags: list[str]) -> None:
    assert ob.should_run_first_time_setup(parse_args(flags), _paths(tmp_path), interactive=True) is False


def test_repo_user_config_is_never_reprompted() -> None:
    real = PROJECT_ROOT / "data" / "user_config.yaml"
    if not real.exists():
        pytest.skip("no developer user_config.yaml in this checkout")
    p = resolve_paths(frozen=False)
    assert p.user_config_path == real
    assert ob.should_run_first_time_setup(parse_args([]), p, interactive=True) is False


# --- mic level analyzer ---------------------------------------------------------------------------


def test_mic_level_silent_healthy_clipping() -> None:
    sr = 16000
    t = np.arange(sr) / sr
    silent = ob.analyze_mic_level(np.full(sr, 0.004, dtype=np.float32))
    assert silent.status == "silent" and "muted" in silent.message
    assert ob.analyze_mic_level(np.zeros(sr, dtype=np.float32)).status == "silent"
    assert ob.analyze_mic_level(None).status == "silent"
    assert ob.analyze_mic_level(np.array([], dtype=np.float32)).status == "silent"
    ok = ob.analyze_mic_level((0.35 * np.sin(2 * np.pi * 300 * t)).astype(np.float32))
    assert ok.status == "ok" and abs(ok.peak - 0.35) < 1e-3 and ok.rms > 0.2
    clip = ob.analyze_mic_level(np.clip(1.4 * np.sin(2 * np.pi * 300 * t), -1, 1).astype(np.float32))
    assert clip.status == "clipping" and "Lower the input level" in clip.message
    assert ob.analyze_mic_level(np.array([0.0, 0.0101], dtype=np.float32)).status == "ok"   # just above silent
    assert ob.analyze_mic_level(np.array([0.0, -0.951], dtype=np.float32)).status == "clipping"


def test_list_input_devices_uses_default_hostapi_and_name_values() -> None:
    class FakeSD:
        class default:
            device = (1, 3)

        @staticmethod
        def query_devices(query=None, kind=None):
            devs = [
                {"name": "Microsoft Sound Mapper - Input", "max_input_channels": 2, "hostapi": 0, "index": 0},
                {"name": "Mic A", "max_input_channels": 1, "hostapi": 0, "index": 1},
                {"name": "USB Mic B", "max_input_channels": 1, "hostapi": 0, "index": 2},
                {"name": "Speakers", "max_input_channels": 0, "hostapi": 0, "index": 3},
                {"name": "Mic A", "max_input_channels": 1, "hostapi": 1, "index": 4},  # WASAPI duplicate
            ]
            if query is None:
                return devs
            return next(d for d in devs if f"{d['name']}, MME" == query)

        @staticmethod
        def query_hostapis():
            return [{"name": "MME"}, {"name": "Windows WASAPI"}]

    devices = ob.list_input_devices(FakeSD)
    assert [d.name for d in devices] == ["System default (Mic A)", "Mic A", "USB Mic B"]
    assert [d.config_value for d in devices] == [None, "Mic A, MME", "USB Mic B, MME"]


# --- full wizard: save / merge / cancel ------------------------------------------------------------


def test_wizard_saves_only_chosen_settings_and_never_touches_config_yaml(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    before = _sha(paths.default_config_path)
    cfg = load_config(paths=paths)
    out: list[str] = []
    spoken: list[tuple[str, bool]] = []
    # title, mic number, accept mic, heard it, ack=chime, skip spotify, save
    script = _Script(["Captain", "2", "", "y", "2", "", ""])
    rc = ob.run_setup_wizard(cfg, paths, **_wizard_kwargs(script, out, spoken))
    assert rc == 0, out
    saved = yaml.safe_load(paths.user_config_path.read_text(encoding="utf-8"))
    assert saved == {
        "setup_completed": True,
        "assistant": {"user_title": "Captain"},
        "audio": {"input_device": "USB Mic B, MME"},
        "wake_word": {"wake_ack": "chime"},
    }
    assert paths.user_config_path.read_text(encoding="utf-8").startswith("# Jarvice personal settings")
    assert _sha(paths.default_config_path) == before
    assert spoken == [("Hello Captain. Jarvice is ready.", False)]
    assert any("Peak level: 0.300" in line and "ok" in line for line in out)
    reloaded = load_config(paths=paths)
    assert reloaded.assistant.user_title == "Captain"
    assert reloaded.audio.input_device == "USB Mic B, MME"
    assert reloaded.wake_word.wake_ack == "chime"
    assert reloaded.music.provider_order == load_config(paths=paths, use_user_config=False).music.provider_order


def test_wizard_defaults_and_spotify_client_id(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    cfg = load_config(paths=paths)
    out: list[str] = []
    spoken: list[tuple[str, bool]] = []
    cid = "0123456789abcdef0123456789ABCDEF"
    # defaults everywhere, a silent mic (warning) accepted, replay with offline voice, bad id then good id
    script = _Script(["", "", "", "r", "", "", "not-an-id", cid, ""])
    rc = ob.run_setup_wizard(cfg, paths, **_wizard_kwargs(script, out, spoken,
                                                          record_fn=lambda *_: np.zeros(48000, dtype=np.float32)))
    assert rc == 0, out
    saved = yaml.safe_load(paths.user_config_path.read_text(encoding="utf-8"))
    assert saved["assistant"] == {"user_title": cfg.assistant.user_title}
    assert saved["audio"] == {"input_device": None}
    assert saved["wake_word"] == {"wake_ack": "speech"}
    assert saved["music_spotify_client_id"] == cid.lower()
    assert saved["music_provider_order"] == ["spotify_api", "spotify_uri", "youtube"]
    assert any("WARNING: the microphone looks silent" in line for line in out)
    assert spoken[-1][1] is True  # replayed with the offline voice
    assert any("--spotify-login" in line for line in out)
    assert load_config(paths=paths).music.provider_order[0] == "spotify_api"


def test_clipping_mic_retry_then_pick_another(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    calls: list = []

    def rec(dev, seconds, sr):
        calls.append(dev)
        return np.ones(int(seconds * sr), dtype=np.float32) if dev == "Mic A, MME" else _healthy(dev, seconds, sr)

    out: list[str] = []
    script = _Script(["", "1", "r", "2", "", "", "", "", ""])
    rc = ob.run_setup_wizard(load_config(paths=paths), paths, **_wizard_kwargs(script, out, [], record_fn=rec))
    assert rc == 0
    assert calls == ["Mic A, MME", "Mic A, MME", "USB Mic B, MME"]
    assert sum("clipping" in line and "WARNING" in line for line in out) == 2
    assert yaml.safe_load(paths.user_config_path.read_text(encoding="utf-8"))["audio"]["input_device"] == "USB Mic B, MME"


@pytest.mark.parametrize("answers", [
    ["Captain", KeyboardInterrupt()],          # Ctrl+C at the mic prompt
    ["Captain", "", "", EOFError()],           # input closed at the speaker prompt
    ["Captain", "", "", "", "", "", "cancel"],  # explicit cancel at the summary
])
def test_cancel_writes_nothing(tmp_path: Path, answers: list) -> None:
    paths = _paths(tmp_path)
    out: list[str] = []
    rc = ob.run_setup_wizard(load_config(paths=paths), paths, **_wizard_kwargs(_Script(answers), out, []))
    assert rc == 1
    assert not paths.user_config_path.exists()
    assert not list(paths.data_dir.glob("user_config*"))
    assert any("nothing was saved" in line for line in out)


def test_ctrl_c_during_mic_recording_cancels(tmp_path: Path) -> None:
    paths = _paths(tmp_path)

    def rec(*_):
        raise KeyboardInterrupt

    rc = ob.run_setup_wizard(load_config(paths=paths), paths,
                             **_wizard_kwargs(_Script(["", ""]), [], [], record_fn=rec))
    assert rc == 1 and not paths.user_config_path.exists()


def test_rerun_merges_into_existing_user_config(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.user_config_path.write_text(
        "assistant:\n  user_title: boss!\nmusic_aliases:\n  beliver: Believer Imagine Dragons\n"
        "song_stt_enabled: true\nwake_word:\n  wake_ack: chime+speech\n",
        encoding="utf-8",
    )
    cfg = load_config(paths=paths)
    out: list[str] = []
    script = _Script(["", "", "", "", "1", "", ""])  # keep title "boss!", choose speech ack
    assert ob.run_setup_wizard(cfg, paths, **_wizard_kwargs(script, out, [])) == 0
    saved = yaml.safe_load(paths.user_config_path.read_text(encoding="utf-8"))
    assert saved["assistant"]["user_title"] == "boss!"
    assert saved["music_aliases"] == {"beliver": "Believer Imagine Dragons"}
    assert saved["song_stt_enabled"] is True
    assert saved["wake_word"]["wake_ack"] == "speech"
    assert saved["setup_completed"] is True
    assert "boss!" in script.prompts[0]  # current title offered as the default


def test_clean_title() -> None:
    assert ob.clean_title("  Tony   Stark ", "boss") == "Tony Stark"
    assert ob.clean_title("", "boss") == "boss"
    assert ob.clean_title("boss!", "boss") == "boss!"
    assert ob.clean_title("{title}", "boss") is None
    assert ob.clean_title("x" * 40, "boss") is None
    assert ob.clean_title("!!!", "boss") is None


# --- main() wiring: --setup re-run and automatic first run -----------------------------------------


class _FakeTTS:
    spoken: list[str] = []

    def __init__(self, *_a, **_k) -> None:
        pass

    def speak(self, text, force_offline=False, **_k):
        _FakeTTS.spoken.append(text)
        return type("R", (), {"backend": "fake", "synth_s": 0.0, "total_s": 0.0})()

    def __getattr__(self, _name):
        return lambda *a, **k: None


def _fake_hardware(monkeypatch) -> None:
    monkeypatch.setattr(main_mod, "TTSEngine", _FakeTTS)
    monkeypatch.setattr(ob, "list_input_devices", lambda *a, **k: DEVICES)
    monkeypatch.setattr(ob, "record_mic_test", _healthy)


def test_setup_flag_reruns_wizard_and_exits(tmp_path: Path, monkeypatch) -> None:
    _fake_hardware(monkeypatch)
    data = tmp_path / "ud"
    data.mkdir()
    (data / "user_config.yaml").write_text("assistant:\n  user_title: boss\nsetup_completed: true\n", encoding="utf-8")
    monkeypatch.setattr("builtins.input", _Script(["Major", "", "", "", "2", "", ""]))
    voice_called = []
    monkeypatch.setattr(main_mod, "run_voice_loop", lambda *a, **k: voice_called.append(1) or 0)
    assert main_mod.main(["--data-dir", str(data), "--setup"]) == 0
    saved = yaml.safe_load((data / "user_config.yaml").read_text(encoding="utf-8"))
    assert saved["assistant"]["user_title"] == "Major" and saved["wake_word"]["wake_ack"] == "chime"
    assert not voice_called  # --setup exits after saving


def test_first_voice_start_runs_wizard_then_uses_saved_settings(tmp_path: Path, monkeypatch) -> None:
    _fake_hardware(monkeypatch)
    monkeypatch.setattr(main_mod.AppManager, "refresh_index_async", lambda self: None)
    monkeypatch.setattr("builtins.input", _Script(["Chief", "", "", "", "2", "", ""]))
    monkeypatch.setattr(ob.sys, "stdin", type("TTY", (), {"isatty": staticmethod(lambda: True)})())
    seen = {}

    def fake_voice(cfg, tts, router, **_k):
        seen["title"] = cfg.assistant.user_title
        seen["ack"] = cfg.wake_word.wake_ack
        return 0

    monkeypatch.setattr(main_mod, "run_voice_loop", fake_voice)
    data = tmp_path / "fresh"
    assert main_mod.main(["--data-dir", str(data)]) == 0
    assert seen == {"title": "Chief", "ack": "chime"}
    assert (data / "user_config.yaml").is_file()

    # second start: file exists -> no wizard (input would raise EOF if it were asked anything)
    monkeypatch.setattr("builtins.input", _Script([]))
    monkeypatch.setattr(main_mod, "run_setup_wizard", lambda *a, **k: pytest.fail("wizard re-opened"))
    assert main_mod.main(["--data-dir", str(data)]) == 0


def test_first_run_cancel_exits_without_starting_voice(tmp_path: Path, monkeypatch) -> None:
    _fake_hardware(monkeypatch)
    monkeypatch.setattr(main_mod.AppManager, "refresh_index_async", lambda self: None)
    monkeypatch.setattr("builtins.input", _Script(["Chief", KeyboardInterrupt()]))
    monkeypatch.setattr(ob.sys, "stdin", type("TTY", (), {"isatty": staticmethod(lambda: True)})())
    monkeypatch.setattr(main_mod, "run_voice_loop", lambda *a, **k: pytest.fail("voice loop started"))
    data = tmp_path / "fresh"
    assert main_mod.main(["--data-dir", str(data)]) == 1
    assert not (data / "user_config.yaml").exists()


def test_no_setup_and_text_never_open_wizard(tmp_path: Path, monkeypatch) -> None:
    _fake_hardware(monkeypatch)
    monkeypatch.setattr(main_mod.AppManager, "refresh_index_async", lambda self: None)
    monkeypatch.setattr(ob.sys, "stdin", type("TTY", (), {"isatty": staticmethod(lambda: True)})())
    monkeypatch.setattr(main_mod, "run_setup_wizard", lambda *a, **k: pytest.fail("wizard opened"))
    monkeypatch.setattr(main_mod, "run_voice_loop", lambda *a, **k: 0)
    monkeypatch.setattr(main_mod, "run_text_loop", lambda *a, **k: 0)
    assert main_mod.main(["--data-dir", str(tmp_path / "a"), "--no-setup"]) == 0
    assert main_mod.main(["--data-dir", str(tmp_path / "b"), "--text"]) == 0
    assert not (tmp_path / "a" / "user_config.yaml").exists()


# --- installer marker -> %LOCALAPPDATA% ------------------------------------------------------------


def test_installed_marker_forces_localappdata(tmp_path: Path) -> None:
    app = tmp_path / "Programs" / "Jarvice"
    app.mkdir(parents=True)
    exe = app / "Jarvice.exe"
    exe.write_bytes(b"")
    lad = tmp_path / "LocalAppData"
    kw = dict(frozen=True, executable=exe, meipass=app / "_internal", local_appdata_fn=lambda: lad,
              writable_fn=lambda _p: True)
    assert resolve_paths(**kw).data_dir == app / "user_data"  # portable when writable
    (app / INSTALLED_MARKER).write_text("[Jarvice]\n", encoding="utf-8")
    p = resolve_paths(**kw)
    assert p.data_dir == lad / "Jarvice" and "installed" in p.data_dir_source
    assert resolve_paths(**kw, data_dir_override=tmp_path / "x").data_dir == (tmp_path / "x").resolve()
    src = resolve_paths(frozen=False)  # source runs ignore the marker entirely
    assert src.data_dir == PROJECT_ROOT / "data"


# --- --check-models real inference ------------------------------------------------------------------


def test_synthetic_audio_is_deterministic_and_speechlike() -> None:
    from jarvice import inference_check as ic

    a, b = ic.synthetic_speechlike_audio(), ic.synthetic_speechlike_audio()
    assert a.dtype == np.float32 and a.size == 48000 and np.array_equal(a, b)
    assert abs(float(np.abs(a).max()) - 0.5) < 1e-6
    assert float(np.abs(a[:3000]).max()) < 0.02  # quiet lead-in before the first "syllable"
    assert ic.resample_linear(np.ones(22050, dtype=np.float32), 22050).size == 16000


def test_onnx_session_recorder_restores_class() -> None:
    import onnxruntime

    from jarvice.inference_check import OnnxSessionRecorder

    original = onnxruntime.InferenceSession
    with OnnxSessionRecorder() as rec:
        assert onnxruntime.InferenceSession is not original
    assert onnxruntime.InferenceSession is original and rec.paths == []


def test_check_models_runs_real_forward_passes(tmp_path: Path, capsys) -> None:
    models = PROJECT_ROOT / "models"
    needed = [models / "faster-whisper-base.en" / "model.bin", models / "openwakeword" / "melspectrogram.onnx",
              models / "silero_vad" / "silero_vad_v6.onnx"]
    if not all(p.is_file() for p in needed):
        pytest.skip("run scripts\\fetch_models.py to populate models\\")
    import faster_whisper.vad as fw_vad

    original = fw_vad.get_assets_path
    paths = AppPaths(app_dir=PROJECT_ROOT, resource_dir=PROJECT_ROOT, data_dir=tmp_path, logs_dir=tmp_path / "logs",
                     models_dir=models, default_config_path=PROJECT_ROOT / "config.yaml")
    try:
        rc = main_mod.run_model_check(JarviceConfig(), paths, speech_probe=False)
    finally:
        fw_vad.get_assets_path = original
        fw_vad.get_vad_model.cache_clear()
    out = capsys.readouterr().out
    assert rc == 0, out
    for needle in ("infer openwakeword predict: PASS", "embedding_updated=True", "infer silero_vad forward: PASS",
                   "infer whisper transcribe (cpu): PASS", "duration=3.00s", "onnx sessions: 4 created, 4 from model dirs",
                   "site-packages data reads: 0", "network attempts: 0", "RESULT: OK"):
        assert needle in out, (needle, out)


# --- distribution helpers ---------------------------------------------------------------------------


def _load_build_lite():
    spec = importlib.util.spec_from_file_location("build_lite_under_test", PROJECT_ROOT / "scripts" / "build_lite.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_zip_scan_rejects_personal_files_and_marker(tmp_path: Path) -> None:
    bl = _load_build_lite()
    assert bl.app_version() == main_mod.__version__
    assert bl.zip_path("0.1.0").name == "Jarvice-Lite-v0.1.0-win64.zip"
    app = tmp_path / "Jarvice"
    (app / "models").mkdir(parents=True)
    (app / "Jarvice.exe").write_bytes(b"MZ")
    (app / "models" / "m.onnx").write_bytes(b"x")
    good = tmp_path / "good.zip"
    bl.make_zip(app, good)
    assert bl.scan_zip(good) == []
    with zipfile.ZipFile(good) as zf:
        assert sorted(zf.namelist()) == ["Jarvice/Jarvice.exe", "Jarvice/models/m.onnx"]
    for bad_name in ("user_data/user_config.yaml", INSTALLED_MARKER, "_internal/cudnn64_9.dll", "music.db"):
        bad = tmp_path / "bad.zip"
        with zipfile.ZipFile(bad, "w") as zf:
            zf.writestr(f"Jarvice/{bad_name}", b"x")
        assert bl.scan_zip(bad), bad_name


def test_readme_and_installer_script_contents() -> None:
    readme = (PROJECT_ROOT / "packaging" / "README_LITE.txt").read_text(encoding="utf-8")
    for needle in ("Ctrl+Alt+J", "Hey Jarvis", "--setup", "--reset-user-data", "SmartScreen", "PRIVACY", "{version}"):
        assert needle in readme
    assert "boss!" not in readme and str(Path.home()) not in readme
    iss = (PROJECT_ROOT / "packaging" / "jarvice_lite.iss").read_text(encoding="utf-8")
    for needle in ("PrivilegesRequired=lowest", r"DefaultDirName={localappdata}\Programs\Jarvice", "desktopicon",
                   INSTALLED_MARKER, r"{localappdata}\Jarvice", "MB_YESNO", "usPostUninstall"):
        assert needle in iss, needle
    assert "boss!" not in iss


def test_build_lock_blocks_concurrent_build_and_reclaims_stale(tmp_path: Path) -> None:
    import os

    bl = _load_build_lite()
    lock = tmp_path / ".build_lite.lock"
    assert bl.acquire_build_lock(lock) is None and lock.read_text().strip() == str(os.getpid())
    lock.write_text(f"{os.getppid()}\n", encoding="utf-8")  # a live process that is not us holds it
    msg = bl.acquire_build_lock(lock)
    assert msg is not None and "another build_lite.py is running" in msg
    lock.write_text("999999\n", encoding="utf-8")  # crashed build: PID gone -> reclaimed
    assert bl.acquire_build_lock(lock) is None
    bl.release_build_lock(lock)
    assert not lock.exists()
