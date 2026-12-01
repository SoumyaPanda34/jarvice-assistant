"""Phase 7 tests: single instance, tray model + Win32 icon, background mode, autostart (fake registry only),
game mode state machine + voice-loop wiring, pause/resume intents, config parity, spoken featured artist."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import jarvice.main as main_mod
import jarvice.onboarding as ob
from jarvice.audio.wakeword import WakeEvent
from jarvice.brain.registry import ToolRegistry, ToolSpec
from jarvice.brain.session import SessionOutcome
from jarvice.config import PROJECT_ROOT, load_config
from jarvice.system import autostart as au
from jarvice.system import single_instance as si
from jarvice.system import tray as tr
from jarvice.system.background import FatalNotifier, RotatingConsoleWriter, install_background_stdio
from jarvice.system.gamemode import GameModeDetector, QUNS_RUNNING_D3D_FULL_SCREEN
from jarvice.system.runtime import ListeningControl, hotkey_label
from jarvice.tools.media import format_spoken_music_desc

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "test_config.yaml"


# --------------------------------------------------------------------------- 1. single instance


class _FakeMutex:
    def __init__(self, existing: set[str]) -> None:
        self.existing = existing
        self.closed: list[int] = []

    def create(self, name: str) -> tuple[int, bool]:
        existed = name in self.existing
        self.existing.add(name)
        return 7, existed

    def close(self, handle: int) -> None:
        self.closed.append(handle)


def test_single_instance_first_owns_second_detects() -> None:
    be = _FakeMutex(set())
    first = si.SingleInstance("abc", backend=be)
    assert first.acquire() is True
    second = si.SingleInstance("abc", backend=be)
    assert second.acquire() is False
    assert si.is_instance_running("abc", backend=be) is True
    assert si.mutex_name("abc") == "Local\\JarviceSingleInstance_abc"


def test_instance_key_differs_per_data_dir(tmp_path: Path) -> None:
    assert si.instance_key(tmp_path / "a") != si.instance_key(tmp_path / "b")
    assert si.instance_key(tmp_path / "a") == si.instance_key(tmp_path / "a")


def test_second_voice_start_signals_and_exits_zero(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "ud"
    data.mkdir()
    (data / "user_config.yaml").write_text("setup_completed: true\n", encoding="utf-8")
    monkeypatch.setattr(main_mod, "TTSEngine", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(si, "_default_backend", lambda: _FakeMutex({si.mutex_name(si.instance_key(data))}))
    signalled = []
    monkeypatch.setattr(si, "signal_running_instance", lambda key: signalled.append(key) or True)
    monkeypatch.setattr(main_mod, "run_voice_loop", lambda *a, **k: pytest.fail("second instance started the loop"))
    assert main_mod.main(["--data-dir", str(data), "--no-setup"]) == 0
    assert signalled == [si.instance_key(data)]


def test_one_shot_modes_not_blocked_and_reset_refuses_while_running(tmp_path: Path, monkeypatch, capsys) -> None:
    data = tmp_path / "ud"
    monkeypatch.setattr(si, "_default_backend", lambda: _FakeMutex({si.mutex_name(si.instance_key(data))}))
    assert main_mod.main(["--data-dir", str(data), "--show-data-dir"]) == 0
    assert main_mod.main(["--data-dir", str(data), "--reset-user-data"]) == 1
    assert "Close Jarvice first" in capsys.readouterr().out


# --------------------------------------------------------------------------- 2. tray model


def test_tray_menu_model_checks_and_commands() -> None:
    st = tr.TrayState(state="idle", game_auto=True, autostart=False, overlay_on=True)
    items = tr.build_menu(st)
    labels = [i.label for i in items if not i.separator]
    assert labels[0].startswith("Jarvice: idle") and not items[0].enabled
    assert "Pause listening" in labels and "Resume listening" not in labels
    assert labels[-1] == "Quit Jarvice"
    by_label = {i.label: i for i in items if not i.separator}
    assert by_label["Game mode: Auto"].checked and not by_label["Start with Windows"].checked
    assert by_label["Show overlay"].checked
    assert tr.command_for_id(items, by_label["Quit Jarvice"].item_id) == tr.CMD_QUIT
    assert tr.command_for_id(items, items[0].item_id) == ""  # disabled status line does nothing
    paused = tr.build_menu(tr.TrayState(state="paused", user_paused=True, autostart=True, autostart_stale=True))
    pl = [i.label for i in paused if not i.separator]
    assert "Resume listening" in pl and any("old location" in x for x in pl)


def test_tray_menu_actions_enqueue_commands() -> None:
    control = ListeningControl()
    ev = control.new_wait_event()
    for cmd in (tr.CMD_PAUSE, tr.CMD_TOGGLE_GAME_AUTO, tr.CMD_WAKE):
        control.submit(cmd)
    assert ev.is_set()
    assert [c for c, _ in control.drain()] == [tr.CMD_PAUSE, tr.CMD_TOGGLE_GAME_AUTO, tr.CMD_WAKE]
    control.submit(tr.CMD_QUIT)
    assert control.quit_requested.is_set()
    assert control.new_wait_event().is_set()  # queued command pre-sets the next wait


def test_tray_icon_colors_and_tooltips() -> None:
    assert tr.icon_color("idle") == (0x3D, 0xDC, 0x97)
    assert tr.icon_color("listening") == (0x5A, 0x8C, 0xFF)
    assert tr.icon_color("game") == (0xFF, 0xB3, 0x47)
    assert tr.icon_color("error")[0] == 0xFF
    assert tr.tooltip_text(tr.TrayState("idle")) == 'Jarvice: idle (say "Hey Jarvis" or Ctrl+Alt+J)'
    assert tr.tooltip_text(tr.TrayState("game", game_exe="cs2.exe")) == "Jarvice: game mode (cs2.exe)"
    assert len(tr.tooltip_text(tr.TrayState("error", error="x" * 300))) <= 127
    img = tr.make_icon_image((1, 2, 3), 24)
    assert img.size == (24, 24) and img.mode == "RGBA"
    assert img.getpixel((12, 12))[:3] == (1, 2, 3) and img.getpixel((0, 0))[3] == 0
    assert hotkey_label("ctrl+alt+j") == "Ctrl+Alt+J"


# --------------------------------------------------------------------------- 3. background mode


def test_background_stdio_none_goes_to_console_log(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    writer = install_background_stdio(tmp_path / "logs")
    try:
        print("hello from background")
        sys.stderr.write("err line\n")
    finally:
        writer.close()
    text = (tmp_path / "logs" / "console.log").read_text(encoding="utf-8")
    assert "hello from background" in text and "err line" in text


def test_console_log_rotates(tmp_path: Path) -> None:
    w = RotatingConsoleWriter(tmp_path / "console.log", max_bytes=2048, backups=3)
    for _ in range(200):
        w.write("x" * 63 + "\n")
    w.close()
    assert (tmp_path / "console.log.1").exists() and (tmp_path / "console.log.3").exists()
    assert not (tmp_path / "console.log.4").exists()


def test_fatal_message_box_shown_once() -> None:
    shown = []
    n = FatalNotifier(box_fn=lambda text, title: shown.append(text))
    assert n("No microphone found.") is True
    assert n("second error") is False
    assert shown == ["No microphone found."] and len(n.messages) == 2


# --------------------------------------------------------------------------- 4. autostart (fake registry)


class _FakeReg:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def get(self, name: str) -> str | None:
        return self.values.get(name)

    def set(self, name: str, value: str) -> None:
        self.values[name] = value

    def delete(self, name: str) -> None:
        self.values.pop(name, None)


def test_autostart_enable_disable_status_with_quoted_paths() -> None:
    exe = Path(r"C:\Users\some one!\Apps\Jarvice\Jarvice.exe")
    expected = au.expected_command(frozen=True, executable=exe)
    assert expected == '"C:\\Users\\some one!\\Apps\\Jarvice\\JarviceTray.exe" --background'
    reg = _FakeReg()
    auto = au.Autostart(backend=reg, expected_fn=lambda: expected)
    assert auto.status().enabled is False and not auto.is_enabled()
    st = auto.enable()
    assert st.enabled and st.points_to_this_install and reg.values["Jarvice"] == expected
    st = auto.disable()
    assert not st.enabled and "Jarvice" not in reg.values


def test_autostart_detects_moved_install() -> None:
    reg = _FakeReg()
    reg.values["Jarvice"] = '"D:\\old place\\JarviceTray.exe" --background'
    auto = au.Autostart(backend=reg, expected_fn=lambda: '"E:\\new\\JarviceTray.exe" --background')
    st = auto.status()
    assert st.enabled and st.stale and "another location" in st.describe()
    assert auto.enable().points_to_this_install


def test_autostart_source_command_uses_pythonw_launcher(tmp_path: Path) -> None:
    cmd = au.expected_command(frozen=False, executable=tmp_path / "v e" / "python.exe", project_root=tmp_path / "proj!")
    assert cmd.startswith(f'"{tmp_path / "v e" / "pythonw.exe"}" ') and cmd.endswith('JarviceTray.pyw" --background')
    assert au.command_target(cmd).endswith("JarviceTray.pyw")


def test_autostart_cli_uses_backend(capsys) -> None:
    reg = _FakeReg()
    auto = au.Autostart(backend=reg, expected_fn=lambda: '"X:\\JarviceTray.exe" --background')
    assert au.run_autostart_cli("status", auto) == 0 and not reg.values
    assert au.run_autostart_cli("on", auto) == 0 and reg.values
    assert au.run_autostart_cli("off", auto) == 0 and not reg.values
    out = capsys.readouterr().out
    assert "Start with Windows: off" in out and "Start with Windows: on" in out


def test_wizard_autostart_default_no_writes_nothing() -> None:
    calls = []
    assert ob.ask_autostart(lambda p: "", lambda s: None, lambda: calls.append(1)) is False
    assert ob.ask_autostart(lambda p: (_ for _ in ()).throw(EOFError()), lambda s: None, lambda: calls.append(1)) is False
    assert ob.ask_autostart(lambda p: "maybe", lambda s: None, lambda: calls.append(1)) is False
    assert calls == []
    assert ob.ask_autostart(lambda p: "y", lambda s: None, lambda: calls.append(1)) is True
    assert calls == [1]


# --------------------------------------------------------------------------- 5. game mode state machine


class _Env:
    def __init__(self) -> None:
        self.fg = "explorer.exe"
        self.quns = 5
        self.turn = False
        self.enabled = True
        self.t = 0.0

    def detector(self, auto_fullscreen: bool = True) -> GameModeDetector:
        return GameModeDetector(
            ["cs2.exe"],
            enabled_fn=lambda: self.enabled,
            auto_fullscreen=auto_fullscreen,
            foreground_fn=lambda: self.fg,
            notification_state_fn=lambda: self.quns,
            turn_active_fn=lambda: self.turn,
            clock_fn=lambda: self.t,
        )


def test_gamemode_debounce_enter_and_exit() -> None:
    env = _Env()
    d = env.detector()
    assert d.poll() is None
    env.fg = "cs2.exe"
    assert d.poll() is None  # 1 hit: debounced
    evt = d.poll()
    assert evt is not None and evt.kind == "enter" and evt.exe == "cs2.exe"
    env.fg = "explorer.exe"
    env.t = 42.0
    assert d.poll() is None
    evt = d.poll()
    assert evt is not None and evt.kind == "exit" and evt.duration_s == pytest.approx(42.0)


def test_gamemode_waits_for_turn_end() -> None:
    env = _Env()
    d = env.detector()
    env.fg = "cs2.exe"
    env.turn = True
    assert d.poll() is None and d.poll() is None and d.poll() is None
    env.turn = False
    assert d.poll().kind == "enter"


def test_gamemode_fullscreen_d3d_only_not_presentation() -> None:
    env = _Env()
    d = env.detector()
    env.quns = 4  # presentation mode
    assert d.poll() is None and d.poll() is None
    env.quns = 2  # busy
    assert d.poll() is None and d.poll() is None
    env.quns = QUNS_RUNNING_D3D_FULL_SCREEN
    d.poll()
    assert d.poll().kind == "enter"
    env2 = _Env()
    d2 = env2.detector(auto_fullscreen=False)
    env2.quns = QUNS_RUNNING_D3D_FULL_SCREEN
    assert d2.poll() is None and d2.poll() is None


def test_gamemode_disabled_never_enters_and_exits_when_disabled() -> None:
    env = _Env()
    env.enabled = False
    d = env.detector()
    env.fg = "cs2.exe"
    assert d.poll() is None and d.poll() is None and d.poll() is None
    env.enabled = True
    d.poll()
    assert d.active is False and d.poll().kind == "enter"
    env.enabled = False
    assert d.poll().kind == "exit"


# --------------------------------------------------------------------------- 5b. voice-loop wiring (all fakes)


class _Rec:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        def _f(*a, **k):
            self.calls.append((name, a))
            return None

        return _f


def test_voice_loop_game_mode_pauses_releases_mic_and_hotkey_turn_returns(monkeypatch, tmp_path: Path) -> None:
    cfg = load_config(FIXTURE)
    cfg.logs_dir = tmp_path / "logs"
    cfg.data_dir = tmp_path / "data"
    cfg.logs_dir.mkdir()
    cfg.data_dir.mkdir()
    control = ListeningControl()
    registry = ToolRegistry(logs_dir=cfg.logs_dir)
    registry.register(ToolSpec(name="pause_listening", description="", handler=control.pause_listening))
    router = SimpleNamespace(registry=registry, llm_brain=None)

    stt = _Rec()
    stt.load = lambda: None
    stt.fallback_used = False
    stt.active_model = stt.active_device = stt.active_compute_type = "x"
    stt.maybe_unload_if_idle = lambda: False
    song = _Rec()
    song.state_label = lambda: "lazy"
    song.maybe_unload_if_idle = lambda: False
    overlay = _Rec()
    turns: list[int] = []
    mic_flags: list[bool] = []

    class _Listener:
        detector = None
        is_paused = False

        def __init__(self, *a, **k) -> None:
            self.log: list[str] = []
            self.step = 0

        def start_hotkey(self) -> bool:
            return True

        def pause(self) -> None:
            self.log.append("pause")

        def resume(self, cooldown_s=None) -> None:
            self.log.append("resume")

        def stop(self) -> None:
            self.log.append("stop")

        def wait_for_wake(self, stop_event=None, enable_mic=True, debug=False, on_level=None):
            mic_flags.append(enable_mic)
            self.step += 1
            if self.step == 1:
                control.submit("game_enter", exe="cs2.exe")
                assert stop_event.is_set()
                return None
            if self.step == 2:
                return WakeEvent(source="hotkey")
            if self.step == 3:
                control.submit("game_exit", duration_s=5.0)
                return None
            control.submit("quit")
            return None

    listener_holder = {}

    def make_listener(*a, **k):
        listener_holder["l"] = _Listener()
        return listener_holder["l"]

    def fake_turn(**kw):
        turns.append(1)
        kw["wake_listener"].resume(cooldown_s=1.5)  # what the real run_wake_turn does
        return SessionOutcome()

    monkeypatch.setattr(main_mod, "WhisperSTT", lambda *a, **k: stt)
    monkeypatch.setattr(main_mod, "build_song_stt", lambda *a, **k: song)
    monkeypatch.setattr(main_mod, "MicRecorder", lambda *a, **k: SimpleNamespace(list_input_devices=lambda: [1]))
    monkeypatch.setattr(main_mod, "WakeListener", make_listener)
    monkeypatch.setattr(
        main_mod, "MediaDucker",
        lambda **k: SimpleNamespace(recover_stale_state=lambda: False, install_signal_handlers=lambda: None, restore=lambda: None),
    )
    monkeypatch.setattr(main_mod, "prepare_wake_detector", lambda *a, **k: (True, ""))
    monkeypatch.setattr(main_mod, "create_overlay", lambda *a, **k: overlay)
    monkeypatch.setattr(main_mod, "build_voice_callbacks", lambda **k: None)
    monkeypatch.setattr(main_mod, "run_wake_turn", fake_turn)
    monkeypatch.setattr(main_mod, "get_build_stamp", lambda *a, **k: "test")
    monkeypatch.setattr(main_mod.time, "sleep", lambda s: None)
    tts = SimpleNamespace(speak=lambda *a, **k: None)

    rc = main_mod.run_voice_loop(cfg, tts, router, force_offline=True)
    assert rc == 0
    assert mic_flags == [True, False, False, True]  # mic released while in game mode, back after exit
    assert turns == [1]  # hotkey in game mode ran one turn
    hib = [c[1][0] for c in stt.calls if c[0] == "on_hibernate_change"]
    assert hib == [True, True, False]  # unload on enter, unload again after the hotkey turn, lazy on exit
    susp = [c[1][0] for c in overlay.calls if c[0] == "set_suspended"]
    assert susp[0] is True and susp[-1] is False
    log = listener_holder["l"].log
    assert log[:1] == ["pause"] and log[-1] == "stop"
    assert control.loop_done.is_set()


# --------------------------------------------------------------------------- 6. voice intents


def test_pause_resume_intents_strict_and_not_llm_reachable() -> None:
    from jarvice.brain.intents import _LLM_FORBIDDEN_INTENTS

    _, _, router = main_mod.build_router(load_config(FIXTURE))
    assert router.match("pause listening").intent == "pause_listening"
    assert router.match("Jarvis, pause listening.").intent == "pause_listening"
    assert router.match("resume listening").intent == "resume_listening"
    assert router.match("stop listening").intent == "end_conversation"  # unchanged farewell
    assert router.match("pause").intent != "pause_listening"
    assert router.match("pause the music").intent != "pause_listening"
    assert router.match("please pause listening to music now").intent != "pause_listening"
    assert {"pause_listening", "resume_listening"} <= _LLM_FORBIDDEN_INTENTS


def test_pause_tool_replies_and_queues() -> None:
    c = ListeningControl()
    res = c.pause_listening()
    assert "paused listening" in res.reply and [x for x, _ in c.drain()] == ["pause"]
    c.user_paused = True
    assert "already paused" in c.pause_listening().reply
    assert c.resume_listening().reply == "Listening again."
    c.user_paused = False
    assert c.resume_listening().reply == "I'm already listening."


# --------------------------------------------------------------------------- 7. Win32 integration


@pytest.mark.skipif(sys.platform != "win32", reason="needs a Windows desktop")
def test_real_tray_icon_create_readd_and_remove() -> None:
    from ctypes import wintypes

    title = f"JarviceTray_test_{time.time_ns()}"
    tray = tr.TrayIcon(lambda c: None, window_title=title, initial=tr.TrayState("idle"))
    assert tray.start(), tray.start_error
    try:
        assert tray.icon_added and tray.hwnd
        u32 = ctypes.WinDLL("user32")
        u32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        u32.FindWindowW.restype = wintypes.HWND
        u32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
        u32.RegisterWindowMessageW.restype = wintypes.UINT
        u32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        assert u32.FindWindowW(si.TRAY_WINDOW_CLASS, title)
        u32.PostMessageW(tray.hwnd, u32.RegisterWindowMessageW("TaskbarCreated"), 0, 0)
        deadline = time.monotonic() + 2.0
        while tray.readd_count == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert tray.readd_count == 1 and tray.icon_added
        tray.update(state="game", game_exe="cs2.exe")
        tray.show_balloon("Jarvice", "test")
    finally:
        tray.stop()
    assert not u32.FindWindowW(si.TRAY_WINDOW_CLASS, title)
    assert not any(t.name == "jarvice-tray" and t.is_alive() for t in threading.enumerate())


# --------------------------------------------------------------------------- 8. config parity


def test_phase7_config_parity() -> None:
    root = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    fix = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    for doc in (root, fix):
        assert doc["tray"] == {"enabled": True, "show_balloon_on_start": False}
        h = doc["hibernate"]
        assert h["enabled"] is True and h["auto_fullscreen"] is True and h["hotkey_in_game"] is True
        assert h["poll_interval_s"] == 2.0 and "cs2.exe" in h["games"]
        assert "autostart" not in doc  # the registry is the source of truth
    cfg = load_config(FIXTURE)
    assert cfg.tray.enabled and not cfg.tray.show_balloon_on_start
    assert cfg.hibernate.enabled and cfg.hibernate.auto_fullscreen and cfg.hibernate.hotkey_in_game
    assert "jarvicetray.exe" in cfg.apps.protected_processes
    args = main_mod.parse_args(["--background", "--no-tray", "--tray-demo", "--autostart", "status"])
    assert args.background and args.no_tray and args.tray_demo == 3.0 and args.autostart == "status"


# --------------------------------------------------------------------------- G. spoken featured artist


@pytest.mark.parametrize(
    ("title", "artist", "requested", "expected"),
    [
        ("Lost in the Fire (feat. The Weeknd)", "Gesaffelstein, The Weeknd", "the weekend", "Lost in the Fire by Gesaffelstein and The Weeknd"),
        ("Lost in the Fire (feat. The Weeknd)", "Gesaffelstein, The Weeknd", None, "Lost in the Fire by Gesaffelstein"),
        ('Tum Hi Ho - From "Aashiqui 2"', "Mithoon, Arijit Singh", None, "Tum Hi Ho by Mithoon, Arijit Singh"),
        ('Tum Hi Ho (From "Aashiqui 2")', "Arijit Singh", "arijit singh", "Tum Hi Ho by Arijit Singh"),
        ("One Of The Girls (with JENNIE, Lily Rose Depp)", "The Weeknd, JENNIE, Lily-Rose Depp", "the weeknd", "One Of The Girls by The Weeknd"),
        ("Lost in the Fire (feat. The Weeknd)", "Gesaffelstein, The Weeknd", "arijit", "Lost in the Fire by Gesaffelstein"),
    ],
)
def test_spoken_title_keeps_requested_featured_artist(title, artist, requested, expected) -> None:
    assert format_spoken_music_desc(title, artist, requested_artist=requested) == expected
