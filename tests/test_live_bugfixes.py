"""Regression tests from the 00:01 live log: theme latency, stale os= telemetry, sleep/installed/switch-to
phrasings, and 'stop ...' while an alarm/timer is ringing."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.session import run_voice_session
from jarvice.config import JarviceConfig
from jarvice.main import build_router, build_voice_callbacks, consume_turn_os_ms
from jarvice.tools.installer import InstallerManager
from jarvice.tools.power import PowerManager
from jarvice.tools.reminders import ReminderEntry, ReminderManager
from jarvice.tools.settings import SettingsManager, _WindowsSettingsBackend
from jarvice.net import ConnectivityTracker
from test_phase4 import _FakeSettingsBackend as FakeSettingsBackend


def _cfg(tmp_path: Path) -> JarviceConfig:
    return JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")


def _session(router, transcripts: list[str | None]) -> list[str]:
    q = list(transcripts)
    stt_q = [t for t in transcripts if t is not None]
    spoken: list[str] = []

    def listen(_t, silence_duration_s=None):
        if not q:
            return None
        nxt = q.pop(0)
        if nxt is None:
            return None
        return CaptureResult(audio=np.ones(800, dtype=np.float32) * 0.1, sample_rate=16000, duration_s=0.05,
                             peak_rms=0.1, vad_stopped_at=1.0, last_speech_at=0.9)

    run_voice_session(
        router=router,
        listen_fn=listen,
        transcribe_fn=lambda _c: STTResult(stt_q.pop(0), "en", 0.05, 0.1),
        speak_fn=lambda m: spoken.append(m) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        post_tts_delay_s=0.0,
        status_fn=lambda _m: None,
    )
    return spoken


# ---------------------------------------------------------------------------
# 1. Theme broadcast off the critical path
# ---------------------------------------------------------------------------


def test_theme_registry_write_is_sync_and_broadcast_runs_in_background(monkeypatch) -> None:
    backend = _WindowsSettingsBackend.__new__(_WindowsSettingsBackend)  # no COM/PowerShell workers needed
    writes: list[bool] = []
    broadcast_started = threading.Event()
    broadcast_done = threading.Event()
    main_thread = threading.current_thread()
    broadcast_threads: list[threading.Thread] = []

    def fake_write(dark: bool) -> str:
        writes.append(dark)
        return "dark" if dark else "light"

    def slow_broadcast() -> None:
        broadcast_threads.append(threading.current_thread())
        broadcast_started.set()
        time.sleep(1.5)  # live: 0.9-2.6 s
        broadcast_done.set()

    monkeypatch.setattr(backend, "_write_theme_registry", fake_write)
    monkeypatch.setattr(backend, "_broadcast_theme_change", slow_broadcast)

    t0 = time.perf_counter()
    assert backend.set_theme(dark=False) == "light"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 20.0, elapsed_ms
    assert writes == [False]
    assert broadcast_started.wait(1.0)
    assert not broadcast_done.is_set()  # reply returned before the broadcast finished
    assert broadcast_threads[0] is not main_thread and broadcast_threads[0].daemon

    # Through SettingsManager: reply + backend_s reflect only the synchronous part.
    mgr = SettingsManager(backend=backend)
    res = mgr.execute("theme", "dark")
    assert res.success and "dark" in res.reply.lower()
    assert mgr.last_timing["backend_s"] < 0.02


def test_theme_readback_mismatch_raises_capability_error(monkeypatch) -> None:
    import jarvice.tools.settings as settings_mod

    class FakeKey:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeWinreg:
        HKEY_CURRENT_USER = 0
        KEY_SET_VALUE = 1
        KEY_QUERY_VALUE = 2
        REG_DWORD = 4
        store: dict[str, int] = {}

        @staticmethod
        def CreateKeyEx(*_a):
            return FakeKey()

        @classmethod
        def SetValueEx(cls, _k, name, _r, _t, val):
            if name == "AppsUseLightTheme":
                cls.store[name] = val
            # SystemUsesLightTheme silently ignored (policy-locked) -> mismatch

        @classmethod
        def QueryValueEx(cls, _k, name):
            return cls.store.get(name, 99), 4

    monkeypatch.setitem(__import__("sys").modules, "winreg", FakeWinreg)
    backend = _WindowsSettingsBackend.__new__(_WindowsSettingsBackend)
    try:
        backend._write_theme_registry(dark=True)
        raised = False
    except settings_mod.SettingsCapabilityError:
        raised = True
    assert raised


# ---------------------------------------------------------------------------
# 2. Stale os= telemetry
# ---------------------------------------------------------------------------


def test_os_timing_resets_on_non_settings_turns(tmp_path: Path, capsys) -> None:
    cfg = _cfg(tmp_path)
    settings = SettingsManager(backend=FakeSettingsBackend())
    reminders = ReminderManager(data_dir=cfg.data_dir, notify_fn=lambda *_a: None, tone_fn=lambda: None)
    _, _, router = build_router(cfg, settings_manager=settings, reminder_manager=reminders)
    callbacks = build_voice_callbacks(cfg, recorder=None, stt=None, tts=None, router=router)
    cap = CaptureResult(audio=np.zeros(10, dtype=np.float32), sample_rate=16000, duration_s=0.1,
                        peak_rms=0.0, vad_stopped_at=1.0, last_speech_at=0.9)
    tts_res = TTSResult("fake", 0.01, 1.2, 0.02)

    def turn(text: str, slow_os_s: float | None = None) -> str:
        reply = router.handle(text).reply
        if slow_os_s is not None:  # emulate the live 2607.7 ms broadcast inside this settings turn
            settings.last_timing["backend_s"] = slow_os_s
        capsys.readouterr()
        callbacks.on_turn(text, reply, cap, tts_res, STTResult(text, "en", 0.1, 0.1))
        return capsys.readouterr().out

    assert "(os=2607.7ms)" in turn("Switch to Light Mode", slow_os_s=2.6077)
    assert "(os=0.0ms)" in turn("set a timer for 30 seconds")  # live log showed os=2607.7ms here
    assert "(os=0.0ms)" in turn("Lay self away")  # unmatched turn
    assert "(os=" in turn("set volume to 40")  # real settings turns still report their own OS time

    # Turn-start reset: a settings timing nobody consumed never leaks into the next mic turn.
    settings.execute("theme", "dark")
    assert settings.last_timing.get("backend_s") is not None
    callbacks_with_stt = build_voice_callbacks(
        cfg, recorder=None, stt=type("S", (), {"transcribe": lambda self, a, sr: STTResult("hi", "en", 0.0, 0.0)})(),
        tts=None, router=router,
    )
    callbacks_with_stt.transcribe(cap)
    assert consume_turn_os_ms(router) == 0.0
    reminders.stop()


# ---------------------------------------------------------------------------
# 3-4. Sleep "mode", "installed <app>", "switch to light model"
# ---------------------------------------------------------------------------


def test_put_the_laptop_to_sleep_mode_asks_strict_confirmation(tmp_path: Path) -> None:
    calls: list[tuple] = []
    power = PowerManager(cfg=_cfg(tmp_path).power, sleep_fn=lambda *a: calls.append(a))
    _, _, router = build_router(_cfg(tmp_path), power_manager=power)
    for phrase in ("put the laptop to sleep mode", "put the laptop to sleep", "put pc into sleep mode",
                   "put the computer in sleep", "sleep mode", "sleep"):
        assert router.match(phrase).intent == "power_action", phrase
        assert router.match(phrase).args == {"action": "sleep"}
    assert router.match("go to sleep").intent == "end_conversation"  # farewell unchanged
    assert router.match("put the laptop to sleep mode please now").intent != "power_action"  # still strict

    spoken = _session(router, ["put the laptop to sleep mode", "yeah", None])
    assert spoken == ["Put the laptop to sleep, boss? Say yes to confirm", "Cancelled."]
    spoken_yes = _session(router, ["put the laptop to sleep mode", "yes", None])
    assert spoken_yes[1] == "Dry run: I would put the laptop to sleep."  # boss already said once
    assert calls == []  # dry_run: true -> never suspended


def test_installed_vlc_still_requires_explicit_yes(tmp_path: Path) -> None:
    installs: list[str] = []
    installer = InstallerManager(
        search_fn=lambda q: (
            0,
            "Name             Id           Version Source\n"
            "---------------------------------------------\n"
            "VLC media player VideoLAN.VLC 3.0.24  winget\n",
            "",
        ),
        install_fn=lambda pkg: installs.append(pkg) or (0, "ok", ""),
        network=ConnectivityTracker(probe_fn=lambda: True),
        async_install=False,
    )
    _, _, router = build_router(_cfg(tmp_path), installer_manager=installer)
    m = router.match("installed VLC")
    assert m.intent == "install_app" and m.args == {"name": "VLC"}
    spoken = _session(router, ["installed VLC", "sure", None])
    assert "Say yes" in spoken[0] or "yes" in spoken[0].lower()
    assert installs == []
    _session(router, ["installed VLC", "yes", None])
    assert installs == ["VideoLAN.VLC"]


def test_switch_to_light_model_asks_did_you_mean_light_theme(tmp_path: Path) -> None:
    backend = FakeSettingsBackend()
    _, _, router = build_router(_cfg(tmp_path), settings_manager=SettingsManager(backend=backend))
    spoken = _session(router, ["switch to light model", "yes", None])
    assert spoken[0] == "Did you mean light theme, boss?"
    assert backend.theme == "light"
    assert router.match("switch to light mode").intent == "set_setting"  # exact phrase unchanged
    assert router.match("switch to chrome").intent == "unknown"  # no false fuzzy hit
    spoken_no = _session(router, ["switch to dark model", "no", None])
    assert spoken_no == ["Did you mean dark theme, boss?", "No problem."]
    assert backend.theme == "light"


# ---------------------------------------------------------------------------
# 5. "stop ..." while a timer/alarm is ringing
# ---------------------------------------------------------------------------


def _ringing_router(tmp_path: Path):
    rem = ReminderManager(data_dir=_cfg(tmp_path).data_dir, notify_fn=lambda *_a: None, tone_fn=lambda: None, ring_max_s=30.0)
    _, _, router = build_router(_cfg(tmp_path), reminder_manager=rem)
    now = time.time()
    rem._start_ring_loop(ReminderEntry(1, "timer", "20 second", now, "fired", now))
    assert rem.is_ringing()
    return rem, router


def test_stop_with_trailing_mic_pickup_dismisses_ringing_timer(tmp_path: Path) -> None:
    rem, router = _ringing_router(tmp_path)
    try:
        spoken = _session(router, ["stop in solo P.A.T.", None])
        assert spoken == ["Alarm stopped, boss!"]
        assert not rem.is_ringing()
    finally:
        rem.stop_ringing()


def test_stop_variants_while_ringing_and_not_when_idle(tmp_path: Path) -> None:
    rem, router = _ringing_router(tmp_path)
    try:
        for phrase in ("stop", "Stop.", "stop alarm", "stop the timer", "stop the music", "stop listening", "dismiss it"):
            assert router.match(phrase).intent == "stop_alarm", phrase
        assert router.match("snooze 5 minutes").intent == "snooze_alarm"  # snooze still works
    finally:
        rem.stop_ringing()
    assert not rem.is_ringing()
    assert router.match("stop in solo P.A.T.").intent != "stop_alarm"
    assert router.match("stop the music").intent == "media_control"  # normal behaviour when idle
