"""Phase 4 verification tests via run_voice_session, real IntentRouter & real ToolRegistry."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from jarvice.audio.capture import CaptureResult
from jarvice.audio.ducking import MediaDucker
from jarvice.audio.stt import SongSTT, STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.session import run_voice_session
from jarvice.config import JarviceConfig, SongSTTConfig
from jarvice.main import build_router, get_build_stamp
from jarvice.net import ConnectivityTracker
from jarvice.tools.installer import InstallerManager
from jarvice.tools.power import PowerManager
from jarvice.tools.reminders import ReminderManager, parse_reminder_time
from jarvice.tools.settings import SettingsCapabilityError, SettingsManager


class _FakeSettingsBackend:
    """Deterministic fake OS layer for testing SettingsManager through real router + registry."""

    def __init__(self) -> None:
        self.volume = 25
        self.muted = False
        self.brightness = 80
        self.theme = "dark"
        self.wifi = "on"
        self.bluetooth = "on"
        self.airplane = "off"
        self.hotspot = "off"
        self.battery_saver = "off"
        self.external_monitor = False
        self.airplane_needs_admin = False

    def get_master_volume(self) -> tuple[int, bool]:
        return self.volume, self.muted

    def set_master_volume(self, percent: int) -> tuple[int, bool]:
        self.volume = max(0, min(100, percent))
        return self.volume, self.muted

    def set_master_mute(self, muted: bool) -> tuple[int, bool]:
        self.muted = muted
        return self.volume, self.muted

    def get_brightness(self) -> int:
        if self.external_monitor:
            raise SettingsCapabilityError("Brightness control isn't supported on this display.")
        return self.brightness

    def set_brightness(self, percent: int) -> int:
        if self.external_monitor:
            raise SettingsCapabilityError("Brightness control isn't supported on this display.")
        self.brightness = max(0, min(100, percent))
        return self.brightness

    def set_theme(self, dark: bool) -> str:
        self.theme = "dark" if dark else "light"
        return self.theme

    def set_wifi(self, enabled: bool) -> str:
        self.wifi = "on" if enabled else "off"
        return self.wifi

    def set_bluetooth(self, enabled: bool) -> str:
        self.bluetooth = "on" if enabled else "off"
        return self.bluetooth

    def set_airplane_mode(self, enabled: bool) -> str:
        if self.airplane_needs_admin:
            raise SettingsCapabilityError("Airplane mode requires administrator rights on Windows.")
        self.airplane = "on" if enabled else "off"
        return self.airplane

    def set_hotspot(self, enabled: bool) -> str:
        self.hotspot = "on" if enabled else "off"
        return self.hotspot

    def set_battery_saver(self, enabled: bool) -> str:
        self.battery_saver = "on" if enabled else "off"
        return self.battery_saver


class _FakeDuckBackend:
    def __init__(self, initial_vol: float = 0.80) -> None:
        self.spotify_vol = initial_vol
        self.duck_calls = 0
        self.restore_calls = 0

    def duck_active_sessions(self, target_level: float) -> dict[str, float]:
        self.duck_calls += 1
        if self.spotify_vol <= target_level:
            return {}
        prev = self.spotify_vol
        self.spotify_vol = target_level
        return {"spotify.exe:9001:0": prev}

    def restore_sessions(self, saved_levels: dict[str, float]) -> int:
        self.restore_calls += 1
        for lvl in saved_levels.values():
            self.spotify_vol = lvl
        return len(saved_levels)


def _make_capture() -> CaptureResult:
    return CaptureResult(
        audio=np.zeros(1600, dtype=np.float32),
        sample_rate=16000,
        duration_s=0.1,
        peak_rms=0.05,
        vad_stopped_at=10.0,
        last_speech_at=9.2,
    )


def _make_tts() -> TTSResult:
    return TTSResult(backend="pyttsx3", synth_s=0.05, playback_started_at=10.2, total_s=0.2)


def _run_turns(router, transcripts: list[str | None], on_turn_end=None) -> list[str]:
    caps = iter([None if t is None else _make_capture() for t in transcripts])
    words = iter([t for t in transcripts if t is not None])
    spoken: list[str] = []

    def _listen(_t, **_k):
        try:
            return next(caps)
        except StopIteration:
            return None

    run_voice_session(
        router=router,
        listen_fn=_listen,
        transcribe_fn=lambda _c: STTResult(text=next(words), language="en", elapsed_s=0.05, audio_duration_s=0.2),
        speak_fn=lambda r: spoken.append(r) or _make_tts(),
        sleep_fn=lambda _d: None,
        status_fn=lambda _s: None,
        conversation_max_turns=25,
        on_turn_end=on_turn_end,
    )
    return spoken


def _build_phase4_env(tmp_path: Path, *, offline: bool = False, dry_run: bool = True):
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.power.dry_run = dry_run
    s_backend = _FakeSettingsBackend()
    settings_mgr = SettingsManager(backend=s_backend)

    toasts: list[tuple[str, str]] = []
    spoken_bg: list[str] = []
    tone_ticks: list[int] = []
    reminder_mgr = ReminderManager(
        data_dir=cfg.data_dir,
        notify_fn=lambda t, b: toasts.append((t, b)),
        speak_fn=spoken_bg.append,
        tone_fn=lambda: tone_ticks.append(1),
        ring_max_s=1.0,
    )

    tracker = ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: not offline)
    if offline:
        tracker.mark_network_offline("offline test")

    install_calls: list[str] = []

    def _fake_search(q: str):
        out = (
            "Name             Id           Version Source\n"
            "---------------------------------------------\n"
            "VLC media player VideoLAN.VLC 3.0.24  winget\n"
        )
        return 0, out, ""

    def _fake_install(pkg_id: str):
        install_calls.append(pkg_id)
        return 0, "Successfully installed", ""

    installer_mgr = InstallerManager(
        search_fn=_fake_search,
        install_fn=_fake_install,
        network=tracker,
        on_complete=spoken_bg.append,
        async_install=True,
    )

    cmds: list[list[str]] = []
    sleep_calls: list[tuple[int, int, int]] = []
    power_mgr = PowerManager(
        cfg=cfg.power,
        run_cmd_fn=lambda cmd, **_kw: cmds.append(list(cmd)),
        lock_fn=lambda: None,
        sleep_fn=lambda a, b, c: sleep_calls.append((a, b, c)),
    )

    _, _, router = build_router(
        cfg,
        power_manager=power_mgr,
        settings_manager=settings_mgr,
        reminder_manager=reminder_mgr,
        installer_manager=installer_mgr,
    )
    return cfg, router, s_backend, reminder_mgr, toasts, spoken_bg, tone_ticks, install_calls, cmds, sleep_calls


def test_settings_theme_volume_mute_brightness_and_radio_confirmations_via_session(tmp_path: Path) -> None:
    _, router, backend, rem, *_ = _build_phase4_env(tmp_path)
    try:
        spoken = _run_turns(
            router,
            [
                "turn off the dark theme",
                "turn on dark mode",
                "volume up",
                "set the volume to 30",
                "mute",
                "brightness down",
                None,
            ],
        )
        assert spoken == [
            "Switched to light theme, boss!",
            "Switched to dark theme.",
            "Volume is at 35 percent.",
            "Volume is at 30 percent.",
            "Muted.",
            "Brightness is at 70 percent.",
        ]
        assert backend.theme == "dark"
        assert backend.volume == 30 and backend.muted is True
        assert backend.brightness == 70

        # Wi-Fi off -> "no" cancels -> "yes" executes; Airplane on -> confirm
        router.context.reset_conversation()
        wifi_no = _run_turns(router, ["turn off the wifi", "no"])
        assert wifi_no == ["Turn off Wi-Fi, boss? Say yes to confirm", "Cancelled."]
        assert backend.wifi == "on"

        router.context.reset_conversation()
        wifi_yes = _run_turns(router, ["turn off the wifi", "yes", None])
        assert wifi_yes == ["Turn off Wi-Fi, boss? Say yes to confirm", "Wi-Fi is off."]
        assert backend.wifi == "off"

        router.context.reset_conversation()
        air_yes = _run_turns(router, ["turn on airplane mode", "yes", None])
        assert air_yes == ["Turn on airplane mode, boss? Say yes to confirm", "Airplane mode is on."]
        assert backend.airplane == "on"

        # Verify external monitor graceful message
        backend.external_monitor = True
        router.context.reset_conversation()
        ext = _run_turns(router, ["brightness down", None])
        assert "not supported" in ext[0].lower() or "isn't supported" in ext[0].lower()
    finally:
        rem.stop()


def test_reminders_alarms_timers_idle_fire_and_missed_after_restart(tmp_path: Path) -> None:
    cfg, router, _, rem, toasts, spoken_bg, tone_ticks, *_ = _build_phase4_env(tmp_path)
    try:
        rem.start()
        # Time parser checks across all required expressions
        ref = datetime(2026, 11, 26, 5, 0, 0)
        dt1, s1 = parse_reminder_time("6 AM", now=ref)
        dt2, _ = parse_reminder_time("6:30", now=ref)
        dt3, _ = parse_reminder_time("tomorrow at 7", now=ref)
        dt4, _ = parse_reminder_time("in an hour", now=ref)
        dt5, _ = parse_reminder_time("at 5 pm", now=ref)
        assert s1 == "6:00 AM" and dt1.hour == 6 and dt2.minute == 30
        assert dt3.day == 27 and dt4 == ref + timedelta(hours=1) and dt5.hour == 17

        # 1. Multi-turn "set an alarm" -> "In what time?" -> "6 AM"
        r1 = _run_turns(router, ["set an alarm", "6 AM", None])
        assert r1 == ["In what time, boss?", "Alarm set for 6:00 AM."]

        # 2. "set a timer for 10 minutes" & "remind me to drink water in 5 minutes"
        router.context.reset_conversation()
        r2 = _run_turns(router, ["set a timer for 10 minutes", "remind me to drink water in 5 minutes", "what are my alarms", None])
        assert "Timer set for 10 minutes" in r2[0]
        assert "Reminder set to drink water at" in r2[1]
        assert "alarm for 6:00 AM" in r2[2]

        # 3. Specific cancel ("cancel the 6 AM alarm"), then "cancel all alarms" -> "yes"
        router.context.reset_conversation()
        r_can = _run_turns(router, ["cancel the 6 AM alarm", "cancel all alarms", "yes", None])
        assert "Cancelled the 6:00 AM alarm" in r_can[0]
        assert "Cancel all alarms, boss? Say yes to confirm" in r_can[1]
        assert "Cancelled all alarms" in r_can[2]

        # 4. Alarm firing while idle even with SongSTT unloaded + stop/snooze + hotkey stop
        song_stt = SongSTT(SongSTTConfig(enabled=False))
        assert song_stt.state_label() == "disabled"
        due_soon = datetime.now() + timedelta(seconds=1.0)  # headroom: under full-suite load a 0.35 s lead could be skipped
        due_str = due_soon.strftime("%I:%M %p").lstrip("0")
        # Insert directly with exact soon timestamp so scheduler fires while idle
        with rem._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (kind, label, trigger_ts, status, created_ts) VALUES ('alarm', ?, ?, 'pending', ?)",
                (due_str, due_soon.timestamp(), time.time()),
            )
            aid = int(cur.lastrowid)
            conn.commit()
        from jarvice.tools.reminders import ReminderEntry
        rem._schedule_entry(ReminderEntry(aid, "alarm", due_str, due_soon.timestamp(), "pending", time.time()))

        deadline = time.monotonic() + 5.0
        while not rem.is_ringing() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert rem.is_ringing()
        assert len(toasts) >= 1 and len(spoken_bg) >= 1 and len(tone_ticks) >= 1

        # Snooze 5 minutes while ringing
        router.context.reset_conversation()
        snoozed = _run_turns(router, ["snooze 5 minutes", None])
        assert "Snoozed for 5 minutes" in snoozed[0]
        assert not rem.is_ringing()
    finally:
        rem.stop()

    # 5. Simulated restart with overdue/missed alarm in reminders.db
    past_ts = (datetime.now() - timedelta(minutes=12)).timestamp()
    with rem._connect() as conn:
        conn.execute(
            "INSERT INTO reminders (kind, label, trigger_ts, status, created_ts) VALUES ('reminder', 'stretch breaks', ?, 'pending', ?)",
            (past_ts, past_ts - 60),
        )
        conn.commit()

    rem2 = ReminderManager(data_dir=cfg.data_dir)
    missed = rem2.start()
    try:
        assert len(missed) == 1
        assert missed[0].label == "stretch breaks"
        summary = rem2.consume_missed_announcement()
        assert summary is not None and "While Jarvice was closed, you missed" in summary and "stretch breaks" in summary
    finally:
        rem2.stop()


def test_winget_installer_yes_no_offline_and_sleep_confirmation(tmp_path: Path) -> None:
    cfg, router, _, rem, _, spoken_bg, _, install_calls, _cmds, sleep_calls = _build_phase4_env(tmp_path, dry_run=True)
    try:
        # "install VLC" -> "no"
        sp_no = _run_turns(router, ["install VLC", "no"])
        assert sp_no == ["Install VLC media player, boss? Say yes to confirm", "Cancelled."]
        assert install_calls == []

        # "install VLC" -> "yes" (background install + completion announcement)
        router.context.reset_conversation()
        sp_yes = _run_turns(router, ["install VLC", "yes", None])
        assert sp_yes == [
            "Install VLC media player, boss? Say yes to confirm",
            "Installing VLC media player in the background. I'll let you know when it finishes.",
        ]
        deadline = time.monotonic() + 2.0
        while not spoken_bg and time.monotonic() < deadline:
            time.sleep(0.02)
        assert install_calls == ["VideoLAN.VLC"]
        assert "Finished installing VLC media player." in spoken_bg

        # "put the laptop to sleep" -> "no" and "sleep" -> "yes" in dry-run
        router.context.reset_conversation()
        sl_no = _run_turns(router, ["put the laptop to sleep", "no"])
        assert sl_no == ["Put the laptop to sleep, boss? Say yes to confirm", "Cancelled."]
        assert sleep_calls == []

        router.context.reset_conversation()
        sl_yes = _run_turns(router, ["sleep", "yes", None])
        assert sl_yes == [
            "Put the laptop to sleep, boss? Say yes to confirm",
            "Dry run: I would put the laptop to sleep.",
        ]
        assert sleep_calls == []

        # Verify play/open are NOT hijacked by Phase 4 router rules
        assert router.match("play dark side").intent == "play_music"
        assert router.match("open VLC").intent == "open_app"
    finally:
        rem.stop()

    # Offline blocks install, keeps settings & reminders working
    _, off_router, off_backend, off_rem, *_ = _build_phase4_env(tmp_path / "off", offline=True)
    try:
        off_sp = _run_turns(off_router, ["install VLC", "volume up", "set an alarm for 6 AM", None])
        assert off_sp[0] == "I'm offline, boss"
        assert off_sp[1] == "Volume is at 35 percent."
        assert off_sp[2] == "Alarm set for 6:00 AM."
        assert off_backend.volume == 35
    finally:
        off_rem.stop()


def test_volume_command_while_ducker_active_and_ducker_crash_recovery(tmp_path: Path) -> None:
    cfg, router, s_backend, rem, *_ = _build_phase4_env(tmp_path)
    state_path = cfg.data_dir / "ducking_state.json"
    duck_backend = _FakeDuckBackend(initial_vol=0.85)
    ducker = MediaDucker(
        enabled=True,
        duck_level=0.20,
        backend=duck_backend,
        state_path=state_path,
        register_atexit=False,
    )
    try:
        # 1. While ducker lowered Spotify to 20%, "volume up" changes ONLY master volume (never Spotify session!)
        assert ducker.duck() is True
        assert duck_backend.spotify_vol == 0.20
        assert state_path.exists()
        persisted = json.loads(state_path.read_text(encoding="utf-8"))
        assert persisted["ducked"] is True

        spoken = _run_turns(router, ["volume up", None], on_turn_end=ducker.restore)
        assert spoken == ["Volume is at 35 percent, boss!"]
        assert s_backend.volume == 35
        # After turn completes, ducker restored Spotify to 0.85 and cleared state file
        assert duck_backend.spotify_vol == 0.85
        assert not state_path.exists()
    finally:
        rem.stop()

    # 2. Simulate abrupt crash (subprocess writes ducking_state.json and exits without restore) -> restart recovers!
    crash_script = (
        "from pathlib import Path\n"
        "from jarvice.audio.ducking import MediaDucker\n"
        "class B:\n"
        "  def duck_active_sessions(self, t): return {'spotify.exe:777:0': 0.90}\n"
        "  def restore_sessions(self, s): return len(s)\n"
        f"d = MediaDucker(enabled=True, duck_level=0.20, backend=B(), state_path=Path({str(state_path)!r}), register_atexit=False)\n"
        "d.duck()\n"
        "import os; os._exit(0)\n"
    )
    res = subprocess.run([sys.executable, "-c", crash_script], check=True)
    assert res.returncode == 0
    assert state_path.exists()

    # Restart recovery restores Spotify back to 0.90 before doing anything else
    duck_backend.spotify_vol = 0.20
    restarted_ducker = MediaDucker(
        enabled=True,
        duck_level=0.20,
        backend=duck_backend,
        state_path=state_path,
        register_atexit=False,
    )
    assert restarted_ducker.recover_stale_state() is True
    assert duck_backend.spotify_vol == 0.90
    assert not state_path.exists()
    assert "v0.1.0" in get_build_stamp(cfg.project_root)


def test_live_fix_transcripts_broad_settings_and_no_legacy_placeholders(tmp_path: Path) -> None:
    """Exact live transcripts through real router + session: brightness 60%, power saving, fuzzy confirm, Bluetooth, no Phase 4 stubs."""
    _, router, s_backend, rem, *_ = _build_phase4_env(tmp_path)
    try:
        spoken = _run_turns(
            router,
            [
                "reduce the brightness to 60%",
                "turn on power saving mode",
                "turn on the Bluetooth",
                "turn on dark mode",
                "Can you turn on pause, a big mode?",
                "yes",
                "lower the brightness",
                "brighten the screen",
                "brightness maximum",
                "brightness minimum",
                "reduce volume by 15%",
                "volume maximum",
                "turn on wireless",
                "enable flight mode",
                "He's the brightness.",
                None,
            ],
        )
        assert spoken == [
            "Brightness is at 60 percent, boss!",
            "Battery saver is on.",
            "Bluetooth is on.",
            "Switched to dark theme.",
            "Did you mean battery saver, boss?",
            "Battery saver is on.",
            "Brightness is at 50 percent.",
            "Brightness is at 60 percent.",
            "Brightness is at 100 percent.",
            "Brightness is at 0 percent.",
            "Volume is at 10 percent.",
            "Volume is at 100 percent.",
            "Wi-Fi is on.",
            "Turn on airplane mode, boss? Say yes to confirm",
            "Cancelled.",
        ]
        # Fuzzy setting confirm rejects non-yes ("no") cleanly
        router.context.reset_conversation()
        decline_sp = _run_turns(router, ["Can you turn on pause, a big mode?", "no", None])
        assert decline_sp == ["Did you mean battery saver, boss?", "No problem."]

        # Next turn: unknown settings phrase falls through to "Sorry, say that again?" (never "comes in Phase 4")
        router.context.reset_conversation()
        unk_sp = _run_turns(router, ["He's the brightness.", None])
        assert unk_sp == ["Sorry boss, say that again?", "No problem."]
        assert all("Phase 4" not in s for s in spoken + decline_sp + unk_sp)
    finally:
        rem.stop()


def test_turn_on_spotify_opens_app_never_song_search_and_youtube_clear_yes_only(tmp_path: Path) -> None:
    """'turn on Spotify' opens Spotify without SongSTT song search; 'turn on Bluetooth' never touches apps; unknown app speaks missing; YT confirm rejects 'can you turn on' & bad YT titles."""
    from jarvice.tools.apps import AppEntry, AppManager
    from jarvice.tools.media import MediaManager, TrackCandidate, register_media_tools
    from jarvice.tools.settings import SettingsManager
    from tests.test_phase3c_fixes import _make_loaded_turbo
    from tests.test_stage1_ranking import Stage1FakeSpotify

    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.music.spotify_client_id = "test-client-id"
    cfg.music.device_wait_s = 0.6
    (cfg.data_dir).mkdir(parents=True, exist_ok=True)
    (cfg.data_dir / "spotify_token").write_text('{"access_token": "tok"}', encoding="utf-8")

    launched: list[str] = []
    apps = AppManager(
        data_dir=cfg.data_dir,
        logs_dir=cfg.logs_dir,
        apps_cfg=cfg.apps,
        launch_fn=lambda e: launched.append(e.name),
    )
    apps.set_apps([AppEntry(name="Spotify", kind="uwp", target="Spotify!App", exe_hint="spotify")])

    sent_keys: list[int] = []
    opened_urls: list[str] = []
    sleeps: list[float] = []
    yt_pool: list[TrackCandidate] = [
        TrackCandidate(
            title="Chat & Nan | Girl, you turn me on - DZHABER x OPEXX | Love On Hire | 4K [Eng Sub]",
            url="https://youtube.com/bad_match",
            provider="youtube",
        )
    ]

    class ColdStartSpotify(Stage1FakeSpotify):
        def __init__(self) -> None:
            super().__init__(
                default_tracks=[
                    {
                        "id": "t_real",
                        "uri": "spotify:track:t_real",
                        "name": "Turn Me On",
                        "artists": [{"name": "David Guetta"}],
                        "popularity": 80,
                        "album": {"name": "Nothing But the Beat", "album_type": "album"},
                    }
                ]
            )
            self._polls = 0
            self.device_responses = [[], [{"id": "pc_1", "name": "Laptop", "type": "Computer", "is_active": True}]]

        def devices(self):
            self._polls += 1
            return {"devices": self.device_responses[min(self._polls - 1, len(self.device_responses) - 1)]}

    sp = ColdStartSpotify()
    now = {"t": 100.0}

    def _sleep(dt: float) -> None:
        sleeps.append(dt)
        now["t"] += dt

    media = MediaManager(
        data_dir=cfg.data_dir,
        app_manager=apps,
        music_cfg=cfg.music,
        send_key_fn=sent_keys.append,
        uri_launch_fn=lambda _u: None,
        browser_open_fn=lambda u: opened_urls.append(u) or True,
        spotify_client_factory=lambda **_kw: sp,
        yt_search_fn=lambda q, limit: list(yt_pool),
        is_spotify_running_fn=lambda: True,
        sleep_fn=_sleep,
        time_fn=lambda: now["t"],
        env_getter=lambda _k: None,
        diag_fn=lambda _s: None,
    )
    settings_mgr = SettingsManager(backend=_FakeSettingsBackend())
    _, _, router = build_router(cfg, app_manager=apps, media_manager=media, settings_manager=settings_mgr)

    turbo_calls = {"n": 0}
    turbo = _make_loaded_turbo(
        cfg.song_stt,
        media,
        lambda _a, _k: (turbo_calls.__setitem__("n", turbo_calls["n"] + 1) or ([], None)),
    )

    def _cap() -> CaptureResult:
        return CaptureResult(audio=np.zeros(1600, dtype=np.float32), sample_rate=16000, duration_s=0.1, peak_rms=0.1, vad_stopped_at=1.0, last_speech_at=0.2)

    # 1. "turn on Spotify", "start Spotify", "launch Spotify" open app & NEVER touch SongSTT or song search
    for cmd in ("turn on Spotify", "start Spotify", "launch Spotify"):
        router.context.reset_conversation()
        launched.clear()
        caps = iter([_cap(), None])
        tx = iter([cmd])
        spoken: list[str] = []
        run_voice_session(
            router,
            listen_fn=lambda *_a, **_kw: next(caps),
            transcribe_fn=lambda _c: STTResult(text=next(tx), language="en", elapsed_s=0.05, audio_duration_s=0.1),
            speak_fn=lambda r: spoken.append(r) or TTSResult("pyttsx3", 0.05, 1.0, 0.1),
            sleep_fn=lambda _d: None,
            song_stt=turbo,
        )
        assert launched == ["Spotify"]
        assert spoken == ["Opening Spotify, boss!"]
        assert turbo_calls["n"] == 0
        assert sp.searches == []

    # 1b. "turn on Bluetooth" / "turn on the Bluetooth" / "turn on dark mode" / "turn on power saving mode" NEVER open apps;
    #     unknown app "turn on NotInstalledApp" says "I couldn't find an app called NotInstalledApp, boss!"
    launched.clear()
    router.context.reset_conversation()
    order_sp = _run_turns(
        router,
        [
            "turn on Bluetooth",
            "turn on the Bluetooth",
            "turn on dark mode",
            "turn on power saving mode",
            "turn on NotInstalledApp",
            None,
        ],
    )
    assert launched == []
    assert order_sp == [
        "Bluetooth is on, boss!",
        "Bluetooth is on.",
        "Switched to dark theme.",
        "Battery saver is on.",
        "I couldn't find an app called NotInstalledApp, boss!",
    ]

    # 2. "play Turn on Spotify" -> "Should I try YouTube?" -> "can you turn on" -> "No problem." (no YouTube open!)
    router.context.reset_conversation()
    sp_turn = _run_turns(router, ["play Turn on Spotify", "can you turn on", None])
    assert sp_turn == ["I couldn't find Turn, boss. Should I try YouTube?", "No problem."]
    assert opened_urls == []

    # 3. Saying "please do" to YouTube still refuses to auto-play a non-matching YouTube title!
    router.context.reset_conversation()
    sp_bad_yt = _run_turns(router, ["play Turn on Spotify", "please do", None])
    assert sp_bad_yt == [
        "I couldn't find Turn, boss. Should I try YouTube?",
        "I couldn't find Turn on YouTube, boss!",
    ]
    assert opened_urls == []

    # 4. Saying "okay" to a matching YouTube title plays cleanly
    yt_pool[0] = TrackCandidate(title="David Guetta - Turn Me On (Official Video)", url="https://youtube.com/turn_me_on", provider="youtube")
    router.context.reset_conversation()
    sp_good_yt = _run_turns(router, ["play Turn Me On", None])
    assert "Playing Turn Me On by David Guetta, boss!" == sp_good_yt[0]
    assert sleeps == [0.5]
    assert sent_keys == [0xB3]  # _VK_MEDIA_PLAY_PAUSE fired on cold start wake
    assert media.last_timing["device_polls"] == 2
    assert "search_s" in media.last_timing and "start_playback_s" in media.last_timing

    # Also test "okay" on clear matching YT fallback
    yt_pool[0] = TrackCandidate(title="Turn (Official Audio)", url="https://youtube.com/ok_turn", provider="youtube")
    router.context.reset_conversation()
    sp_ok_yt = _run_turns(router, ["play Turn on Spotify", "okay", None])
    assert sp_ok_yt == [
        "I couldn't find Turn, boss. Should I try YouTube?",
        "Playing Turn (Official Audio) on YouTube.",
    ]
    assert opened_urls == ["https://youtube.com/ok_turn"]


def test_battery_saver_plugged_in_vs_on_battery_clear_speech() -> None:
    """Verify Battery Saver backend explains plugged-in vs on-battery behavior clearly via PowerShell/powercfg mocks."""
    from unittest.mock import patch
    from jarvice.tools.settings import _WindowsSettingsBackend

    backend = _WindowsSettingsBackend()
    calls: list[list[str]] = []

    class _Proc:
        def __init__(self, rc: int = 0, stdout: str = "", stderr: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    with (
        patch("jarvice.tools.settings._query_system_power_status", return_value=(True, 100)),
        patch("jarvice.tools.settings.subprocess.run", side_effect=lambda cmd, **_kw: calls.append(list(cmd)) or _Proc(0)),
        patch.object(_WindowsSettingsBackend, "_run_winrt", return_value=(0, "Disabled", "")),
    ):
        try:
            backend.set_battery_saver(True)
            assert False, "Expected plugged-in explanation error"
        except SettingsCapabilityError as exc:
            assert "plugged in" in str(exc).lower()
        assert "ESBATTTHRESHOLD" in calls[0]
        assert backend.set_battery_saver(False) == "off"

    with (
        patch("jarvice.tools.settings._query_system_power_status", return_value=(False, 65)),
        patch("jarvice.tools.settings.subprocess.run", return_value=_Proc(0)),
        patch.object(_WindowsSettingsBackend, "_run_winrt", return_value=(0, "On", "")),
    ):
        assert backend.set_battery_saver(True) == "on"

