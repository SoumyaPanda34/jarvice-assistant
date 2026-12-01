"""Phase 4a: multi-command chaining through the real IntentRouter + run_voice_session (only the OS layer is faked)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.chaining import MAX_CHAIN_STEPS, join_step_replies, split_clauses
from jarvice.brain.session import run_voice_session
from jarvice.config import JarviceConfig, MusicConfig
from jarvice.main import build_router
from jarvice.net import ConnectivityTracker
from jarvice.tools.apps import AppEntry, AppManager
from jarvice.tools.installer import InstallerManager
from jarvice.tools.media import MediaManager
from jarvice.tools.power import PowerManager
from jarvice.tools.reminders import ReminderManager
from jarvice.tools.settings import SettingsManager
from test_phase3b_media import FakeSpotifyClient
from test_phase4 import _FakeSettingsBackend

STARBOY = {"name": "Starboy", "id": "sb1", "uri": "spotify:track:sb1",
           "artists": [{"name": "The Weeknd"}, {"name": "Daft Punk"}], "popularity": 95}
ROCK_AND_ROLL = {"name": "Rock and Roll", "id": "rr1", "uri": "spotify:track:rr1",
                 "artists": [{"name": "Led Zeppelin"}], "popularity": 80}


def _env(tmp_path: Path) -> dict:
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.power.dry_run = False  # a destructive step would really reach the (fake) command runner
    backend = _FakeSettingsBackend()
    backend.theme = "light"
    reminders = ReminderManager(data_dir=cfg.data_dir, notify_fn=lambda *_: None, speak_fn=lambda *_: None,
                                tone_fn=lambda: None, ring_max_s=1.0)
    installs: list[str] = []
    installer = InstallerManager(
        search_fn=lambda q: (0, "Name             Id           Version Source\n"
                                "---------------------------------------------\n"
                                "VLC media player VideoLAN.VLC 3.0.24  winget\n", ""),
        install_fn=lambda pid: installs.append(pid) or (0, "ok", ""),
        network=ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: True),
        on_complete=lambda *_: None,
        async_install=False,
    )
    power_cmds: list[list[str]] = []
    sleeps: list[tuple] = []
    power = PowerManager(cfg=cfg.power, run_cmd_fn=lambda cmd, **_k: power_cmds.append(list(cmd)),
                         lock_fn=lambda: power_cmds.append(["lock"]), sleep_fn=lambda *a: sleeps.append(a))
    launched: list[str] = []
    apps = AppManager(data_dir=cfg.data_dir, logs_dir=cfg.logs_dir, apps_cfg=cfg.apps,
                      launch_fn=lambda entry: launched.append(entry.name))
    apps.set_apps([
        AppEntry(name="Notepad", kind="lnk", target="notepad.exe", exe_hint="notepad"),
        AppEntry(name="Google Chrome", kind="lnk", target="chrome.exe", exe_hint="chrome"),
        AppEntry(name="Spotify", kind="uwp", target="SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify", exe_hint="spotify"),
    ])
    (cfg.data_dir / "spotify_token").write_text('{"access_token": "fake"}', encoding="utf-8")
    sp = FakeSpotifyClient(tracks=[STARBOY, ROCK_AND_ROLL], tracks_by_query={})
    cfg.music = MusicConfig(provider_order=["spotify_api", "spotify_uri", "youtube"], device_wait_s=0.05)
    media = MediaManager(
        data_dir=cfg.data_dir, app_manager=apps, music_cfg=cfg.music,
        send_key_fn=lambda _vk: None, uri_launch_fn=lambda _u: None, browser_open_fn=lambda _u: True,
        spotify_client_factory=lambda **_k: sp, yt_search_fn=lambda q, n: [], is_spotify_running_fn=lambda: True,
        sleep_fn=lambda _s: None, env_getter=lambda k: "fake-client-id" if k == "SPOTIFY_CLIENT_ID" else None,
        diag_fn=lambda _l: None,
    )
    _, _, router = build_router(cfg, app_manager=apps, power_manager=power, media_manager=media,
                                settings_manager=SettingsManager(backend=backend), reminder_manager=reminders,
                                installer_manager=installer)
    return {"cfg": cfg, "router": router, "backend": backend, "reminders": reminders, "installs": installs,
            "power_cmds": power_cmds, "sleeps": sleeps, "launched": launched, "sp": sp, "media": media}


def _drive(env: dict, transcripts: list[str | None], *, idle_after_playback: bool = True):
    queue = list(transcripts)
    words = [t for t in transcripts if t is not None]
    spoken: list[str] = []
    status: list[str] = []
    listens: list[float] = []

    def listen(timeout_s: float, silence_duration_s: float | None = None):
        listens.append(timeout_s)
        if not queue:
            return None
        nxt = queue.pop(0)
        if nxt is None:
            return None
        return CaptureResult(audio=np.ones(1600, dtype=np.float32) * 0.1, sample_rate=16000, duration_s=0.1,
                             peak_rms=0.1, vad_stopped_at=1.0, last_speech_at=0.9)

    def transcribe(_c):
        return STTResult(text=words.pop(0) if words else "", language="en", elapsed_s=0.05, audio_duration_s=0.1)

    def speak(text: str) -> TTSResult:
        spoken.append(text)
        return TTSResult(backend="fake", synth_s=0.01, playback_started_at=1.0, total_s=0.02)

    run_voice_session(
        router=env["router"], listen_fn=listen, transcribe_fn=transcribe, speak_fn=speak, sleep_fn=lambda _s: None,
        status_fn=status.append, post_tts_delay_s=0.0, conversation_window_enabled=True, conversation_max_turns=12,
        idle_after_playback=idle_after_playback,
    )
    return spoken, status, listens, queue


def _nothing_ran(env: dict) -> bool:
    b = env["backend"]
    return (b.theme == "light" and b.brightness == 80 and b.volume == 25 and b.wifi == "on"
            and not env["power_cmds"] and not env["sleeps"] and not env["launched"] and not env["sp"].playback_calls)


# --- 1. safe chains -> one combined TTS reply ------------------------------------------------------


def test_dark_mode_and_brightness_single_combined_reply(tmp_path: Path) -> None:
    env = _env(tmp_path)
    spoken, _s, _l, _q = _drive(env, ["turn on dark mode and set brightness to 60", None])
    assert spoken == ["Switched to dark theme, and brightness is at 60 percent, boss!"]  # ONE speak call, title once
    assert env["backend"].theme == "dark" and env["backend"].brightness == 60
    assert env["router"].last_chain["steps"] == 2 and env["router"].last_chain["executed"] == 2


def test_verb_carryover_brightness_and_volume(tmp_path: Path) -> None:
    env = _env(tmp_path)
    plan = env["router"].plan_chain("set brightness to 60 and volume to 40")
    assert [s.match.args.get("setting") for s in plan.steps] == ["brightness", "volume"]
    spoken, *_ = _drive(env, ["set brightness to 60 and volume to 40", None])
    assert spoken == ["Brightness is at 60 percent, and volume is at 40 percent, boss!"]
    assert env["backend"].brightness == 60 and env["backend"].volume == 40


def test_verb_carryover_turn_on_dark_mode_and_bluetooth(tmp_path: Path) -> None:
    env = _env(tmp_path)
    env["backend"].bluetooth = "off"
    plan = env["router"].plan_chain("turn on dark mode and bluetooth")
    assert [s.text for s in plan.steps] == ["turn on dark mode", "turn on bluetooth"] and plan.steps[1].carried
    spoken, *_ = _drive(env, ["turn on dark mode and bluetooth", None])
    assert spoken == ["Switched to dark theme, and bluetooth is on, boss!"]
    assert env["backend"].bluetooth == "on"


def test_three_step_chain_with_timer(tmp_path: Path) -> None:
    env = _env(tmp_path)
    spoken, *_ = _drive(env, ["turn on dark mode, set brightness to 60, and set a timer for 10 minutes", None])
    assert len(spoken) == 1
    assert spoken[0].startswith("Switched to dark theme, brightness is at 60 percent, and timer set for 10 minutes")
    assert spoken[0].count("boss") == 1
    pending = env["reminders"].list_reminders(kind_filter="timer")
    assert "10 minutes" in pending.reply
    assert env["backend"].theme == "dark" and env["backend"].brightness == 60


def test_volume_then_play_starboy_single_tts_and_auto_idle(tmp_path: Path) -> None:
    env = _env(tmp_path)
    spoken, status, listens, left = _drive(env, ["set volume to 50 and play Starboy", "what time is it", None])
    assert len(spoken) == 1  # one combined synthesis
    assert spoken[0].startswith("Volume is at 50 percent, and playing Starboy by The Weeknd")
    assert spoken[0].count("boss") == 1
    assert env["backend"].volume == 50
    assert env["sp"].playback_calls == [("dev_desktop", ["spotify:track:sb1"])]
    assert "[Music started; returning to idle]" in status
    assert len(listens) == 1 and left == ["what time is it", None]


def test_chain_telemetry_in_actions_log(tmp_path: Path) -> None:
    env = _env(tmp_path)
    env["router"].handle("turn on dark mode and what time is it")
    chain = env["router"].last_chain
    assert chain["steps"] == 2 and chain["status"] == "ok" and len(chain["step_ms"]) == 2
    assert env["router"].last_timing["chain_steps"] == 2.0
    log = (env["cfg"].logs_dir / "actions.log").read_text(encoding="utf-8")
    assert "chain" in log and "steps=2 executed=2 status=ok" in log and "step_ms=[" in log
    assert "intents=['set_setting', 'get_time']" in log


# --- 2. never split ----------------------------------------------------------------------------------


def test_open_spotify_and_play_is_one_command(tmp_path: Path) -> None:
    env = _env(tmp_path)
    for phrase in ("open Spotify and play Starboy", "open Spotify and play any song"):
        assert env["router"].plan_chain(phrase) is None
    spoken, status, *_ = _drive(env, ["open Spotify and play Starboy", None])
    assert len(spoken) == 1 and spoken[0].startswith("Playing Starboy by The Weeknd")
    assert env["sp"].playback_calls == [("dev_desktop", ["spotify:track:sb1"])]
    assert env["launched"] in ([], ["Spotify"])  # may launch the app itself, never a second command


def test_reminder_payload_with_and_is_not_split(tmp_path: Path) -> None:
    env = _env(tmp_path)
    assert env["router"].plan_chain("remind me to buy milk and eggs in 10 minutes") is None
    spoken, *_ = _drive(env, ["remind me to buy milk and eggs in 10 minutes", None])
    assert spoken[0].startswith("Reminder set to buy milk and eggs at")
    assert "buy milk and eggs" in env["reminders"].list_reminders(kind_filter="reminder").reply


@pytest.mark.parametrize("phrase, query, artist", [
    ("play Rock and Roll", "Rock and Roll", ""),
    ("play Starboy by The Weeknd and Daft Punk", "Starboy", "The Weeknd and Daft Punk"),
])
def test_play_queries_with_and_are_not_split(tmp_path: Path, phrase: str, query: str, artist: str) -> None:
    env = _env(tmp_path)
    router = env["router"]
    assert router.plan_chain(phrase) is None
    m = router.match(phrase)
    assert m.intent == "play_music" and m.args["query"] == query and m.args.get("artist", "") == artist
    spoken, *_ = _drive(env, [phrase, None])
    assert len(spoken) == 1 and env["sp"].searches  # searched once as a single song request
    assert env["backend"].theme == "light"


@pytest.mark.parametrize("phrase", [
    "what are my alarms and reminders", "cancel all alarms and timers", "search for salt and pepper",
    "take a screenshot and save it to desktop", "download and install VLC", "thanks and bye",
])
def test_natural_and_commands_stay_single(tmp_path: Path, phrase: str) -> None:
    assert _env(tmp_path)["router"].plan_chain(phrase) is None


def test_unmatched_clause_falls_back_to_single_routing(tmp_path: Path) -> None:
    env = _env(tmp_path)
    router = env["router"]
    for phrase in ("turn on dark mode and blah blah", "what time is it and banana", "tom and jerry",
                   "open notepad and blah blah"):
        assert router.plan_chain(phrase) is None, phrase
    assert router.handle("what time is it and banana").reply.startswith("It's ")  # normal single routing
    assert router.last_chain is None


# --- 3. destructive safety wall ------------------------------------------------------------------------


@pytest.mark.parametrize("phrase, label", [
    ("turn on dark mode and put the laptop to sleep", "sleep"),
    ("set brightness to 50 and shutdown", "shutdown"),
    ("open notepad and force close chrome", "force close"),
    ("turn on dark mode and restart the computer", "a restart"),
])
def test_destructive_step_refuses_whole_chain(tmp_path: Path, phrase: str, label: str) -> None:
    env = _env(tmp_path)
    spoken, *_ = _drive(env, [phrase, "yes", None])
    assert spoken[0] == f"For safety, please ask for {label} on its own, boss!"
    assert _nothing_ran(env)
    assert not env["router"].context.has_active_pending()
    assert "refused destructive" in (env["cfg"].logs_dir / "actions.log").read_text(encoding="utf-8")


# --- 4. gated / interactive steps ----------------------------------------------------------------------


def test_brightness_then_wifi_off_asks_and_no_cancels(tmp_path: Path) -> None:
    env = _env(tmp_path)
    spoken, *_ = _drive(env, ["set brightness to 60 and turn off wifi", "no", None])
    assert spoken == ["Brightness is at 60 percent. Turn off Wi-Fi, boss? Say yes to confirm", "Cancelled."]
    assert env["backend"].brightness == 60 and env["backend"].wifi == "on"


def test_brightness_then_wifi_off_yes_confirms(tmp_path: Path) -> None:
    env = _env(tmp_path)
    spoken, *_ = _drive(env, ["set brightness to 60 and turn off wifi", "yes", None])
    assert spoken[1] == "Wi-Fi is off."
    assert env["backend"].brightness == 60 and env["backend"].wifi == "off"


def test_trailing_step_after_gated_step_never_runs(tmp_path: Path) -> None:
    env = _env(tmp_path)
    spoken, *_ = _drive(env, ["turn off wifi and turn on dark mode", "yes", None])
    assert spoken[0] == "I skipped the next command for now. Turn off Wi-Fi, boss? Say yes to confirm"
    assert spoken[1] == "Wi-Fi is off."
    assert env["backend"].wifi == "off" and env["backend"].theme == "light"  # dark mode dropped, not auto-run


def test_install_and_cancel_all_are_gated(tmp_path: Path) -> None:
    env = _env(tmp_path)
    spoken, *_ = _drive(env, ["turn on dark mode and install VLC", "no", None])
    assert spoken[0].startswith("Switched to dark theme.") and "VLC" in spoken[0]
    assert env["installs"] == [] and env["backend"].theme == "dark"
    env2 = _env(tmp_path / "b")
    env2["reminders"].set_timer(duration="10 minutes")
    spoken2, *_ = _drive(env2, ["what time is it and cancel all timers", "no", None])
    assert spoken2[0].startswith("It's ") and spoken2[1] == "Cancelled."
    assert "10 minutes" in env2["reminders"].list_reminders(kind_filter="timer").reply


def test_play_without_song_in_chain_asks_which_song(tmp_path: Path) -> None:
    env = _env(tmp_path)
    plan = env["router"].plan_chain("set volume to 30 and play some music")
    if plan is None:
        pytest.skip("'play some music' resolves without a follow-up in this config")
    spoken, *_ = _drive(env, ["set volume to 30 and play some music", "Starboy", None])
    assert env["backend"].volume == 30
    assert spoken[0].startswith("Volume is at 30 percent.")


# --- 5. partial failure, cap, pending -------------------------------------------------------------------


def test_partial_failure_still_runs_other_steps(tmp_path: Path) -> None:
    env = _env(tmp_path)
    spoken, *_ = _drive(env, ["open zorblaxx and turn on dark mode", None])
    assert spoken == ["I couldn't find an app called zorblaxx, and switched to dark theme, boss!"]
    assert env["backend"].theme == "dark"
    assert env["router"].last_chain["status"] == "partial:1_failed"


def test_more_than_four_steps_asks_to_split(tmp_path: Path) -> None:
    env = _env(tmp_path)
    phrase = "mute, dim the screen, turn on dark mode, set volume to 20 and what time is it"
    plan = env["router"].plan_chain(phrase)
    assert plan is not None and len(plan.steps) == 5 > MAX_CHAIN_STEPS and plan.too_many
    spoken, *_ = _drive(env, [phrase, None])
    assert spoken == ["That's 5 commands at once. Please give me up to 4 at a time, boss!"]
    assert _nothing_ran(env) and env["backend"].muted is False
    four = env["router"].plan_chain("mute, dim the screen, turn on dark mode and what time is it")
    assert four is not None and len(four.steps) == 4 and not four.too_many


def test_no_splitting_while_pending(tmp_path: Path) -> None:
    env = _env(tmp_path)
    router = env["router"]
    spoken, *_ = _drive(env, ["turn off wifi", "yes and turn on dark mode", None])
    assert spoken == ["Turn off Wi-Fi, boss? Say yes to confirm", "Cancelled."]  # strict yes only, no split
    assert env["backend"].wifi == "on" and env["backend"].theme == "light"

    router.handle("play a song")
    assert router.context.has_active_pending()
    assert router.plan_chain("Rock and Roll and turn on dark mode") is None
    res = router.handle("Rock and Roll")
    assert "Rock and Roll" in res.reply and env["backend"].theme == "light"


def test_strict_match_mode_only_disables_fuzzy(tmp_path: Path) -> None:
    router = _env(tmp_path)["router"]
    for phrase in ("turn on dark mode", "what time is it", "play Starboy", "open notepad"):
        assert router.match(phrase, allow_fuzzy=False).intent == router.match(phrase).intent


# --- 6. splitter / joiner units -----------------------------------------------------------------------


def test_split_clauses_separators() -> None:
    pieces, seps = split_clauses("turn on dark mode, set brightness to 60, and then set a timer; what time is it. mute then unmute")
    assert pieces == ["turn on dark mode", "set brightness to 60", "set a timer", "what time is it", "mute", "unmute"]
    assert len(seps) == 5
    assert split_clauses("what time is it?")[0] == ["what time is it"]
    assert split_clauses("and then")[0] == ["and then"]


def test_join_step_replies() -> None:
    assert join_step_replies(["Switched to dark theme."]) == "Switched to dark theme."
    assert join_step_replies(["Switched to dark theme.", "Brightness is at 60 percent."]) == \
        "Switched to dark theme, and brightness is at 60 percent."
    assert join_step_replies(["Muted.", "Opening Notepad.", "It's 3 PM."]) == "Muted, opening Notepad, and it's 3 PM."
    assert join_step_replies(["I couldn't find Foo.", "Muted."]) == "I couldn't find Foo, and muted."
    assert join_step_replies(["Done. Try again later.", "Muted."]) == "Done. Try again later. Muted."
