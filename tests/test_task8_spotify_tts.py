"""Tests for Task 8 Problem 2: short spoken titles, turn-active prewarm isolation, smart degrade, pipelined offline TTS, and slow-device wait-ack."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
import threading
import time
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSEngine, TTSResult, _split_tts_clauses
from jarvice.brain.context import ConversationContext
from jarvice.brain.intents import IntentRouter
from jarvice.brain.registry import ToolRegistry, ToolResult
from jarvice.brain.session import run_voice_session
from jarvice.config import JarviceConfig, MusicConfig, TTSConfig, load_config
from jarvice.main import build_voice_callbacks, run_wake_turn
from jarvice.net import ConnectivityTracker
from jarvice.tools.apps import AppEntry, AppManager
from jarvice.tools.media import MediaManager, TrackCandidate, format_spoken_music_desc, register_media_tools


class _SlowSpotifyStub:
    def __init__(self, track: dict, *, clock: list[float], device_ready_at: float) -> None:
        self.track = track
        self.clock = clock
        self.device_ready_at = device_ready_at
        self.playback_calls: list[tuple[str, list[str]]] = []

    def devices(self) -> dict:
        if self.clock[0] >= self.device_ready_at:
            return {"devices": [{"id": "pc1", "name": "Desktop", "type": "Computer", "is_active": True}]}
        return {"devices": []}

    def start_playback(self, device_id: str, uris: list[str]) -> None:
        self.playback_calls.append((device_id, list(uris)))

    def search(self, q: str, type: str = "track", limit: int = 10) -> dict:
        del q, type, limit
        return {"tracks": {"items": [self.track]}}

    def current_user_saved_tracks(self, limit: int = 50, offset: int = 0) -> dict:
        del limit, offset
        return {"items": []}

    def current_user_top_tracks(self, limit: int = 50, time_range: str = "medium_term") -> dict:
        del limit, time_range
        return {"items": []}

    def current_user_top_artists(self, limit: int = 50, time_range: str = "medium_term") -> dict:
        del limit, time_range
        return {"items": []}

    def current_user_recently_played(self, limit: int = 50) -> dict:
        del limit
        return {"items": []}


def test_spoken_music_title_six_cases_and_ranking_untouched(tmp_path: Path) -> None:
    # 1. User's exact example: "(with ...)" stripped, featured artists in title deduped, primary artist kept
    assert (
        format_spoken_music_desc(
            "One Of The Girls (with JENNIE, Lily Rose Depp)",
            "The Weeknd, JENNIE, Lily-Rose Depp",
        )
        == "One Of The Girls by The Weeknd"
    )
    # 2. "[feat. ...]" stripped + deduped
    assert (
        format_spoken_music_desc("Creepin' [feat. The Weeknd, 21 Savage]", "Metro Boomin, The Weeknd, 21 Savage")
        == "Creepin' by Metro Boomin"
    )
    # 3. "- Remastered YYYY" suffix stripped
    assert format_spoken_music_desc("Bohemian Rhapsody - Remastered 2011", "Queen") == "Bohemian Rhapsody by Queen"
    # 4. "- Live" suffix stripped
    assert format_spoken_music_desc("Hotel California - Live at Forum", "Eagles") == "Hotel California by Eagles"
    # 5. Multiple remaining artists capped at 2
    assert (
        format_spoken_music_desc("All Stars", "Artist Alpha, Artist Beta, Artist Gamma, Artist Delta")
        == "All Stars by Artist Alpha, Artist Beta"
    )
    # 6. All artists named inside parenthetical while title retains primary -> primary retained only if missing from clean title
    assert (
        format_spoken_music_desc("Save Your Tears (Remix) (with Ariana Grande)", "The Weeknd, Ariana Grande")
        == "Save Your Tears by The Weeknd"
    )

    # Integration check via MediaManager.play_music: raw metadata saved in memory db, reply shortened
    apps = AppManager(data_dir=tmp_path / "d", logs_dir=tmp_path / "l")
    clock = [0.0]
    raw_track = {
        "id": "otg1",
        "uri": "spotify:track:otg1",
        "name": "One Of The Girls (with JENNIE, Lily Rose Depp)",
        "artists": [{"name": "The Weeknd"}, {"name": "JENNIE"}, {"name": "Lily-Rose Depp"}],
        "album": {"name": "The Idol", "album_type": "album"},
        "popularity": 90,
    }
    sp = _SlowSpotifyStub(raw_track, clock=clock, device_ready_at=0.0)
    mgr = MediaManager(
        data_dir=tmp_path / "d",
        app_manager=apps,
        music_cfg=MusicConfig(provider_order=["spotify_api"], spotify_client_id="cid"),
        spotify_client_factory=lambda open_browser=False: (sp, None, None),
        is_spotify_running_fn=lambda: True,
        send_key_fn=lambda _k: None,
        uri_launch_fn=lambda _u: None,
        sleep_fn=lambda _s: None,
        time_fn=lambda: clock[0],
        diag_fn=lambda _s: None,
        env_getter=lambda k: "cid" if k == "SPOTIFY_CLIENT_ID" else None,
    )
    mgr.find_spotify_app = lambda: AppEntry(name="Spotify", kind="uri", target="spotify:")  # type: ignore[method-assign]
    mgr._get_spotify_client = lambda open_browser=False: (sp, None, None)  # type: ignore[method-assign]
    res = mgr.play_music(query="One Of The Girls")
    assert res.success is True
    assert res.reply == "Playing One Of The Girls by The Weeknd."
    mem = mgr.store.get_memory("One Of The Girls")
    assert mem is not None and "(with JENNIE" in mem.title


def test_prewarm_respects_turn_active_and_discards_late_without_blocking(caplog) -> None:
    tracker = ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: True, print_fn=lambda _m: None)
    tts = TTSEngine(TTSConfig(connect_timeout_s=0.3, retry_timeout_s=0.3), network=tracker)

    started_evt = threading.Event()
    release_evt = threading.Event()

    def slow_synth(phrase: str) -> tuple[np.ndarray, int]:
        started_evt.set()
        release_evt.wait(timeout=2.0)
        return np.ones(240, dtype=np.float32), 24000

    with caplog.at_level(logging.INFO, logger="jarvice.tts"):
        th = tts.prewarm_level_replies_async(
            phrases=["Phrase A", "Phrase B"],
            synth_fn=slow_synth,
            poll_interval_s=0.01,
        )
        assert th is not None
        assert started_evt.wait(timeout=1.0)

        # Turn starts while Phrase A prewarm is still in flight + simulated 6s device wait
        tts.set_turn_active(True)
        with (
            patch.object(tts, "_speak_streaming_online", return_value=(0.01, 1.0)) as mock_on,
        ):
            t0 = time.perf_counter()
            fg_res = tts.speak("Playing One Of The Girls by The Weeknd.")
            fg_elapsed = time.perf_counter() - t0
            assert fg_elapsed < 0.20  # foreground NEVER waits for in-flight prewarm
            assert fg_res.backend == "edge-tts(stream)"
            assert mock_on.call_count == 1

        # Let Phrase A complete late while turn is still active -> must be discarded, Phrase B deferred
        release_evt.set()
        time.sleep(0.05)
        assert not tts.is_cached("Phrase A")
        assert not tts.is_cached("Phrase B")
        assert tts.get_prewarm_stats()["discarded_late"] >= 1
        assert tts.get_prewarm_stats()["skipped_turn_active"] >= 1

        # Ending turn lets Phrase B proceed cleanly
        tts.set_turn_active(False)
        th.join(timeout=2.0)
        assert tts.is_cached("Phrase B")


def test_smarter_degrade_policy_transient_vs_offline(caplog) -> None:
    now = {"t": 100.0}
    probe_ok = {"val": True}
    tracker = ConnectivityTracker(ttl_s=60.0, probe_fn=lambda: probe_ok["val"], time_fn=lambda: now["t"], print_fn=lambda _m: None)
    tts = TTSEngine(TTSConfig(connect_timeout_s=0.2, retry_timeout_s=0.2), network=tracker)

    # Transient online double failure -> offline for this reply only, next turn tries edge-tts again and succeeds
    with (
        caplog.at_level(logging.WARNING, logger="jarvice.tts"),
        patch.object(
            tts,
            "_speak_streaming_online",
            side_effect=[TimeoutError("t1"), TimeoutError("t2"), (0.05, 1.0)],
        ) as mock_on,
        patch.object(tts, "synthesize_offline", return_value=(np.zeros(240, dtype=np.float32), 24000)),
        patch.object(tts, "_play_samples", return_value=1.0),
    ):
        r1 = tts.speak("Reply one")
        assert r1.backend == "pyttsx3"
        assert tracker.is_tts_degraded() is False
        r2 = tts.speak("Reply two")
        assert r2.backend == "edge-tts(stream)"
        assert mock_on.call_count == 3
        assert "for this reply only" in caplog.text

    # 3 consecutive failed turns while online -> tts_degraded for 60s
    with (
        patch.object(
            tts,
            "_speak_streaming_online",
            side_effect=[TimeoutError("e")] * 6,
        ) as mock_on,
        patch.object(tts, "synthesize_offline", return_value=(np.zeros(240, dtype=np.float32), 24000)),
        patch.object(tts, "_play_samples", return_value=1.0),
    ):
        tts.speak("Fail 1")
        assert tracker.is_tts_degraded() is False
        tts.speak("Fail 2")
        assert tracker.is_tts_degraded() is False
        tts.speak("Fail 3")
        assert tracker.is_tts_degraded() is True
        assert mock_on.call_count == 6
        tts.speak("Skipped online during 60s")
        assert mock_on.call_count == 6

    # Reset and verify offline probe failure marks tts_degraded + network_offline immediately (1 attempt)
    tracker.mark_online()
    probe_ok["val"] = False
    with (
        patch.object(tts, "_speak_streaming_online", side_effect=ConnectionError("offline")) as mock_on,
        patch.object(tts, "synthesize_offline", return_value=(np.zeros(240, dtype=np.float32), 24000)),
        patch.object(tts, "_play_samples", return_value=1.0),
    ):
        r_off = tts.speak("Offline reply")
        assert r_off.backend == "pyttsx3"
        assert mock_on.call_count == 1
        assert tracker.is_tts_degraded() is True
        assert tracker.is_network_offline() is True


def test_offline_clause_splitting_and_pipelined_playback_callbacks() -> None:
    sentence = "Playing One Of The Girls (with JENNIE, Lily Rose Depp) by The Weeknd, JENNIE, Lily-Rose Depp."
    clauses = _split_tts_clauses(sentence)
    assert len(clauses) == 4

    tts = TTSEngine(TTSConfig(), output_device=3, network=ConnectivityTracker(probe_fn=lambda: False, print_fn=lambda _m: None))
    tts._pyttsx3_voice_resolved = True

    wrote_chunks: list[int] = []
    stream_kwargs: dict = {}

    class _FakeStream:
        def __init__(self, **kw):
            stream_kwargs.update(kw)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def write(self, arr):
            wrote_chunks.append(int(arr.shape[0]))

    amps: list[float] = []
    started = [False]
    with (
        patch("jarvice.audio.tts.sd.OutputStream", side_effect=lambda **kw: _FakeStream(**kw)),
        patch.object(
            tts,
            "synthesize_offline",
            side_effect=lambda c: (time.sleep(0.01), (np.full(720, 0.1, dtype=np.float32), 24000))[1],
        ) as m_off,
    ):
        res = tts.speak(
            sentence,
            force_offline=True,
            on_amplitude=amps.append,
            on_playback_start=lambda: started.__setitem__(0, True),
        )
    assert res.backend == "pyttsx3"
    assert m_off.call_count == 4
    assert started[0] is True
    assert stream_kwargs["device"] == 3
    assert amps and amps[-1] == 0.0 and any(a > 0.0 for a in amps[:-1])
    assert sum(wrote_chunks) == 4 * 720


def test_spotify_slow_device_wait_ack_and_thinking_overlay(tmp_path: Path) -> None:
    # Config parity check for music.wait_ack
    shipped = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text(encoding="utf-8"))
    assert shipped["music"]["wait_ack"] is True
    fixture = yaml.safe_load((Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "test_config.yaml").read_text(encoding="utf-8"))
    assert fixture["music"]["wait_ack"] is True
    assert MusicConfig().wait_ack is True

    # 1. Slow device (> 2.0 s): triggers wait_ack once, never delays playback, overlay stays "thinking" throughout
    clock = [0.0]
    apps = AppManager(data_dir=tmp_path / "d1", logs_dir=tmp_path / "l1")
    track = {
        "id": "t1",
        "uri": "spotify:track:t1",
        "name": "One Of The Girls (with JENNIE, Lily Rose Depp)",
        "artists": [{"name": "The Weeknd"}, {"name": "JENNIE"}],
        "album": {"name": "The Idol", "album_type": "album"},
        "popularity": 90,
    }
    sp = _SlowSpotifyStub(track, clock=clock, device_ready_at=2.6)
    wait_acks: list[float] = []
    mgr = MediaManager(
        data_dir=tmp_path / "d1",
        app_manager=apps,
        music_cfg=MusicConfig(provider_order=["spotify_api"], spotify_client_id="cid", wait_ack=True),
        spotify_client_factory=lambda open_browser=False: (sp, None, None),
        is_spotify_running_fn=lambda: True,
        send_key_fn=lambda _k: None,
        uri_launch_fn=lambda _u: None,
        sleep_fn=lambda s: clock.__setitem__(0, clock[0] + s),
        time_fn=lambda: clock[0],
        diag_fn=lambda _s: None,
        env_getter=lambda k: "cid" if k == "SPOTIFY_CLIENT_ID" else None,
        wait_ack_fn=lambda: wait_acks.append(clock[0]),
    )
    mgr.find_spotify_app = lambda: AppEntry(name="Spotify", kind="uri", target="spotify:")  # type: ignore[method-assign]
    mgr._get_spotify_client = lambda open_browser=False: (sp, None, None)  # type: ignore[method-assign]

    states: list[str] = []
    class _SpyOverlay:
        def start(self): pass
        def stop(self, timeout_s=1.0): pass
        def set_state(self, s): states.append(s)
        def push_level(self, lvl): pass
        def show_reply(self, txt): pass

    reg = ToolRegistry()
    register_media_tools(reg, mgr)
    router = IntentRouter(registry=reg, context=ConversationContext(), user_title="boss")

    turn_done = [False]
    states_during_wait: list[str] = []

    def _fake_wait_ack():
        states_during_wait.append(states[-1] if states else "")
        wait_acks.append(clock[0])

    mgr.set_wait_ack_fn(_fake_wait_ack)

    cbs = build_voice_callbacks(
        cfg=JarviceConfig(),
        recorder=SimpleNamespace(record_utterance=lambda **kw: (
            None if turn_done[0] else (
                turn_done.__setitem__(0, True),
                CaptureResult(audio=np.zeros(1600, dtype=np.float32), sample_rate=16000, duration_s=0.1, peak_rms=0.1, vad_stopped_at=time.perf_counter(), last_speech_at=time.perf_counter())
            )[1]
        )),
        stt=SimpleNamespace(transcribe=lambda a, sr: STTResult(text="play One Of The Girls by The Weeknd", language="en", elapsed_s=0.0, audio_duration_s=0.1)),
        tts=SimpleNamespace(speak=lambda reply, **kw: TTSResult(backend="fake", synth_s=0.0, playback_started_at=time.perf_counter(), total_s=0.0), set_turn_active=lambda _b: None),
        router=router,
        no_wake=True,
        overlay=_SpyOverlay(),
    )
    outcome = run_wake_turn(
        cfg=JarviceConfig(),
        wake_listener=SimpleNamespace(pause=lambda: None, resume=lambda **kw: None),
        tts=SimpleNamespace(speak=lambda *a, **kw: None, set_turn_active=lambda _b: None),
        router=router,
        callbacks=cbs,
        no_wake=True,
        sleep_fn=lambda _s: None,
        overlay=_SpyOverlay(),
    )
    assert outcome.turns == 1
    assert len(wait_acks) == 1 and wait_acks[0] > 2.0
    assert states_during_wait == ["thinking"]
    assert "speaking" in states and states[-1] == "idle"
    assert len(sp.playback_calls) == 1

    # 2. Fast device (<= 2.0 s) and wait_ack=False never trigger wait_ack_fn
    for ready_at, flag in ((1.0, True), (3.0, False)):
        c2 = [0.0]
        sp2 = _SlowSpotifyStub(track, clock=c2, device_ready_at=ready_at)
        acks2: list[float] = []
        m2 = MediaManager(
            data_dir=tmp_path / f"d_{ready_at}_{flag}",
            app_manager=apps,
            music_cfg=MusicConfig(provider_order=["spotify_api"], spotify_client_id="cid", wait_ack=flag),
            spotify_client_factory=lambda open_browser=False, s=sp2: (s, None, None),
            is_spotify_running_fn=lambda: True,
            send_key_fn=lambda _k: None,
            uri_launch_fn=lambda _u: None,
            sleep_fn=lambda s, cc=c2: cc.__setitem__(0, cc[0] + s),
            time_fn=lambda cc=c2: cc[0],
            diag_fn=lambda _s: None,
            env_getter=lambda k: "cid" if k == "SPOTIFY_CLIENT_ID" else None,
            wait_ack_fn=lambda a=acks2, cc=c2: a.append(cc[0]),
        )
        m2.find_spotify_app = lambda: AppEntry(name="Spotify", kind="uri", target="spotify:")  # type: ignore[method-assign]
        m2._get_spotify_client = lambda open_browser=False, s=sp2: (s, None, None)  # type: ignore[method-assign]
        res2 = m2.play_music(query="One Of The Girls")
        assert res2.success is True
        assert acks2 == []
