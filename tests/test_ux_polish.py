"""Live-test UX polish: Siri-style wake acks + chime, bare 'in/on Spotify' leak, idle after playback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jarvice.audio import chime as chime_mod
from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.context import WAKE_ACK_POOL, render_wake_ack_phrases
from jarvice.brain.intents import is_bare_spotify_mention
from jarvice.brain.session import run_voice_session
from jarvice.config import JarviceConfig, load_config
from jarvice.main import (
    build_router,
    normalize_wake_ack_mode,
    perform_wake_ack,
    prewarm_wake_acks,
    wake_ack_phrases,
)
from jarvice.paths import AppPaths
from test_phase3b_media import FakeSpotifyClient, _make_stack

LEGACY_FILLERS = ("Mm-hm?", "Hmm?", "Ahh, yes?")


# ---------------------------------------------------------------------------
# 1. Wake acknowledgements
# ---------------------------------------------------------------------------


def test_default_wake_acks_are_siri_style_without_robotic_fillers() -> None:
    assert list(WAKE_ACK_POOL) == ["Uh-huh?", "Yeah?", "What's up?", "I'm here.", "Yes, boss?", "Go ahead."]
    assert not set(LEGACY_FILLERS) & set(WAKE_ACK_POOL)
    cfg = JarviceConfig()
    assert wake_ack_phrases(cfg) == list(WAKE_ACK_POOL)
    assert render_wake_ack_phrases(["Yes, {title}?", "  ", "Yes, {title}?"], "Sir!") == ["Yes, Sir?"]
    assert render_wake_ack_phrases([], "boss!") == list(WAKE_ACK_POOL)


def _paths(tmp_path: Path, cfg_text: str, user_text: str | None = None) -> AppPaths:
    app = tmp_path / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / "config.yaml").write_text(cfg_text, encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    if user_text is not None:
        (data / "user_config.yaml").write_text(user_text, encoding="utf-8")
    return AppPaths(app_dir=app, resource_dir=app, data_dir=data, logs_dir=data / "logs",
                    models_dir=app / "models", default_config_path=app / "config.yaml")


def test_wake_ack_phrases_and_mode_configurable_with_user_override(tmp_path: Path) -> None:
    base = 'assistant:\n  user_title: "boss"\nwake_word:\n  wake_ack: "speech"\n  wake_ack_phrases: ["Yeah?", "Yes, {title}?"]\n'
    cfg = load_config(paths=_paths(tmp_path, base))
    assert wake_ack_phrases(cfg) == ["Yeah?", "Yes, boss?"]

    user = 'assistant:\n  user_title: "Captain!"\nwake_ack_mode: "chime+speech"\nwake_ack_phrases:\n  - "I\'m here."\n  - "Yes, {title}?"\n'
    cfg2 = load_config(paths=_paths(tmp_path, base, user))
    assert wake_ack_phrases(cfg2) == ["I'm here.", "Yes, Captain?"]  # user list replaces, title filled
    assert normalize_wake_ack_mode(cfg2.wake_word.wake_ack) == "both"

    nested = 'wake_word:\n  wake_ack_mode: chime\n  wake_ack_phrases: []\n'
    cfg3 = load_config(paths=_paths(tmp_path / "n", nested))
    assert normalize_wake_ack_mode(cfg3.wake_word.wake_ack) == "chime"
    assert wake_ack_phrases(cfg3) == list(WAKE_ACK_POOL)  # empty list -> defaults

    for raw, want in (("speech", "speech"), ("chime", "chime"), ("chime+speech", "both"), ("Speech + Chime", "both"),
                      ("both", "both"), ("none", "none"), ("garbage", "speech"), (None, "speech")):
        assert normalize_wake_ack_mode(raw) == want


def test_shipped_config_lists_siri_style_ack_defaults() -> None:
    from jarvice.config import PROJECT_ROOT
    import yaml

    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert raw["wake_word"]["wake_ack_phrases"] == ["Uh-huh?", "Yeah?", "What's up?", "I'm here.", "Yes, {title}?", "Go ahead."]
    assert raw["audio"]["idle_after_playback"] is True


class _FakeListener:
    def __init__(self) -> None:
        self.paused = 0

    def pause(self) -> None:
        self.paused += 1


class _FakeTTS:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.prewarmed: list[list[str]] = []

    def speak(self, text: str, **_kw) -> TTSResult:
        self.events.append(f"speak:{text}")
        return TTSResult("fake", 0.0, 0.0, 0.0)

    def prewarm_phrases(self, phrases: list[str], wait_timeout_s: float | None = None) -> None:
        self.prewarmed.append(list(phrases))


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("chime", ["chime"]),
        ("speech", ["speak:Yes, boss?"]),
        ("chime+speech", ["chime", "speak:Yes, boss?"]),
        ("both", ["chime", "speak:Yes, boss?"]),
        ("none", []),
    ],
)
def test_wake_ack_modes_order_and_boss_flag(tmp_path: Path, mode: str, expected: list[str]) -> None:
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.wake_word.wake_ack = mode
    cfg.wake_word.wake_ack_phrases = ["Yes, {title}?"]
    _, _, router = build_router(cfg)
    events: list[str] = []
    listener = _FakeListener()
    out = perform_wake_ack(cfg, listener, _FakeTTS(events), router,
                           chime_fn=lambda **_kw: events.append("chime"), sleep_fn=lambda _s: None)
    assert events == expected
    assert listener.paused == 1  # detector paused before any sound
    assert out == ("Yes, boss?" if "speak:Yes, boss?" in expected else None)
    assert router.context.addressed_boss is ("speak:Yes, boss?" in expected)

    cfg.wake_word.wake_ack_phrases = ["Yeah?"]
    router.context.reset_conversation()
    events.clear()
    perform_wake_ack(cfg, listener, _FakeTTS(events), router,
                     chime_fn=lambda **_kw: events.append("chime"), sleep_fn=lambda _s: None)
    assert router.context.addressed_boss is False


def test_prewarm_uses_configured_ack_list_and_skips_chime_only(tmp_path: Path) -> None:
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.wake_word.wake_ack_phrases = ["I'm here.", "Yes, {title}?"]
    tts = _FakeTTS([])
    prewarm_wake_acks(cfg, tts)
    assert tts.prewarmed == [["I'm here.", "Yes, boss?"]]
    cfg.wake_word.wake_ack = "chime"
    tts2 = _FakeTTS([])
    prewarm_wake_acks(cfg, tts2)
    assert tts2.prewarmed == []


def test_siri_chime_is_short_crisp_rising_and_cached(monkeypatch) -> None:
    buf = chime_mod.build_siri_chime()
    sr = chime_mod.CHIME_SAMPLE_RATE
    assert buf.dtype == np.float32 and 0.15 <= buf.size / sr <= 0.25
    assert 0.15 <= float(np.max(np.abs(buf))) <= 0.25  # crisp but never clipping/loud
    assert abs(float(buf[-1])) < 1e-3 and abs(float(buf[0])) < 1e-2  # click-free edges

    def dominant(seg: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
        return float(np.fft.rfftfreq(seg.size, 1.0 / sr)[int(np.argmax(spec))])

    first = dominant(buf[: int(0.05 * sr)])
    last = dominant(buf[int(0.09 * sr): int(0.17 * sr)])
    assert 950 < first < 1150 and 1450 < last < 1700 and last > first  # rising two-tone
    assert chime_mod.build_siri_chime() is buf  # precomputed once (zero synthesis lag)

    import sounddevice as sd

    calls: list[dict] = []
    monkeypatch.setattr(sd, "play", lambda data, **kw: calls.append({"data": data, **kw}))
    chime_mod.play_siri_chime(output_device=3)
    assert len(calls) == 1 and calls[0]["data"] is buf and calls[0]["blocking"] is True and calls[0]["device"] == 3

    monkeypatch.setattr(sd, "play", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("no device")))
    chime_mod.play_siri_chime()  # never raises


# ---------------------------------------------------------------------------
# Session driver with spies for song STT / Spotify prelaunch
# ---------------------------------------------------------------------------


class _SpySongSTT:
    def __init__(self) -> None:
        self.calls = 0

    def is_loaded(self) -> bool:
        return True

    def transcribe_song(self, *_a, **_k):
        self.calls += 1
        raise AssertionError("Pass 2 GPU STT must not run")

    def state_label(self) -> str:
        return "loaded"

    def ensure_loading_async(self, *_a, **_k) -> bool:
        return False


def _drive(env, transcripts: list[str | None], *, song_stt=None, idle_after_playback: bool = True):
    queue = list(transcripts)
    stt_q = [t for t in transcripts if t is not None]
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

    run_voice_session(
        router=env["router"],
        listen_fn=listen,
        transcribe_fn=lambda _c: STTResult(stt_q.pop(0), "en", 0.05, 0.1),
        speak_fn=lambda t: spoken.append(t) or TTSResult("fake", 0.01, 1.0, 0.02),
        sleep_fn=lambda _s: None,
        post_tts_delay_s=0.0,
        status_fn=status.append,
        stage_log_fn=lambda _m: None,
        song_stt=song_stt,
        idle_after_playback=idle_after_playback,
    )
    return spoken, status, listens, queue


# ---------------------------------------------------------------------------
# 2. Bare "in Spotify" / "on Spotify" leak
# ---------------------------------------------------------------------------


def test_bare_spotify_mention_detection() -> None:
    for text in ("in Spotify", "On Spotify.", "Spotify", "in the Spotify app", "Hey Jarvis, on Spotify"):
        assert is_bare_spotify_mention(text), text
    for text in ("play Believer on Spotify", "open Spotify", "search in spotify", "play in Spotify", "turn on Spotify", ""):
        assert not is_bare_spotify_mention(text), text


@pytest.mark.parametrize("phrase", ["in Spotify", "on Spotify", "In Spotify.", "Spotify"])
def test_bare_in_on_spotify_never_searches_or_runs_pass2(tmp_path: Path, phrase: str) -> None:
    env = _make_stack(tmp_path)
    prelaunches: list[str] = []
    env["media"].prelaunch_spotify = lambda: prelaunches.append("prelaunch") or True
    song = _SpySongSTT()
    spoken, _status, _listens, _left = _drive(env, [phrase, None], song_stt=song)
    assert song.calls == 0
    assert prelaunches == []
    assert env["sp"].searches == [] and env["sp"].playback_calls == []
    assert spoken and "say that again" in spoken[0].lower()

    res = env["router"].handle(phrase)
    assert res.is_unmatched and env["sp"].searches == []


def test_spotify_word_alone_is_never_used_as_a_song_query(tmp_path: Path) -> None:
    for idx, phrase in enumerate(("play in Spotify", "play on Spotify", "play spotify")):
        env = _make_stack(tmp_path / f"p{idx}")
        assert env["router"].match(phrase).args.get("query") == ""
        spoken, _s, _l, _q = _drive(env, [phrase, None])
        assert spoken[0] == "Which song, boss?"
        assert env["sp"].searches == []

    # Pending "Which song?" answered with just "on Spotify" -> asks again, no search.
    env = _make_stack(tmp_path / "pending")
    spoken, _s, _l, _q = _drive(env, ["play a song", "on Spotify", None])
    assert spoken[:2] == ["Which song, boss?", "Which song?"]
    assert env["sp"].searches == []
    direct = env["media"].play_music(query="Spotify")
    assert direct.reply == "Which song?" and env["sp"].searches == []


# ---------------------------------------------------------------------------
# 3. Return to idle once music actually starts
# ---------------------------------------------------------------------------


def test_successful_play_returns_to_idle_without_listening_to_the_song(tmp_path: Path) -> None:
    env = _make_stack(tmp_path)
    spoken, status, listens, left = _drive(env, ["play self aware", "don't forget to subscribe", None])
    assert spoken == ["Playing Self Aware by Qveen Herby, boss!"]
    assert "[Music started; returning to idle]" in status
    assert len(listens) == 1  # no follow-up window opened
    assert left == ["don't forget to subscribe", None]  # hallucination never transcribed
    assert env["sp"].playback_calls == [("dev_desktop", ["spotify:track:t_exact"])]


def test_which_song_keeps_listening_then_idles_after_playback(tmp_path: Path) -> None:
    env = _make_stack(tmp_path)
    spoken, status, listens, left = _drive(env, ["play a song", "Self Aware", "what time is it", None])
    assert spoken == ["Which song, boss?", "Playing Self Aware by Qveen Herby."]
    assert len(listens) == 2 and left == ["what time is it", None]
    assert status.count("[Music started; returning to idle]") == 1


def test_youtube_confirmation_keeps_listening_then_idles_after_youtube_plays(tmp_path: Path) -> None:
    unrelated = {"name": "Totally Different Song", "id": "u1", "uri": "spotify:track:u1",
                 "artists": [{"name": "Random"}], "popularity": 50}
    env = _make_stack(tmp_path, spotify_client=FakeSpotifyClient(tracks=[unrelated]))
    spoken, status, listens, left = _drive(env, ["play self aware", "yes", "what time is it", None])
    assert "Should I try YouTube?" in spoken[0]
    assert spoken[1] == "Playing Self Aware (Official) on YouTube."
    assert len(listens) == 2 and left == ["what time is it", None]
    assert "[Music started; returning to idle]" in status
    assert env["opened_urls"] == ["https://www.youtube.com/watch?v=yt1"]


def test_non_music_turns_and_media_keys_keep_the_window_open(tmp_path: Path) -> None:
    env = _make_stack(tmp_path)
    spoken, status, listens, _left = _drive(env, ["what time is it", "pause the music", "thanks", None])
    assert len(spoken) == 3 and "[Music started; returning to idle]" not in status
    assert len(listens) == 3


def test_idle_after_playback_can_be_disabled(tmp_path: Path) -> None:
    env = _make_stack(tmp_path)
    spoken, status, listens, left = _drive(env, ["play self aware", "what time is it", None], idle_after_playback=False)
    assert len(spoken) == 2 and spoken[1].startswith("It's ")
    assert "[Music started; returning to idle]" not in status and left == []
