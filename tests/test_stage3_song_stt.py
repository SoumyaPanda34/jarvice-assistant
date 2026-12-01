"""Stage 3 tests: dual-STT (base.en CPU + GPU song pass), guardrails, idle/hibernate unload, offline mode, and forget song memory."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import (
    STTResult,
    SongSTT,
    WhisperSTT,
    validate_song_transcript,
)
from jarvice.audio.tts import TTSEngine, TTSResult
from jarvice.brain.session import run_voice_session
from jarvice.config import SongSTTConfig, load_config
from jarvice.main import build_router, build_song_stt, get_build_stamp
from jarvice.net import ConnectivityTracker, default_connectivity_probe
from jarvice.tools.apps import AppEntry, AppManager
from jarvice.tools.basics import get_weather, register_basic_tools, web_search
from jarvice.tools.media import MediaManager, TrackCandidate, register_media_tools
from tests.test_stage1_ranking import Stage1FakeSpotify


def _speech_capture(amp: float = 0.2, n_samples: int = 1600) -> CaptureResult:
    t = np.arange(n_samples, dtype=np.float32) / 16000.0
    audio = (amp * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    return CaptureResult(
        audio=audio,
        sample_rate=16000,
        duration_s=n_samples / 16000.0,
        peak_rms=amp * 0.7,
        vad_stopped_at=1.0,
        last_speech_at=0.95,
    )


def _silence_capture(n_samples: int = 1600) -> CaptureResult:
    return CaptureResult(
        audio=np.zeros(n_samples, dtype=np.float32),
        sample_rate=16000,
        duration_s=n_samples / 16000.0,
        peak_rms=0.0,
        vad_stopped_at=1.0,
        last_speech_at=0.95,
    )


def _make_stage3_env(
    tmp_path: Path,
    sp: Stage1FakeSpotify | None = None,
    network: ConnectivityTracker | None = None,
):
    cfg = load_config()
    cfg.data_dir = tmp_path / "data"
    cfg.logs_dir = tmp_path / "logs"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    cfg.music.aliases = {}
    cfg.music.spotify_client_id = "public-test-client-id"
    cfg.music.device_wait_s = 0.1
    (cfg.data_dir / "spotify_token").write_text('{"access_token": "tok"}', encoding="utf-8")

    apps = AppManager(
        data_dir=cfg.data_dir,
        logs_dir=cfg.logs_dir,
        apps_cfg=cfg.apps,
        launch_fn=lambda _e: None,
    )
    apps.set_apps(
        [
            AppEntry(name="Spotify", kind="uwp", target="Spotify!App", exe_hint="spotify"),
            AppEntry(name="Chrome", kind="exe", target="chrome.exe", exe_hint="chrome"),
        ]
    )

    spotify = sp if sp is not None else Stage1FakeSpotify()
    media = MediaManager(
        data_dir=cfg.data_dir,
        app_manager=apps,
        music_cfg=cfg.music,
        send_key_fn=lambda _vk: None,
        uri_launch_fn=lambda _uri: None,
        browser_open_fn=lambda _url: True,
        spotify_client_factory=lambda **_kw: spotify,
        yt_search_fn=lambda q, limit: [TrackCandidate(title=q, url="https://yt/1", provider="youtube")],
        is_spotify_running_fn=lambda: True,
        sleep_fn=lambda _s: None,
        env_getter=lambda _k: None,
        diag_fn=lambda _line: None,
        network=network,
    )
    registry, context, router = build_router(cfg, app_manager=apps, media_manager=media)
    return cfg, media, router, spotify


def _make_loaded_song_stt(
    cfg_song: SongSTTConfig,
    media: MediaManager,
    transcribe_fn,
    cuda_ok: tuple[bool, str] = (True, "ok"),
    print_fn=lambda _s: None,
) -> tuple[SongSTT, list[tuple]]:
    created: list[tuple] = []

    class FakeModel:
        def __init__(self, model_name, device, compute_type, cpu_threads=4):
            created.append((model_name, device, compute_type))

        def transcribe(self, audio, **kwargs):
            return transcribe_fn(audio, kwargs)

    song_stt = SongSTT(
        cfg_song,
        model_factory=FakeModel,
        known_artists_provider=media.store.get_known_artist_names,
        known_titles_provider=media.store.get_known_title_norms,
        print_fn=print_fn,
    )
    with patch("jarvice.audio.stt.detect_cuda_runtime", return_value=cuda_ok):
        song_stt._load_sync()
    return song_stt, created


def test_stage3_config_defaults_and_live_base_en_vad_silence(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg.stt.model == "base.en"
    assert cfg.stt.device == "cpu"
    assert cfg.stt.compute_type == "int8"
    assert cfg.stt.vad_filter is True

    assert cfg.song_stt.enabled is True
    assert cfg.song_stt.model == "large-v3-turbo"
    assert cfg.song_stt.device == "cuda"
    assert cfg.song_stt.compute_type == "int8_float16"
    assert cfg.song_stt.idle_unload_s == 600.0
    assert cfg.song_stt.preload_at_startup is True
    assert cfg.song_stt.timeout_s == 3.0

    # Config-only switching to small or off works cleanly
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "song_stt_enabled: false\nsong_stt_model: small\nsong_stt_timeout_s: 2.0\n",
        encoding="utf-8",
    )
    cfg2 = load_config(custom)
    assert cfg2.song_stt.enabled is False
    assert cfg2.song_stt.model == "small"
    assert cfg2.song_stt.timeout_s == 2.0

    # Real WhisperSTT live base.en passes vad_filter=True and returns "" on pure silence
    seen_kwargs: dict = {}

    class SpyBaseModel:
        def __init__(self, *a, **kw):
            pass

        def transcribe(self, audio, **kwargs):
            seen_kwargs.update(kwargs)
            if float(np.max(np.abs(audio))) < 0.01 and kwargs.get("vad_filter"):
                return [], SimpleNamespace(language="en")
            return [SimpleNamespace(text="hallucination")], SimpleNamespace(language="en")

    stt = WhisperSTT(cfg.stt, model_factory=SpyBaseModel)
    res = stt.transcribe(np.zeros(16000, dtype=np.float32), sample_rate=16000)
    assert seen_kwargs["vad_filter"] is True
    assert res.text == ""


def test_session_turbo_ready_and_chosen_over_misheard_base_plus_please_mishear(tmp_path: Path) -> None:
    tauba = {
        "id": "tt1",
        "uri": "spotify:track:tt1",
        "name": "Tauba Tauba",
        "artists": [{"name": "Karan Aujla"}],
        "album": {"name": "Bad Newz", "album_type": "album"},
        "popularity": 88,
    }
    sp = Stage1FakeSpotify(
        tracks_by_query={
            "toba toba": [],
            'track:"toba toba"': [],
            "Toba Toba": [],
            'track:"Toba Toba"': [],
            "tauba tauba": [tauba],
            'track:"tauba tauba"': [tauba],
            "track:Tauba Tauba artist:Karan Aujla": [tauba],
            "Tauba Tauba Karan Aujla": [tauba],
        }
    )
    cfg, media, router, _ = _make_stage3_env(tmp_path, sp)
    song_stt, _ = _make_loaded_song_stt(
        cfg.song_stt,
        media,
        lambda _audio, _kw: (
            [SimpleNamespace(text="Tauba Tauba by Karan Aujla", no_speech_prob=0.05, avg_logprob=-0.2)],
            None,
        ),
    )

    caps = [_speech_capture(), None]
    base_texts = ["please Toba Toba"]  # tests existing please/plays/plate mishear rule triggers song pass
    spoken: list[str] = []
    timings: list[str] = []

    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps.pop(0),
        transcribe_fn=lambda _c: STTResult(text=base_texts.pop(0), language="en", elapsed_s=0.9, audio_duration_s=0.1),
        speak_fn=lambda t: spoken.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=song_stt,
        stage_log_fn=timings.append,
    )
    assert sp.playback_calls == [("pc_dev", ["spotify:track:tt1"])]
    assert spoken == ["Playing Tauba Tauba by Karan Aujla, boss!"]
    assert any("[stt base.en 0.90s | turbo " in line and "rank " in line and "spotify " in line for line in timings)


def test_session_turbo_not_ready_uses_base_and_continues_loading_in_background(tmp_path: Path) -> None:
    star = {"id": "sb1", "uri": "spotify:track:sb1", "name": "Starboy", "artists": [{"name": "The Weeknd"}], "popularity": 90}
    sp = Stage1FakeSpotify(default_tracks=[star])
    cfg, media, router, _ = _make_stage3_env(tmp_path, sp)
    gate = threading.Event()
    load_started = threading.Event()

    class SlowLoadModel:
        def __init__(self, *_a, **_kw):
            load_started.set()
            gate.wait(timeout=2.0)

        def transcribe(self, *_a, **_kw):
            return [SimpleNamespace(text="Starboy", no_speech_prob=0.0, avg_logprob=-0.1)], None

    song_stt = SongSTT(cfg.song_stt, model_factory=SlowLoadModel)
    caps = [_speech_capture(), None]
    spoken: list[str] = []
    with patch("jarvice.audio.stt.detect_cuda_runtime", return_value=(True, "ok")):
        run_voice_session(
            router=router,
            listen_fn=lambda *_a, **_kw: caps.pop(0),
            transcribe_fn=lambda _c: STTResult(text="play Starboy", language="en", elapsed_s=0.5, audio_duration_s=0.1),
            speak_fn=lambda t: spoken.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
            sleep_fn=lambda _s: None,
            song_stt=song_stt,
        )
        assert spoken == ["Playing Starboy by The Weeknd, boss!"]
        assert load_started.wait(timeout=1.0)
        gate.set()
        for _ in range(40):
            if song_stt.is_loaded():
                break
            time.sleep(0.02)
        assert song_stt.is_loaded() is True


def test_session_turbo_over_timeout_falls_back_to_base(tmp_path: Path) -> None:
    bl = {"id": "bl1", "uri": "spotify:track:bl1", "name": "Blinding Lights", "artists": [{"name": "The Weeknd"}], "popularity": 90}
    sp = Stage1FakeSpotify(default_tracks=[bl])
    cfg, media, router, _ = _make_stage3_env(tmp_path, sp)
    cfg.song_stt.timeout_s = 0.08
    release = threading.Event()

    def slow_tx(_audio, _kw):
        release.wait(timeout=1.5)
        return [SimpleNamespace(text="Wrong Track", no_speech_prob=0.0, avg_logprob=-0.1)], None

    song_stt, _ = _make_loaded_song_stt(cfg.song_stt, media, slow_tx)
    caps = [_speech_capture(), None]
    spoken: list[str] = []
    timings: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps.pop(0),
        transcribe_fn=lambda _c: STTResult(text="play Blinding Lights", language="en", elapsed_s=0.4, audio_duration_s=0.1),
        speak_fn=lambda t: spoken.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=song_stt,
        stage_log_fn=timings.append,
    )
    release.set()
    assert sp.playback_calls == [("pc_dev", ["spotify:track:bl1"])]
    assert spoken == ["Playing Blinding Lights by The Weeknd, boss!"]
    assert any("(timeout)" in line for line in timings)


def test_awaiting_song_goes_straight_to_turbo_and_normal_command_never_touches_turbo(tmp_path: Path) -> None:
    ktn = {"id": "kt1", "uri": "spotify:track:kt1", "name": "Kangna Tera Ni", "artists": [{"name": "Dr Zeus"}], "popularity": 80}
    sp = Stage1FakeSpotify(default_tracks=[ktn])
    cfg, media, router, _ = _make_stage3_env(tmp_path, sp)
    turbo_calls = {"n": 0}
    base_calls = {"n": 0}

    def turbo_tx(_audio, _kw):
        turbo_calls["n"] += 1
        return [SimpleNamespace(text="Kangna Tera Ni", no_speech_prob=0.0, avg_logprob=-0.1)], None

    song_stt, _ = _make_loaded_song_stt(cfg.song_stt, media, turbo_tx)

    # 1. Normal command -> never touches turbo
    caps_norm = [_speech_capture(), None]
    spoken_norm: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps_norm.pop(0),
        transcribe_fn=lambda _c: STTResult(text="what time is it", language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda t: spoken_norm.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=song_stt,
    )
    assert turbo_calls["n"] == 0
    assert ":" in spoken_norm[0]

    # 2. "play music" -> asks "Which song?" -> reply goes straight to turbo (skips base.en!)
    router.context.reset_conversation()
    caps_song = [_speech_capture(), _speech_capture(), None]
    timings: list[str] = []
    spoken_song: list[str] = []

    def fake_base(_cap):
        base_calls["n"] += 1
        return STTResult(text="play music", language="en", elapsed_s=0.3, audio_duration_s=0.1)

    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps_song.pop(0),
        transcribe_fn=fake_base,
        speak_fn=lambda t: spoken_song.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=song_stt,
        stage_log_fn=timings.append,
    )
    assert base_calls["n"] == 1  # base.en was SKIPPED on awaiting_song!
    assert turbo_calls["n"] == 1
    assert spoken_song == ["Which song, boss?", "Playing Kangna Tera Ni by Dr Zeus."]
    assert any("base.en skip" in line for line in timings)


def test_cuda_unavailable_and_oom_and_disabled_fallbacks(tmp_path: Path) -> None:
    star = {"id": "s1", "uri": "spotify:track:s1", "name": "Starboy", "artists": [{"name": "The Weeknd"}], "popularity": 90}
    sp = Stage1FakeSpotify(default_tracks=[star])
    cfg, media, router, _ = _make_stage3_env(tmp_path, sp)

    # A) song_stt_enabled: false -> loads ZERO GPU models
    cfg_off = load_config().song_stt
    cfg_off.enabled = False
    factory_calls: list[str] = []
    stt_off = SongSTT(cfg_off, model_factory=lambda *a, **kw: factory_calls.append("called"))
    assert stt_off.preload_async() is False
    assert stt_off.state_label() == "disabled"
    assert stt_off.is_loaded() is False
    assert factory_calls == []

    # B) CUDA unavailable -> [song stt: cpu fallback: ...] and base.en keeps working
    printed: list[str] = []
    stt_nocuda, _ = _make_loaded_song_stt(
        cfg.song_stt,
        media,
        lambda *_a: ([], None),
        cuda_ok=(False, "missing cublas64_12.dll"),
        print_fn=printed.append,
    )
    assert stt_nocuda.state_label() == "cpu fallback"
    assert stt_nocuda.is_loaded() is False
    assert any("[song stt: cpu fallback:" in p for p in printed)

    # C) CUDA out-of-memory during transcribe -> unloads & falls back cleanly in voice session
    printed_oom: list[str] = []

    def oom_tx(_audio, _kw):
        raise RuntimeError("CUDA failed with error out of memory")

    stt_oom, _ = _make_loaded_song_stt(cfg.song_stt, media, oom_tx, print_fn=printed_oom.append)
    assert stt_oom.is_loaded() is True
    caps = [_speech_capture(), None]
    spoken: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps.pop(0),
        transcribe_fn=lambda _c: STTResult(text="play Starboy", language="en", elapsed_s=0.3, audio_duration_s=0.1),
        speak_fn=lambda t: spoken.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=stt_oom,
    )
    assert stt_oom.state_label() == "cpu fallback"
    assert stt_oom.is_loaded() is False
    assert any("[song stt: cpu fallback:" in p for p in printed_oom)
    assert spoken == ["Playing Starboy by The Weeknd, boss!"]


def test_guardrails_silence_repeated_artist_only_both_agree_and_window_junk(tmp_path: Path) -> None:
    cfg, media, router, sp = _make_stage3_env(
        tmp_path,
        Stage1FakeSpotify(
            default_tracks=[
                {"id": "sb", "uri": "spotify:track:sb", "name": "Starboy", "artists": [{"name": "The Weeknd"}], "popularity": 90}
            ]
        ),
    )
    media.store.upsert_library_tracks(
        [{"id": "sb", "uri": "spotify:track:sb", "name": "Starboy", "artists": [{"name": "The Weeknd"}], "popularity": 90}],
        source_tag="top",
    )

    # Direct guardrail checks: low confidence / repeated / artist-only / silence
    assert validate_song_transcript("Nanku", np.zeros(800, dtype=np.float32))[0] is False
    assert validate_song_transcript("Starboy", np.ones(800, dtype=np.float32) * 0.2, no_speech_probs=[0.8])[0] is False
    assert validate_song_transcript("Starboy", np.ones(800, dtype=np.float32) * 0.2, avg_logprobs=[-1.4])[0] is False
    assert validate_song_transcript("Kangna Kangna Kangna Kangna", np.ones(800, dtype=np.float32) * 0.2)[0] is False
    assert validate_song_transcript(
        "The Weeknd",
        np.ones(800, dtype=np.float32) * 0.2,
        known_artists={"the weeknd"},
        known_titles={"starboy"},
        check_artist_only=True,
    )[0] is False

    # 1. Silence with invented text + repeated-word text + artist-only text via run_voice_session
    # A) Silence with invented text ("play Nanku" on zero-energy clip -> rejected -> asks "Which song?")
    stt_sil, _ = _make_loaded_song_stt(
        cfg.song_stt,
        media,
        lambda _a, _k: ([SimpleNamespace(text="Nanku", no_speech_prob=0.85, avg_logprob=-1.5)], None),
    )
    caps = [_silence_capture(), None]
    spoken: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps.pop(0),
        transcribe_fn=lambda _c: STTResult(text="play Nanku", language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda t: spoken.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=stt_sil,
    )
    assert sp.playback_calls == []
    assert spoken == ["Which song, boss?", "No problem."]

    # B) Repeated-word turbo falls back to valid base.en ("play Starboy")
    router.context.reset_conversation()
    stt_rep, _ = _make_loaded_song_stt(
        cfg.song_stt,
        media,
        lambda _a, _k: ([SimpleNamespace(text="la la la la", no_speech_prob=0.0, avg_logprob=-0.2)], None),
    )
    caps_rep = [_speech_capture(), None]
    spoken_rep: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps_rep.pop(0),
        transcribe_fn=lambda _c: STTResult(text="play Starboy", language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda t: spoken_rep.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=stt_rep,
    )
    assert spoken_rep == ["Playing Starboy by The Weeknd, boss!"]

    # C) Artist-only text ("play The Weeknd") resolves against music.db and plays top library track in Phase 3c
    router.context.reset_conversation()
    sp.playback_calls.clear()
    stt_art, _ = _make_loaded_song_stt(
        cfg.song_stt,
        media,
        lambda _a, _k: ([SimpleNamespace(text="The Weeknd", no_speech_prob=0.0, avg_logprob=-0.1)], None),
    )
    caps_art = [_speech_capture(), None]
    spoken_art: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps_art.pop(0),
        transcribe_fn=lambda _c: STTResult(text="play The Weeknd", language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda t: spoken_art.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=stt_art,
    )
    assert sp.playback_calls == [("pc_dev", ["spotify:track:sb"])]
    assert spoken_art == ["Playing Starboy by The Weeknd, boss!"]

    # D) Both passes agreeing ("play Starboy" == "Starboy") skips extra comparison and plays
    router.context.reset_conversation()
    sp.searches.clear()
    stt_agree, _ = _make_loaded_song_stt(
        cfg.song_stt,
        media,
        lambda _a, _k: ([SimpleNamespace(text="Starboy", no_speech_prob=0.0, avg_logprob=-0.1)], None),
    )
    caps_ag = [_speech_capture(), None]
    spoken_ag: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps_ag.pop(0),
        transcribe_fn=lambda _c: STTResult(text="play Starboy", language="en", elapsed_s=0.2, audio_duration_s=0.1),
        speak_fn=lambda t: spoken_ag.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
        song_stt=stt_agree,
    )
    assert spoken_ag == ["Playing Starboy by The Weeknd, boss!"]

    # E) Junk in conversation window & awaiting_song: "Mmm", "Okay.", "Alright, let's go.", "Go ahead."
    for junk in ("Mmm", "Okay.", "Alright, let's go.", "Go ahead."):
        router.context.reset_conversation()
        # First turn opens window ("what time is it"), second turn is junk (ignored silently without Sorry), third None closes cleanly
        w_caps = [_speech_capture(), _speech_capture(), None]
        w_tx = ["what time is it", junk]
        w_spoken: list[str] = []
        run_voice_session(
            router=router,
            listen_fn=lambda *_a, **_kw: w_caps.pop(0),
            transcribe_fn=lambda _c: STTResult(text=w_tx.pop(0), language="en", elapsed_s=0.1, audio_duration_s=0.1),
            speak_fn=lambda t: w_spoken.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
            sleep_fn=lambda _s: None,
        )
        assert len(w_spoken) == 1  # junk was ignored silently in conversation window

        # Same junk in awaiting_song re-asks "Which song, boss?" instead of searching
        router.context.reset_conversation()
        sp.searches.clear()
        a_caps = [_speech_capture(), _speech_capture(), None]
        a_tx = ["play a song", junk]
        a_spoken: list[str] = []
        run_voice_session(
            router=router,
            listen_fn=lambda *_a, **_kw: a_caps.pop(0),
            transcribe_fn=lambda _c: STTResult(text=a_tx.pop(0), language="en", elapsed_s=0.1, audio_duration_s=0.1),
            speak_fn=lambda t: a_spoken.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
            sleep_fn=lambda _s: None,
        )
        assert a_spoken == ["Which song, boss?", "Which song, boss?", "No problem."]
        assert sp.searches == []


def test_idle_unload_then_lazy_reload_and_forget_song_memory(tmp_path: Path) -> None:
    bl = {"id": "bl1", "uri": "spotify:track:bl1", "name": "Blinding Lights", "artists": [{"name": "The Weeknd"}], "popularity": 90}
    sp = Stage1FakeSpotify(default_tracks=[bl])
    cfg, media, router, _ = _make_stage3_env(tmp_path, sp)
    cfg.song_stt.idle_unload_s = 10.0

    # Save a song memory entry and clear it with "forget song memory"
    media.store.save_memory("blinding", "spotify:track:bl1", "bl1", "Blinding Lights", "The Weeknd")
    assert media.store.get_memory("blinding") is not None
    caps_mem = [_speech_capture(), None]
    spoken_mem: list[str] = []
    run_voice_session(
        router=router,
        listen_fn=lambda *_a, **_kw: caps_mem.pop(0),
        transcribe_fn=lambda _c: STTResult(text="forget song memory", language="en", elapsed_s=0.1, audio_duration_s=0.1),
        speak_fn=lambda t: spoken_mem.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
        sleep_fn=lambda _s: None,
    )
    assert "cleared" in spoken_mem[0].lower()
    assert media.store.get_memory("blinding") is None

    # Idle unload -> lazy reload on next song request
    load_count = {"n": 0}
    gate = threading.Event()

    class ReloadableModel:
        def __init__(self, *_a, **_kw):
            load_count["n"] += 1
            if load_count["n"] >= 2:
                gate.wait(timeout=2.0)

        def transcribe(self, *_a, **_kw):
            return [SimpleNamespace(text="Blinding Lights", no_speech_prob=0.0, avg_logprob=-0.1)], None

    stt = SongSTT(cfg.song_stt, model_factory=ReloadableModel)
    with patch("jarvice.audio.stt.detect_cuda_runtime", return_value=(True, "ok")):
        stt._load_sync()
        assert stt.is_loaded() is True
        assert stt.maybe_unload_if_idle(now=stt.last_used_at + 15.0) is True
        assert stt.is_loaded() is False
        assert stt.state_label() == "unloaded"

        # Next play request gets base.en immediately while lazy reload starts in background
        router.context.reset_conversation()
        caps_rel = [_speech_capture(), None]
        spoken_rel: list[str] = []
        run_voice_session(
            router=router,
            listen_fn=lambda *_a, **_kw: caps_rel.pop(0),
            transcribe_fn=lambda _c: STTResult(text="play Blinding Lights", language="en", elapsed_s=0.2, audio_duration_s=0.1),
            speak_fn=lambda t: spoken_rel.append(t) or TTSResult("fake", 0.01, 1.0, 0.01),
            sleep_fn=lambda _s: None,
            song_stt=stt,
        )
        assert spoken_rel == ["Playing Blinding Lights by The Weeknd, boss!"]
        gate.set()
        for _ in range(40):
            if stt.is_loaded():
                break
            time.sleep(0.02)
        assert stt.is_loaded() is True and load_count["n"] == 2
        assert stt.unload() is True and stt.is_loaded() is False


def test_connectivity_probe_two_hosts_timeout_15s() -> None:
    calls: list[tuple[tuple[str, int], float]] = []

    def fake_connect_first_ok(addr: tuple[str, int], timeout: float):
        calls.append((addr, timeout))
        return object()

    assert default_connectivity_probe(connect_fn=fake_connect_first_ok) is True
    assert len(calls) == 1
    assert calls[0][1] == 1.5

    calls.clear()

    def fake_connect_second_ok(addr: tuple[str, int], timeout: float):
        calls.append((addr, timeout))
        if addr[0] == "1.1.1.1":
            raise OSError("first unreachable")
        return object()

    assert default_connectivity_probe(connect_fn=fake_connect_second_ok) is True
    assert [c[0] for c in calls] == [("1.1.1.1", 443), ("8.8.8.8", 443)]
    assert all(c[1] == 1.5 for c in calls)

    calls.clear()

    def fake_connect_both_fail(addr: tuple[str, int], timeout: float):
        calls.append((addr, timeout))
        raise TimeoutError("timed out")

    assert default_connectivity_probe(connect_fn=fake_connect_both_fail) is False
    assert len({c[0][0] for c in calls}) == 2


def test_offline_mode_tts_immediate_and_network_tools_vs_offline_commands(tmp_path: Path) -> None:
    now = {"t": 500.0}
    net_ok = {"ok": True}
    prints: list[str] = []
    tracker = ConnectivityTracker(
        ttl_s=60.0,
        probe_fn=lambda: net_ok["ok"],
        time_fn=lambda: now["t"],
        print_fn=prints.append,
    )
    starboy = {
        "id": "t_starboy",
        "name": "Starboy",
        "uri": "spotify:track:t_starboy",
        "artists": [{"name": "The Weeknd"}],
        "popularity": 92,
        "album": {"name": "Starboy"},
    }
    sp_fake = Stage1FakeSpotify(default_tracks=[starboy])
    cfg, media, router, sp = _make_stage3_env(tmp_path, sp_fake, network=tracker)
    tts = TTSEngine(cfg.tts, network=tracker)

    def _run_turn(cmd: str) -> tuple[str, TTSResult]:
        router.context.reset_conversation()
        caps = [_speech_capture(), None]
        tx_q = [cmd]
        spoken_res: list[TTSResult] = []
        spoken_text: list[str] = []

        def _speak(text: str) -> TTSResult:
            spoken_text.append(text)
            res = tts.speak(text)
            spoken_res.append(res)
            return res

        run_voice_session(
            router=router,
            listen_fn=lambda *_a, **_kw: caps.pop(0),
            transcribe_fn=lambda _c: STTResult(text=tx_q.pop(0), language="en", elapsed_s=0.1, audio_duration_s=0.1),
            speak_fn=_speak,
            sleep_fn=lambda _s: None,
        )
        return spoken_text[0], spoken_res[0]

    def _fake_http_get_json(url: str, headers=None, timeout: float = 8.0):
        if "geocoding-api" in url:
            return {"results": [{"name": "Mumbai", "country": "India", "latitude": 19.07, "longitude": 72.87}]}
        return {"current": {"temperature_2m": 31.0, "apparent_temperature": 35.0, "weather_code": 0, "wind_speed_10m": 12.0}}

    with (
        patch("jarvice.audio.tts.TTSEngine._speak_streaming_online") as m_on,
        patch.object(tts, "synthesize_offline", return_value=(np.zeros(400, dtype=np.float32), 22050)),
        patch.object(tts, "_play_samples", return_value=1.0),
        patch("jarvice.tools.basics.default_network", tracker),
        patch("jarvice.tools.basics._http_get_json", side_effect=_fake_http_get_json),
    ):
        # 1. Transient edge-tts failure while probe online: pyttsx3 once, next turn still tries edge-tts;
        # 3 consecutive failed turns trigger 60s tts_degraded (while tools keep running!)
        m_on.side_effect = [
            TimeoutError("edge timeout 1"), TimeoutError("edge timeout 2"),
            TimeoutError("edge timeout 3"), TimeoutError("edge timeout 4"),
            TimeoutError("edge timeout 5"), TimeoutError("edge timeout 6"),
        ]
        reply_sp, tts_sp = _run_turn("play Starboy")
        assert tts_sp.backend == "pyttsx3"
        assert m_on.call_count == 2
        assert tracker.is_tts_degraded() is False
        assert tracker.is_network_offline() is False
        assert "Starboy" in reply_sp
        assert len(sp.searches) >= 1 and len(sp.playback_calls) == 1

        _run_turn("what time is it")
        _run_turn("what time is it")
        assert m_on.call_count == 6
        assert tracker.is_tts_degraded() is True
        assert tracker.is_network_offline() is False

        # Next turn within 60s of tts_degraded: speaks pyttsx3 immediately (no extra edge-tts call) & weather STILL runs
        now["t"] = 515.0
        reply_wx, tts_wx = _run_turn("what is the weather in Mumbai")
        assert tts_wx.backend == "pyttsx3"
        assert m_on.call_count == 6
        assert "Mumbai" in reply_wx and "31" in reply_wx

        # 2. Recovery of TTS after 60s -> edge-tts resumes automatically
        now["t"] = 576.0
        m_on.side_effect = [(0.1, 1.0)]
        reply_rec, tts_rec = _run_turn("what time is it")
        assert tts_rec.backend == "edge-tts(stream)"
        assert tracker.is_tts_degraded() is False
        assert m_on.call_count == 7

        # 3. Probe says offline when edge-tts fails -> skip retry immediately (1 call), network_offline=True
        net_ok["ok"] = False
        m_on.side_effect = [ConnectionError("no net")]
        reply_off_tts, tts_off = _run_turn("what time is it")
        assert tts_off.backend == "pyttsx3"
        assert m_on.call_count == 8  # single attempt only; retry skipped because probe returned False
        assert tracker.is_network_offline() is True
        assert "[offline mode]" in prints

        # While network_offline: Spotify, YouTube, weather, web search -> "I'm offline, boss" & pyttsx3 immediately
        searches_before = len(sp.searches)
        for cmd in ("play Starboy", "play Starboy on YouTube", "what is the weather in Mumbai", "search for cats"):
            reply_net, tts_net = _run_turn(cmd)
            assert reply_net == "I'm offline, boss"
            assert tts_net.backend == "pyttsx3"
        assert len(sp.searches) == searches_before
        assert m_on.call_count == 8

        # Offline commands still keep working cleanly while network_offline
        for cmd in ("what time is it", "pause", "open Chrome"):
            router.context.reset_conversation()
            res = router.handle(cmd)
            assert res.success is True and "offline" not in res.reply.lower()

        # 4. After 60s when internet returns -> edge-tts AND Spotify/weather recover cleanly
        net_ok["ok"] = True
        now["t"] = 637.0
        media.clear_search_cache()
        m_on.side_effect = [(0.1, 1.0), (0.1, 1.0)]
        reply_back_sp, tts_back_sp = _run_turn("play Starboy")
        assert tts_back_sp.backend == "edge-tts(stream)"
        assert "Starboy" in reply_back_sp
        assert len(sp.searches) > searches_before

        reply_back_wx, tts_back_wx = _run_turn("what is the weather in Mumbai")
        assert tts_back_wx.backend == "edge-tts(stream)"
        assert "Mumbai" in reply_back_wx

        # 5. If a tool's real network call fails with a connection error while online, report offline immediately
        with patch.object(sp, "search", side_effect=ConnectionError("socket dropped")):
            reply_drop, _ = _run_turn("play Blinding Lights")
        assert reply_drop == "I'm offline, boss"
        assert tracker.is_network_offline() is True

    # Build stamp still works cleanly
    stamp = get_build_stamp(Path(r"C:\Users\user!\Desktop\jarvice"))
    assert "v0.1.0" in stamp and "src_mtime=" in stamp


def test_base_en_vad_filter_keeps_short_04s_utterances() -> None:
    cfg = load_config()
    assert cfg.stt.vad_filter is True
    stt = WhisperSTT(cfg.stt)
    tts = TTSEngine(cfg.tts)

    # Pure 1.0 s silence must still yield empty string under live vad_filter=True
    silent = stt.transcribe(np.zeros(16000, dtype=np.float32))
    assert silent.text == ""

    # Short ~0.4 s spoken single words must NOT be dropped by live base.en VAD settings
    for word in ("yes", "no", "pause", "stop"):
        wav, sr = tts.synthesize_offline(word)
        if sr != 16000:
            x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False)
            x_new = np.linspace(0.0, 1.0, max(1, int(round(len(wav) * 16000.0 / sr))), endpoint=False)
            wav = np.interp(x_new, x_old, wav).astype(np.float32)
        nz = np.where(np.abs(wav) > 0.015)[0]
        assert len(nz) > 0
        speech = wav[nz[0] : nz[-1] + 1][:6400]  # <= 0.40 s speech core
        clip = np.concatenate([np.zeros(800, dtype=np.float32), speech, np.zeros(800, dtype=np.float32)])
        res = stt.transcribe(clip)
        norm = res.text.lower().strip(".,!? ")
        assert word in norm, f"short 0.4s utterance {word!r} was dropped or misread as {res.text!r}"
