"""Integration & smoke tests exercising real main.py callbacks, TTS cache, wake ack, and session."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from jarvice.audio.capture import CaptureResult, MicRecorder, VoiceActivityDetector
from jarvice.audio.stt import STTResult, WhisperSTT
from jarvice.audio.tts import TTSEngine, apply_metallic_reverb
from jarvice.audio.wakeword import WakeListener
from jarvice.brain.context import (
    FAREWELL_BYE_POOL_NOBOSS,
    FAREWELL_GENERAL_POOL_NOBOSS,
    FIRST_TIMEOUT_POOL_BOSS,
    FIRST_TIMEOUT_POOL_NOBOSS,
    WAKE_ACK_POOL,
    get_all_prewarm_phrases,
)
from jarvice.brain.session import run_voice_session
from jarvice.config import AudioConfig, JarviceConfig
from jarvice.main import build_router, build_voice_callbacks, run_wake_turn


def _resample_16k(samples: np.ndarray, src_rate: int) -> np.ndarray:
    """Resample 1D float32 audio to 16 kHz mono for CaptureResult."""
    if src_rate == 16000 or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(samples.size * 16000 / float(src_rate))))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


def _synth_capture_result(tts: TTSEngine, spoken_phrase: str) -> CaptureResult:
    """Build a genuine slotted CaptureResult from synthesized speech audio."""
    samples, sr = tts.synthesize_offline(spoken_phrase)
    audio_16k = _resample_16k(samples, sr)
    now = time.perf_counter()
    return CaptureResult(
        audio=audio_16k,
        sample_rate=16000,
        duration_s=audio_16k.size / 16000.0,
        peak_rms=float(np.sqrt(np.mean(np.square(audio_16k)))),
        vad_stopped_at=now,
        last_speech_at=now - 0.80,
    )


def _populate_tts_cache(tts: TTSEngine) -> None:
    """Seed the real TTSEngine cache with metallic-reverb audio for all prewarm phrases."""
    sr = tts.cfg.sample_rate
    t = np.arange(int(sr * 0.15), dtype=np.float32) / sr
    base = apply_metallic_reverb(0.2 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32), sr)
    for phrase in get_all_prewarm_phrases():
        tts._cache_put(phrase, base, sr)


class _FakeSpeakerStream:
    """Drop-in replacement for sounddevice.OutputStream that validates PCM writes silently."""

    def __init__(self, **_kwargs) -> None:
        self.frames_written = 0

    def __enter__(self) -> "_FakeSpeakerStream":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def write(self, data: np.ndarray) -> None:
        assert data.dtype == np.float32
        assert data.ndim == 2 and data.shape[1] == 1
        self.frames_written += data.shape[0]


def test_main_transcribe_with_real_capture_result_and_real_stt(tmp_path: Path) -> None:
    """Run the exact main.py transcribe callback with a real CaptureResult and real WhisperSTT."""
    cfg = JarviceConfig(
        logs_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
    )
    _, _, router = build_router(cfg)
    tts = TTSEngine(cfg.tts)
    stt = WhisperSTT(cfg.stt)
    recorder = MicRecorder(cfg.audio)

    callbacks = build_voice_callbacks(
        cfg=cfg,
        recorder=recorder,
        stt=stt,
        tts=tts,
        router=router,
        force_offline=True,
    )

    capture = _synth_capture_result(tts, "What's the time?")
    stt_res = callbacks.transcribe(capture)

    assert isinstance(stt_res, STTResult)
    assert "time" in stt_res.text.lower()
    assert stt_res.elapsed_s > 0.0
    assert not hasattr(capture, "_stt_elapsed_s")


def test_silence_080s_bridges_mid_sentence_pause() -> None:
    """Verify 0.80s end-silence avoids cutting off a 0.65s mid-sentence pause that 0.55s clips."""
    cfg = AudioConfig(
        sample_rate=16000,
        vad_rms_threshold=0.02,
        vad_noise_multiplier=2.0,
        pre_roll_s=0.12,
        min_speech_s=0.15,
    )
    t = np.arange(480, dtype=np.float32) / 16000.0
    speech = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    silence = np.zeros(480, dtype=np.float32)

    vad_short = VoiceActivityDetector(cfg, block_size=480, silence_duration_s=0.55)
    vad_long = VoiceActivityDetector(cfg, block_size=480, silence_duration_s=0.80)
    blocks = [speech] * 10 + [silence] * 21 + [speech] * 8

    short_stopped_early = False
    for blk in blocks[:31]:
        done, _ = vad_short.process_block(blk)
        if done:
            short_stopped_early = True
            break
    assert short_stopped_early

    long_stopped_early = False
    for blk in blocks:
        done, _ = vad_long.process_block(blk)
        if done:
            long_stopped_early = True
            break
    assert not long_stopped_early


@pytest.mark.parametrize(
    "farewell_phrase",
    [
        "Thank you, Jarvice.",
        "Thanks Jarvis",
        "thank you so much",
        "ok bye Jarvice",
        "that's all for now",
    ],
)
def test_farewell_variants_speak_via_real_tts_cache_and_never_exit_silently(
    tmp_path: Path,
    farewell_phrase: str,
) -> None:
    """Verify every farewell phrase hits the real TTS cache and always speaks a reply."""
    cfg = JarviceConfig(
        logs_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
    )
    _, _, router = build_router(cfg)
    tts = TTSEngine(cfg.tts)
    _populate_tts_cache(tts)
    stt = WhisperSTT(cfg.stt)
    recorder = MicRecorder(cfg.audio)

    callbacks = build_voice_callbacks(
        cfg=cfg,
        recorder=recorder,
        stt=stt,
        tts=tts,
        router=router,
        force_offline=False,
    )

    utterances = iter(["What's the time?", farewell_phrase])
    spoken_backends: list[str] = []
    spoken_texts: list[str] = []

    def _spy_speak(reply: str):
        res = callbacks.speak(reply)
        spoken_backends.append(res.backend)
        spoken_texts.append(reply)
        return res

    with patch("jarvice.audio.tts.sd.OutputStream", side_effect=lambda **kw: _FakeSpeakerStream(**kw)):
        outcome = run_voice_session(
            router=router,
            listen_fn=lambda _t, **_kw: CaptureResult(
                audio=np.zeros(1600, dtype=np.float32),
                sample_rate=16000,
                duration_s=0.1,
                peak_rms=0.05,
                vad_stopped_at=10.0,
                last_speech_at=9.2,
            ),
            transcribe_fn=lambda _c: STTResult(text=next(utterances), language="en", elapsed_s=0.1, audio_duration_s=0.1),
            speak_fn=_spy_speak,
            sleep_fn=lambda _d: None,
            on_turn_fn=callbacks.on_turn,
        )

    assert outcome.turns == 2
    assert len(spoken_texts) == 2
    assert spoken_backends[1] == "edge-tts(cache)"
    if "bye" in farewell_phrase.lower():
        assert spoken_texts[1] in FAREWELL_BYE_POOL_NOBOSS
    else:
        assert spoken_texts[1] in FAREWELL_GENERAL_POOL_NOBOSS


def test_wake_ack_plays_before_listen_pauses_detector_and_never_feeds_stt(tmp_path: Path) -> None:
    """Verify wake ack pauses wake detector, plays from TTS cache before listening, and isn't transcribed."""
    cfg = JarviceConfig(
        logs_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
    )
    cfg.wake_word.wake_ack = "speech"
    _, _, router = build_router(cfg)
    tts = TTSEngine(cfg.tts)
    _populate_tts_cache(tts)
    stt = WhisperSTT(cfg.stt)
    stt.load()
    recorder = MicRecorder(cfg.audio)
    wake_listener = WakeListener(cfg.wake_word, cfg.audio)

    callbacks = build_voice_callbacks(
        cfg=cfg,
        recorder=recorder,
        stt=stt,
        tts=tts,
        router=router,
        force_offline=False,
    )

    time_cap = _synth_capture_result(tts, "What's the time?")
    bye_cap = _synth_capture_result(tts, "Thank you, Jarvice.")
    captures = iter([time_cap, bye_cap])

    timeline: list[str] = []
    paused_during_speak: list[bool] = []
    transcribed_captures: list[CaptureResult] = []
    orig_speak = tts.speak
    orig_transcribe = callbacks.transcribe

    def _wrapped_speak(text: str, **kwargs):
        paused_during_speak.append(wake_listener.is_paused)
        timeline.append(f"speak:{text}")
        return orig_speak(text, **kwargs)

    def _wrapped_record(**kwargs):
        timeline.append(f"listen:{kwargs.get('timeout_s')}")
        return next(captures)

    def _wrapped_transcribe(cap: CaptureResult):
        transcribed_captures.append(cap)
        res = orig_transcribe(cap)
        timeline.append(f"stt:{res.text}")
        return res

    callbacks.transcribe = _wrapped_transcribe  # type: ignore[assignment]

    with (
        patch.object(tts, "speak", side_effect=_wrapped_speak),
        patch.object(recorder, "record_utterance", side_effect=_wrapped_record),
        patch("jarvice.audio.tts.sd.OutputStream", side_effect=lambda **kw: _FakeSpeakerStream(**kw)),
    ):
        outcome = run_wake_turn(
            cfg=cfg,
            wake_listener=wake_listener,
            tts=tts,
            router=router,
            callbacks=callbacks,
            force_offline=False,
            sleep_fn=lambda d: timeline.append(f"sleep:{d}"),
        )

    assert outcome.turns == 2
    assert paused_during_speak and all(paused_during_speak)
    assert not wake_listener.is_paused
    assert wake_listener._cooldown_until > time.monotonic() + 1.0

    # Ack played before post_tts sleep, which occurred before the 7s first-command listen
    assert timeline[0].startswith("speak:")
    ack_text = timeline[0].split(":", 1)[1]
    assert ack_text in WAKE_ACK_POOL
    assert timeline[1] == "sleep:0.3"
    assert timeline[2] == "listen:7.0"
    assert transcribed_captures == [time_cap, bye_cap]  # Ack audio never went to STT

    # Verify boss-once coordination with the chosen ack phrase
    first_answer = [t.split(":", 1)[1] for t in timeline if t.startswith("speak:")][1]
    if "boss" in ack_text.lower():
        assert "boss" not in first_answer.lower()
    else:
        assert "boss" in first_answer.lower()


def test_wake_ack_silent_first_timeout_plays_pool_line(tmp_path: Path) -> None:
    """Verify full 7s silence after wake ack speaks a line from FIRST_TIMEOUT_POOL via TTS cache."""
    cfg = JarviceConfig(
        logs_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
    )
    _, _, router = build_router(cfg)
    tts = TTSEngine(cfg.tts)
    _populate_tts_cache(tts)
    stt = WhisperSTT(cfg.stt)
    recorder = MicRecorder(cfg.audio)
    wake_listener = WakeListener(cfg.wake_word, cfg.audio)
    callbacks = build_voice_callbacks(cfg, recorder, stt, tts, router, force_offline=False)

    spoken: list[str] = []
    orig_speak = tts.speak

    def _spy_speak(text: str, **kwargs):
        res = orig_speak(text, **kwargs)
        spoken.append(text)
        assert res.backend == "edge-tts(cache)"
        return res

    with (
        patch.object(tts, "speak", side_effect=_spy_speak),
        patch.object(recorder, "record_utterance", return_value=None),
        patch("jarvice.audio.tts.sd.OutputStream", side_effect=lambda **kw: _FakeSpeakerStream(**kw)),
    ):
        outcome = run_wake_turn(
            cfg=cfg,
            wake_listener=wake_listener,
            tts=tts,
            router=router,
            callbacks=callbacks,
            force_offline=False,
            sleep_fn=lambda _d: None,
        )

    assert outcome.timed_out
    assert outcome.turns == 0
    assert len(spoken) == 2
    assert spoken[0] in WAKE_ACK_POOL
    valid_timeouts = set(FIRST_TIMEOUT_POOL_BOSS) | set(FIRST_TIMEOUT_POOL_NOBOSS)
    assert spoken[1] in valid_timeouts


@pytest.mark.parametrize("ack_mode", ["speech", "chime", "both", "none"])
def test_wake_ack_config_modes(tmp_path: Path, ack_mode: str) -> None:
    """Verify all four wake_ack configuration modes ('speech', 'chime', 'both', 'none')."""
    cfg = JarviceConfig(
        logs_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
    )
    cfg.wake_word.wake_ack = ack_mode
    _, _, router = build_router(cfg)
    tts = TTSEngine(cfg.tts)
    _populate_tts_cache(tts)
    stt = WhisperSTT(cfg.stt)
    recorder = MicRecorder(cfg.audio)
    wake_listener = WakeListener(cfg.wake_word, cfg.audio)
    callbacks = build_voice_callbacks(cfg, recorder, stt, tts, router, force_offline=False)

    events: list[str] = []
    utterances = iter(["What's the time?", "Thanks"])

    with (
        patch.object(
            tts,
            "speak",
            side_effect=lambda text, **kw: events.append(f"speak:{text}") or TTSEngine.speak(tts, text, **kw),
        ),
        patch.object(
            recorder,
            "record_utterance",
            side_effect=lambda **_kw: events.append("listen") or _make_dummy_capture(),
        ),
        patch.object(callbacks, "transcribe", side_effect=lambda _c: STTResult(next(utterances), "en", 0.1, 0.1)),
        patch("jarvice.audio.tts.sd.OutputStream", side_effect=lambda **kw: _FakeSpeakerStream(**kw)),
    ):
        # Update callbacks.transcribe wrapper cleanly using fresh callbacks.listen / mock transcribe
        run_wake_turn(
            cfg=cfg,
            wake_listener=wake_listener,
            tts=tts,
            router=router,
            callbacks=callbacks,
            force_offline=False,
            chime_fn=lambda **_kw: events.append("chime"),
            sleep_fn=lambda _d: None,
        )

    pre_listen = events[: events.index("listen")]
    if ack_mode == "speech":
        assert "chime" not in pre_listen
        assert len(pre_listen) == 1 and pre_listen[0].startswith("speak:")
    elif ack_mode == "chime":
        assert pre_listen == ["chime"]
    elif ack_mode == "both":
        assert len(pre_listen) == 2
        assert pre_listen[0] == "chime"
        assert pre_listen[1].startswith("speak:")
    elif ack_mode == "none":
        assert pre_listen == []


def test_website_speaks_friendly_name_in_full_session(tmp_path: Path) -> None:
    """Verify open_website speaks 'Opening YouTube.' instead of 'Opening www.youtube.com.' in real session."""
    cfg = JarviceConfig(
        logs_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
    )
    _, _, router = build_router(cfg)
    tts = TTSEngine(cfg.tts)
    _populate_tts_cache(tts)
    stt = WhisperSTT(cfg.stt)
    recorder = MicRecorder(cfg.audio)
    callbacks = build_voice_callbacks(cfg, recorder, stt, tts, router, force_offline=False)

    utterances = iter(["What's the time?", "Website", "YouTube", "Thanks"])
    spoken: list[str] = []

    def _spy_speak(reply: str):
        spoken.append(reply)
        return callbacks.speak(reply)

    with (
        patch("jarvice.audio.tts.sd.OutputStream", side_effect=lambda **kw: _FakeSpeakerStream(**kw)),
        patch("jarvice.tools.basics.webbrowser.open") as mock_browser,
    ):
        outcome = run_voice_session(
            router=router,
            listen_fn=lambda _t, **_kw: _make_dummy_capture(),
            transcribe_fn=lambda _c: STTResult(next(utterances), "en", 0.1, 0.1),
            speak_fn=_spy_speak,
            sleep_fn=lambda _d: None,
            on_turn_fn=callbacks.on_turn,
        )

    assert outcome.turns == 4
    assert spoken[1] == "Which website?"
    assert spoken[2] == "Opening YouTube."
    mock_browser.assert_called_once_with("https://www.youtube.com")


def _make_dummy_capture() -> CaptureResult:
    return CaptureResult(
        audio=np.zeros(1600, dtype=np.float32),
        sample_rate=16000,
        duration_s=0.1,
        peak_rms=0.05,
        vad_stopped_at=10.0,
        last_speech_at=9.2,
    )
