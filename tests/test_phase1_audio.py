"""Phase 1 verification tests: path safety, VAD, streaming TTS/reverb, and Whisper STT."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from jarvice.audio.capture import VoiceActivityDetector
from jarvice.audio.stt import WhisperSTT
from jarvice.audio.tts import (
    StatefulMetallicReverb,
    StreamingMP3Decoder,
    TTSEngine,
    apply_metallic_reverb,
    decode_mp3_bytes,
)
from jarvice.audio.wakeword import AutomaticGainNormalizer, WakeWordDetector
from jarvice.config import AudioConfig, JarviceConfig, PROJECT_ROOT, WakeWordConfig, load_config
from jarvice.logger import log_action


def _resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1D float32 audio linearly for test verification."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(samples.size * dst_rate / float(src_rate))))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


def test_config_handles_exclamation_mark_in_path(tmp_path: Path) -> None:
    """Ensure pathlib config and audit logging work cleanly with '!' directory names."""
    bang_dir = tmp_path / "boss!" / "jarvis"
    bang_dir.mkdir(parents=True)
    cfg_file = bang_dir / "config.yaml"
    cfg_file.write_text('assistant:\n  name: "Jarvice"\n  user_title: "boss!"\n', encoding="utf-8")

    cfg = load_config(cfg_file)
    assert cfg.assistant.name == "Jarvice"
    assert cfg.assistant.user_title == "boss!"
    assert PROJECT_ROOT.exists()

    log_path = log_action("path_test", f"dir={bang_dir}", logs_dir=bang_dir / "logs")
    assert log_path.exists()
    assert "path_test" in log_path.read_text(encoding="utf-8")


def test_vad_captures_preroll_and_stops_on_silence() -> None:
    """Verify VoiceActivityDetector keeps pre-roll and triggers completion after silence."""
    cfg = AudioConfig(
        sample_rate=16000,
        vad_rms_threshold=0.02,
        vad_noise_multiplier=2.0,
        silence_duration_s=0.30,
        pre_roll_s=0.12,
        min_speech_s=0.15,
        max_record_s=3.0,
    )
    vad = VoiceActivityDetector(cfg, block_size=480)  # 30ms blocks

    quiet = np.zeros(480, dtype=np.float32)
    t = np.arange(480, dtype=np.float32) / 16000.0
    loud = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    for _ in range(6):
        done, _ = vad.process_block(quiet)
        assert not done

    for _ in range(8):
        done, _ = vad.process_block(loud)
        assert not done
    assert vad.triggered

    completed = False
    for _ in range(12):
        done, _ = vad.process_block(quiet)
        if done:
            completed = True
            break

    assert completed
    captured = vad.build_audio()
    assert captured.size >= 10 * 480


def test_vad_ignores_brief_click() -> None:
    """Verify a single transient spike resets without ending an utterance."""
    cfg = AudioConfig(
        sample_rate=16000,
        vad_rms_threshold=0.02,
        silence_duration_s=0.12,
        min_speech_s=0.20,
    )
    vad = VoiceActivityDetector(cfg, block_size=480)
    quiet = np.zeros(480, dtype=np.float32)
    click = np.full(480, 0.2, dtype=np.float32)

    vad.process_block(click)
    for _ in range(6):
        done, _ = vad.process_block(quiet)
        assert not done
    assert not vad.triggered


def test_metallic_reverb_batch_and_streaming_match() -> None:
    """Ensure stateful streaming reverb matches batch apply_metallic_reverb within float tolerance."""
    sr = 24000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    tone = 0.45 * np.sin(2 * np.pi * 300.0 * t).astype(np.float32)

    batch = apply_metallic_reverb(tone, sr, mix=0.22)
    stream_rev = StatefulMetallicReverb(sr, mix=0.22)
    chunks = [stream_rev.process(tone[i : i + 1024]) for i in range(0, tone.size, 1024)]
    chunks.append(stream_rev.flush())
    streamed = np.concatenate(chunks)

    assert batch.size == streamed.size
    assert np.allclose(batch, streamed, atol=1e-5)
    assert float(np.max(np.abs(batch))) <= 0.961


def test_streaming_mp3_decoder_matches_batch() -> None:
    """Verify incremental MP3 decoding produces the same sample length as full decode."""
    cfg = JarviceConfig()
    tts = TTSEngine(cfg.tts)
    try:
        mp3_bytes = asyncio.run(tts._fetch_edge_mp3("Ready, boss!"))
    except Exception as exc:
        pytest.skip(f"edge-tts unavailable offline: {exc}")

    batch_pcm, _ = decode_mp3_bytes(mp3_bytes, target_sample_rate=24000)
    decoder = StreamingMP3Decoder(target_sample_rate=24000)
    pieces = []
    step = max(256, len(mp3_bytes) // 5)
    for idx in range(0, len(mp3_bytes), step):
        out = decoder.feed(mp3_bytes[idx : idx + step])
        if out.size:
            pieces.append(out)
    tail = decoder.flush()
    if tail.size:
        pieces.append(tail)
    streamed_pcm = np.concatenate(pieces)

    assert streamed_pcm.size == batch_pcm.size
    assert np.allclose(streamed_pcm, batch_pcm, atol=1e-4)


def test_tts_retries_once_logs_traceback_then_falls_back(caplog) -> None:
    """
    Stage 3 follow-up:
    1) Single edge-tts failure + probe online -> keeps single retry, succeeds on retry 2.
    2) Retry 2 fails while probe online -> sets tts_degraded (pyttsx3 for 60s, tools stay online).
    3) Probe offline -> skips retry immediately (1 call), sets network_offline for 60s, recovers after 60s.
    """
    from jarvice.net import ConnectivityTracker

    now_val = {"t": 100.0}
    probe_result = {"ok": True}
    tracker = ConnectivityTracker(
        ttl_s=60.0,
        probe_fn=lambda: probe_result["ok"],
        time_fn=lambda: now_val["t"],
        print_fn=lambda _msg: None,
    )
    cfg = JarviceConfig()
    tts = TTSEngine(cfg.tts, network=tracker)

    # 1. Fail once while internet works -> retry succeeds (call_count == 2), stays online
    with (
        caplog.at_level("WARNING", logger="jarvice.tts"),
        patch.object(
            tts,
            "_speak_streaming_online",
            side_effect=[TimeoutError("transient blip"), (0.2, 1.0)],
        ) as mock_online,
        patch.object(tts, "synthesize_offline") as mock_offline,
    ):
        res = tts.speak("Retry check, boss!")
        assert res.backend == "edge-tts(stream)"
        assert mock_online.call_count == 2
        assert mock_online.call_args_list[0].kwargs["first_chunk_timeout_s"] == 3.0
        assert not mock_offline.called
        assert tracker.is_network_offline() is False
        assert tracker.is_tts_degraded() is False
        assert "TimeoutError" in caplog.text

    caplog.clear()

    # 2. Online transient failure uses pyttsx3 for this reply only; 3 consecutive failures trigger 60s tts_degraded
    with (
        caplog.at_level("WARNING", logger="jarvice.tts"),
        patch.object(
            tts,
            "_speak_streaming_online",
            side_effect=[
                TimeoutError("edge 1"), ConnectionError("edge 2"),
                TimeoutError("edge 3"), ConnectionError("edge 4"),
                TimeoutError("edge 5"), ConnectionError("edge 6"),
                (0.2, 1.0),
            ],
        ) as mock_online,
        patch.object(tts, "synthesize_offline", return_value=(np.zeros(400, dtype=np.float32), 22050)),
        patch.object(tts, "_play_samples", return_value=1.0),
    ):
        res_once = tts.speak("Transient blip, boss!")
        assert mock_online.call_count == 2
        assert res_once.backend == "pyttsx3"
        assert tracker.is_tts_degraded() is False  # next turn still tries edge-tts

        res_two = tts.speak("Second blip, boss!")
        assert mock_online.call_count == 4
        assert res_two.backend == "pyttsx3"
        assert tracker.is_tts_degraded() is False

        res_deg = tts.speak("Degraded voice, boss!")
        assert mock_online.call_count == 6
        assert res_deg.backend == "pyttsx3"
        assert tracker.is_tts_degraded() is True
        assert tracker.is_network_offline() is False  # tools unaffected!

        # Next speak within 60s goes straight to pyttsx3 without calling edge-tts
        now_val["t"] = 120.0
        assert tts.speak("Fast fallback").backend == "pyttsx3"
        assert mock_online.call_count == 6

        # After 60s tts_degraded expires -> tries edge-tts again
        now_val["t"] = 165.0
        assert tts.speak("Back to British voice").backend == "edge-tts(stream)"
        assert mock_online.call_count == 7

    # 3. Attempt 1 fails AND probe confirms offline -> skips retry (call_count == 1), recovers at 60s
    probe_result["ok"] = False
    with (
        patch.object(
            tts,
            "_speak_streaming_online",
            side_effect=[TimeoutError("no internet"), (0.2, 1.0)],
        ) as mock_online,
        patch.object(tts, "synthesize_offline", return_value=(np.zeros(400, dtype=np.float32), 22050)),
        patch.object(tts, "_play_samples", return_value=1.0),
    ):
        res_off = tts.speak("Offline now")
        assert mock_online.call_count == 1  # retry was skipped because offline confirmed
        assert res_off.backend == "pyttsx3"
        assert tracker.is_network_offline() is True

        probe_result["ok"] = True
        now_val["t"] = 230.0
        assert tts.speak("Internet restored").backend == "edge-tts(stream)"
        assert tracker.is_network_offline() is False


def test_agc_boosts_quiet_speech_and_wake_requires_consecutive_frames() -> None:
    """Verify AGC lifts quiet mic signals safely and wake detector checks threshold rules."""
    agc = AutomaticGainNormalizer(target_rms=0.08, min_gain=1.5, max_gain=8.0, min_active_rms=0.0025)
    quiet_tone = (0.015 * 32767.0 * np.sin(2.0 * np.pi * 300.0 * np.arange(1280) / 16000.0)).astype(np.int16)
    boosted, gain, raw_rms, out_rms, raw_peak = agc.process(quiet_tone)
    assert gain >= 1.5
    assert out_rms > raw_rms
    assert 0.0 < raw_peak < 0.1
    assert boosted.dtype == np.int16

    det = WakeWordDetector(
        WakeWordConfig(threshold=0.30, single_frame_threshold=0.45, consecutive_frames=2, frame_window=2)
    )
    dummy = np.zeros(1280, dtype=np.int16)
    with patch.object(det, "predict_frame", side_effect=[0.35, 0.10, 0.31, 0.32]):
        _, trig1, streak1 = det.step_and_check(dummy)
        assert not trig1 and streak1 == 1
        _, trig2, streak2 = det.step_and_check(dummy)
        assert not trig2 and streak2 == 0
        _, trig3, streak3 = det.step_and_check(dummy)
        assert not trig3 and streak3 == 1
        _, trig4, streak4 = det.step_and_check(dummy)
        assert trig4 and streak4 == 2


def test_tts_offline_fallback_and_whisper_roundtrip() -> None:
    """Test offline pyttsx3 synthesis and Whisper transcription without a mic."""
    cfg = JarviceConfig()
    tts = TTSEngine(cfg.tts)

    phrase_samples, phrase_sr = tts.synthesize_offline("Hello Jarvice, open Spotify.")
    audio_16k = _resample_linear(phrase_samples, phrase_sr, 16000)

    stt = WhisperSTT(cfg.stt)
    stt_res = stt.transcribe(audio_16k, 16000)
    transcript = stt_res.text.lower()
    assert "spotify" in transcript or "hello" in transcript
    assert stt_res.elapsed_s < 5.0
