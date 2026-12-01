"""Unit tests for wake-word detection rules, AGC soft limiter, and --wake-test diagnostics."""

from __future__ import annotations

import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from jarvice.audio.capture import MicRecorder
from jarvice.audio.ducking import MediaDucker
from jarvice.audio.stt import WhisperSTT
from jarvice.audio.tts import TTSEngine
from jarvice.audio.wakeword import (
    AutomaticGainNormalizer,
    RollingPeakNormalizer,
    WakeEvent,
    WakeListener,
    WakeWordDetector,
    build_wake_normalizer,
    is_wake_phrase_match,
    run_wake_test_session,
    soft_limit,
    verify_wake_audio,
)
from jarvice.brain.session import run_voice_session
from jarvice.config import AudioConfig, JarviceConfig, PROJECT_ROOT, WakeWordConfig, load_config
from jarvice.main import build_router, build_voice_callbacks, run_wake_turn


def test_single_frame_047_triggers_immediately() -> None:
    det = WakeWordDetector(
        WakeWordConfig(threshold=0.30, single_frame_threshold=0.45, consecutive_frames=2, frame_window=2)
    )
    dummy = np.zeros(1280, dtype=np.int16)

    with patch.object(det, "predict_frame", side_effect=[0.12, 0.47]):
        _, trig1, _ = det.step_and_check(dummy)
        assert not trig1
        score2, trig2, _ = det.step_and_check(dummy)
        assert score2 == 0.47
        assert trig2


def test_two_consecutive_031_frames_trigger() -> None:
    det = WakeWordDetector(
        WakeWordConfig(threshold=0.30, single_frame_threshold=0.45, consecutive_frames=2, frame_window=2)
    )
    dummy = np.zeros(1280, dtype=np.int16)

    with patch.object(det, "predict_frame", side_effect=[0.05, 0.31, 0.31]):
        _, t1, s1 = det.step_and_check(dummy)
        assert not t1 and s1 == 0
        _, t2, s2 = det.step_and_check(dummy)
        assert not t2 and s2 == 1
        _, t3, s3 = det.step_and_check(dummy)
        assert t3 and s3 == 2


def test_scattered_02_and_isolated_035_frames_do_not_trigger() -> None:
    det = WakeWordDetector(
        WakeWordConfig(threshold=0.30, single_frame_threshold=0.45, consecutive_frames=2, frame_window=2)
    )
    dummy = np.zeros(1280, dtype=np.int16)

    scores = [0.20, 0.25, 0.19, 0.35, 0.20, 0.28, 0.22, 0.34, 0.21]
    with patch.object(det, "predict_frame", side_effect=scores):
        for _ in scores:
            _, triggered, _ = det.step_and_check(dummy)
            assert not triggered


def test_agc_min_gain_15_and_soft_limiter_prevents_hard_clipping() -> None:
    agc = AutomaticGainNormalizer(target_rms=0.08, min_gain=1.5, max_gain=8.0)
    t = np.arange(1280, dtype=np.float32) / 16000.0
    hot_speech = (0.85 * 32767.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)

    out_pcm, gain, _raw_rms, _out_rms, raw_peak = agc.process(hot_speech)
    assert gain >= 1.5
    assert raw_peak > 0.80
    # Soft limiter keeps output strictly under full-scale 32767 so detector never sees clipped samples
    assert int(np.max(np.abs(out_pcm))) < 32767

    limited = soft_limit(np.array([0.5, 0.9, 1.5, -2.0], dtype=np.float32))
    assert limited[0] == 0.5
    assert float(np.max(np.abs(limited))) < 0.98


def test_wake_test_session_records_wavs_prints_summary_and_warns_hot_mic(tmp_path: Path) -> None:
    wake_cfg = WakeWordConfig(
        threshold=0.30,
        single_frame_threshold=0.45,
        consecutive_frames=2,
        wake_min_gain=1.5,
        max_gain=8.0,
        cooldown_s=1.5,
    )
    audio_cfg = AudioConfig()
    det = WakeWordDetector(wake_cfg)
    samples_dir = tmp_path / "boss!" / "data" / "wake_samples"
    lines: list[str] = []

    # 10 attempts (3 frames each for fast deterministic unit check) + 10 background frames
    t = np.arange(1280, dtype=np.float32) / 16000.0
    hot_frame = (0.98 * 32767.0 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.int16)
    normal_frame = (0.20 * 32767.0 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.int16)

    attempt_calls = {"n": 0}

    def _fake_capture(_dur: float) -> list[np.ndarray]:
        attempt_calls["n"] += 1
        if attempt_calls["n"] == 1:
            return [hot_frame, normal_frame, normal_frame]
        if attempt_calls["n"] <= 10:
            return [normal_frame, normal_frame, normal_frame]
        return [normal_frame] * 8  # Phase B background

    # Make attempts 1..7 hit (0.47 or 0.31+0.31), attempts 8..10 miss, and Phase B have 1 false trigger
    score_stream = (
        [0.10, 0.47, 0.10] * 4      # 4 single-frame hits
        + [0.31, 0.32, 0.10] * 3    # 3 two-frame hits
        + [0.20, 0.22, 0.18] * 3    # 3 misses
        + [0.10, 0.48, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]  # 1 false trigger in Phase B
    )

    with (
        patch.object(det, "load", return_value=None),
        patch.object(det, "predict_frame", side_effect=score_stream),
    ):
        summary = run_wake_test_session(
            wake_cfg=wake_cfg,
            audio_cfg=audio_cfg,
            samples_dir=samples_dir,
            detector=det,
            capture_fn=_fake_capture,
            beep_fn=lambda: None,
            sleep_fn=lambda _d: None,
            print_fn=lines.append,
            num_attempts=10,
            attempt_duration_s=0.24,
            background_duration_s=0.64,
            logs_dir=tmp_path / "logs",
        )

    assert summary.hits == 7
    assert summary.false_triggers == 1
    assert summary.hot_frame_ratio > 0.01
    assert summary.attempts[0].clipped is True
    assert summary.attempts[1].clipped is False
    assert len(summary.miss_peaks) == 3
    assert summary.log_path is not None and summary.log_path.exists()
    assert "Mic is too hot" in summary.recommendation

    # Verify all 10 16 kHz mono WAVs were saved cleanly under path with '!'
    for idx in range(1, 11):
        wav_file = samples_dir / f"attempt_{idx:02d}.wav"
        assert wav_file.exists()
        with wave.open(str(wav_file), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000

    joined = "\n".join(lines)
    assert "Phase A Result: 7/10 hits" in joined
    assert "Miss peak scores" in joined
    assert "Suggested threshold:" in joined
    assert "Phase B Result: 1 false trigger(s)" in joined
    log_txt = summary.log_path.read_text(encoding="utf-8")
    assert "Phase A Result: 7/10 hits" in log_txt


def test_wake_config_defaults_and_yaml() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    assert cfg.wake_word.threshold == 0.15
    assert cfg.wake_word.single_frame_threshold == 0.35
    assert cfg.wake_word.consecutive_frames == 2
    assert cfg.wake_word.frame_window == 3
    assert cfg.wake_word.gain_mode == "peak"
    assert cfg.wake_word.wake_target_peak == 0.45
    assert cfg.wake_word.wake_peak_ceiling == 0.90
    assert cfg.wake_word.wake_min_gain == 1.0
    assert cfg.wake_word.max_gain == 6.0
    assert cfg.wake_word.wake_verify is True
    assert cfg.wake_word.wake_verify_bypass_threshold == 0.50
    assert cfg.wake_word.custom_verifier_enabled is False
    assert cfg.audio.duck_music_while_listening is True


def test_quiet_opening_syllables_get_min_gain_floor_up_to_12x() -> None:
    agc = AutomaticGainNormalizer(target_rms=0.08, min_gain=5.0, max_gain=12.0, min_active_rms=0.0025)
    t = np.arange(1280, dtype=np.float32) / 16000.0
    quiet_syllable = (0.008 * 32767.0 * np.sin(2.0 * np.pi * 260.0 * t)).astype(np.int16)

    out1, gain1, raw_rms, out_rms, _ = agc.process(quiet_syllable)
    assert gain1 >= 5.0
    assert out_rms > raw_rms * 4.5
    assert int(np.max(np.abs(out1))) < 32767

    for _ in range(15):
        out_n, gain_n, *_ = agc.process(quiet_syllable)
    assert 5.0 <= gain_n <= 12.0
    assert gain_n > 9.0
    assert int(np.max(np.abs(out_n))) < 32767


def test_two_stage_wake_verify_fuzzy_bypass_and_crash_safety() -> None:
    assert is_wake_phrase_match("Hey Jarvis")
    assert is_wake_phrase_match("Hey, Jarvice!")
    assert is_wake_phrase_match("Hey Jarvish")
    assert is_wake_phrase_match("Okay hey Javis")
    assert not is_wake_phrase_match("Today we are watching a video")
    assert not is_wake_phrase_match("Hello guys")
    assert not is_wake_phrase_match("")

    cfg = WakeWordConfig(threshold=0.20, single_frame_threshold=0.40, wake_verify=True, wake_verify_bypass_threshold=0.50)
    audio = np.zeros(16000, dtype=np.float32)

    ok_high, method_high, _, lat_high = verify_wake_audio(audio, 0.52, cfg)
    assert ok_high and method_high == "high_score_bypass" and lat_high == 0.0

    ok_match, method_m, txt_m, lat_m = verify_wake_audio(
        audio, 0.25, cfg, transcribe_fn=lambda _a: "Hey Jarvice"
    )
    assert ok_match and txt_m == "Hey Jarvice" and lat_m >= 0.0 and "match" in method_m

    ok_noise, _, txt_n, _ = verify_wake_audio(
        audio, 0.24, cfg, transcribe_fn=lambda _a: "random youtube noise"
    )
    assert not ok_noise and txt_n == "random youtube noise"

    def _boom(_a: np.ndarray) -> str:
        raise RuntimeError("simulated decode error")

    ok_err, method_err, _, _ = verify_wake_audio(audio, 0.25, cfg, transcribe_fn=_boom)
    assert not ok_err and "verify_error:RuntimeError" in method_err


def test_wake_verify_prefers_loaded_gpu_else_cpu_without_network() -> None:
    cfg = WakeWordConfig(wake_verify=True, wake_verify_bypass_threshold=0.50)
    audio = np.zeros(16000, dtype=np.float32)

    class _FakeSongSTT:
        def __init__(self, loaded: bool) -> None:
            self._loaded = loaded

        def is_loaded(self) -> bool:
            return self._loaded

        def transcribe_if_loaded(self, _a: np.ndarray, _sr: int) -> tuple[str, float] | None:
            return ("Hey Jarvis", 0.04) if self._loaded else None

    class _FakeSTT:
        def is_loaded(self) -> bool:
            return True

        def transcribe_if_loaded(self, _a: np.ndarray, _sr: int) -> tuple[str, float]:
            return ("Jarvice", 0.12)

    ok_gpu, meth_gpu, _, _ = verify_wake_audio(audio, 0.26, cfg, stt=_FakeSTT(), song_stt=_FakeSongSTT(True))
    assert ok_gpu and meth_gpu.startswith("song_stt_gpu")

    ok_cpu, meth_cpu, _, _ = verify_wake_audio(audio, 0.26, cfg, stt=_FakeSTT(), song_stt=_FakeSongSTT(False))
    assert ok_cpu and meth_cpu.startswith("stt_cpu")


def test_wake_listener_logs_candidates_rejects_noise_and_accepts_verified_quiet_speech(tmp_path: Path) -> None:
    wake_cfg = WakeWordConfig(
        threshold=0.20,
        single_frame_threshold=0.40,
        consecutive_frames=2,
        wake_min_gain=5.0,
        max_gain=12.0,
        wake_verify=True,
        wake_verify_bypass_threshold=0.50,
    )
    audio_cfg = AudioConfig()
    logs_dir = tmp_path / "logs"

    # Simulated 1.5s noisy false trigger followed by quiet verified wake phrase
    t = np.arange(1280, dtype=np.float32) / 16000.0
    rng = np.random.default_rng(7)
    noise_frame = (0.015 * 32767.0 * rng.standard_normal(1280)).astype(np.int16)
    quiet_speech = (0.008 * 32767.0 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.int16)
    stream_frames = [noise_frame, noise_frame, quiet_speech, quiet_speech, noise_frame]

    verify_calls = {"n": 0}

    def _fake_verify(_clip: np.ndarray, score: float) -> tuple[bool, str, str, float]:
        verify_calls["n"] += 1
        assert _clip.size > 0
        if verify_calls["n"] == 1:
            return False, "stt_cpu:mismatch", "youtube dialogue", 0.11
        return True, "stt_cpu:match", "hey jarvis", 0.09

    listener = WakeListener(wake_cfg, audio_cfg, verify_fn=_fake_verify, logs_dir=logs_dir)

    class _FakeStream:
        def __init__(self, *, callback, **_kw) -> None:
            self._cb = callback

        def __enter__(self):
            for fr in stream_frames:
                self._cb(fr.reshape(-1, 1), 1280, None, None)
            return self

        def __exit__(self, *_args):
            return False

    # Frame 1..2: 0.25, 0.26 (candidate #1 -> rejected by _fake_verify);
    # Frame 3..4: 0.24, 0.27 (candidate #2 -> accepted by _fake_verify)
    with (
        patch("jarvice.audio.wakeword.sd.InputStream", _FakeStream),
        patch.object(listener.detector, "load", return_value=None),
        patch.object(listener.detector, "predict_frame", side_effect=[0.25, 0.26, 0.24, 0.27, 0.05]),
    ):
        ev = listener.wait_for_wake(debug=False)

    assert isinstance(ev, WakeEvent)
    assert ev.source == "wake_word"
    assert ev.verified is True
    assert ev.gain >= 5.0
    assert verify_calls["n"] == 2

    cand_log = logs_dir / "wake_candidates.log"
    assert cand_log.exists()
    lines = cand_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert "verified=no" in lines[0] and "youtube dialogue" in lines[0]
    assert "verified=yes" in lines[1] and "hey jarvis" in lines[1]


def test_whisper_offline_wake_verify_on_synthesized_hey_jarvis() -> None:
    cfg = JarviceConfig()
    tts = TTSEngine(cfg.tts)
    samples, sr = tts.synthesize_offline("Hey Jarvis")
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_len = max(1, int(round(samples.size * 16000 / float(sr))))
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    audio_16k = np.interp(dst_x, src_x, samples).astype(np.float32)

    stt = WhisperSTT(cfg.stt)
    stt.load()
    ok, _meth, transcript, lat = verify_wake_audio(audio_16k, 0.25, cfg.wake_word, stt=stt)
    assert lat > 0.0
    assert ok, f"Expected fuzzy match for 'Hey Jarvis', got {transcript!r}"


def test_music_ducker_lowers_on_speech_onset_and_restores_after_turn(tmp_path: Path) -> None:
    class _FakeDuckBackend:
        def __init__(self) -> None:
            self.spotify_vol = 0.80
            self.duck_calls = 0
            self.restore_calls = 0

        def duck_active_sessions(self, target_level: float) -> dict[str, float]:
            self.duck_calls += 1
            if self.spotify_vol <= target_level:
                return {}
            prev = self.spotify_vol
            self.spotify_vol = target_level
            return {"spotify.exe:4242:0": prev}

        def restore_sessions(self, saved_levels: dict[str, float]) -> int:
            self.restore_calls += 1
            for lvl in saved_levels.values():
                self.spotify_vol = lvl
            return len(saved_levels)

    backend = _FakeDuckBackend()
    ducker = MediaDucker(enabled=True, duck_level=0.20, backend=backend)

    # 1. MicRecorder triggers on_speech_start as soon as speech exceeds VAD threshold
    t = np.arange(480, dtype=np.float32) / 16000.0
    quiet = np.zeros(480, dtype=np.float32)
    speech = (0.20 * np.sin(2.0 * np.pi * 350.0 * t)).astype(np.float32)
    blocks = [quiet] * 3 + [speech] * 8 + [quiet] * 12

    rec = MicRecorder(AudioConfig(silence_duration_s=0.25, min_speech_s=0.15, vad_rms_threshold=0.015), block_size=480)

    class _FakeRecStream:
        def __init__(self, *, callback, **_kw) -> None:
            self._cb = callback

        def __enter__(self):
            for b in blocks:
                self._cb(b.reshape(-1, 1), 480, None, None)
            return self

        def __exit__(self, *_args):
            return False

    with patch("jarvice.audio.capture.sd.InputStream", _FakeRecStream):
        cap = rec.record_utterance(timeout_s=2.0, on_speech_start=ducker.duck)
    assert cap is not None
    assert backend.spotify_vol == 0.20
    assert ducker.is_ducked

    # 2. run_voice_session restores at turn end
    cfg = JarviceConfig(logs_dir=tmp_path / "logs", data_dir=tmp_path / "data")
    cfg.audio.conversation_window_enabled = False
    _, _, router = build_router(cfg)

    class _FakeTTSRes:
        backend = "fake"
        synth_s = 0.01
        total_s = 0.02
        playback_started_at = 0.0

    run_voice_session(
        router=router,
        listen_fn=lambda _t, **_k: cap,
        transcribe_fn=lambda _c: "what time is it",
        speak_fn=lambda _s: _FakeTTSRes(),
        sleep_fn=lambda _d: None,
        conversation_window_enabled=False,
        on_turn_end=ducker.restore,
    )
    assert backend.spotify_vol == 0.80
    assert not ducker.is_ducked

    # 3. run_wake_turn also ducks before wake ack and restores in finally even on timeout
    wake_listener = WakeListener(cfg.wake_word, cfg.audio, logs_dir=tmp_path / "logs")
    tts = TTSEngine(cfg.tts)
    cbs = build_voice_callbacks(
        cfg=cfg,
        recorder=rec,
        stt=WhisperSTT(cfg.stt),
        tts=tts,
        router=router,
        ducker=ducker,
    )
    cbs.listen = lambda *_a, **_k: None  # force silent timeout
    cbs.speak = lambda _s: _FakeTTSRes()

    with patch("jarvice.main.perform_wake_ack", return_value="Yes?"):
        run_wake_turn(
            cfg=cfg,
            wake_listener=wake_listener,
            tts=tts,
            router=router,
            callbacks=cbs,
            sleep_fn=lambda _d: None,
            ducker=ducker,
        )
    assert backend.spotify_vol == 0.80
    assert backend.duck_calls >= 2
    assert backend.restore_calls >= 2


def test_rolling_peak_normalizer_preserves_healthy_speech_boosts_quiet_and_caps_ceiling() -> None:
    norm = RollingPeakNormalizer(target_peak=0.45, min_gain=1.0, max_gain=6.0, peak_ceiling=0.90, window_frames=10)
    t = np.arange(1280, dtype=np.float32) / 16000.0

    # 1. Healthy speech peaking at 0.30 is scaled smoothly toward ~0.45 without clipping (< 0.90)
    healthy = (0.30 * 32767.0 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.int16)
    for _ in range(5):
        out_h, g_h, *_ = norm.process(healthy)
    out_peak_h = float(np.max(np.abs(out_h))) / 32768.0
    assert 1.1 <= g_h <= 1.65
    assert 0.32 <= out_peak_h <= 0.55

    # 2. Quiet speech peaking at 0.04 ramps up cleanly (up to max_gain=6.0)
    norm.reset()
    quiet = (0.04 * 32767.0 * np.sin(2.0 * np.pi * 280.0 * t)).astype(np.int16)
    for _ in range(10):
        out_q, g_q, *_ = norm.process(quiet)
    assert 4.0 <= g_q <= 6.0
    assert float(np.max(np.abs(out_q))) / 32768.0 <= 0.90

    # 3. Sudden loud transient right after high rolling gain is clamped under 0.90 via soft limiter
    loud_burst = (0.85 * 32767.0 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.int16)
    out_b, g_b, *_ = norm.process(loud_burst)
    assert g_b <= 1.10
    assert float(np.max(np.abs(out_b))) / 32768.0 <= 0.901


def test_two_of_three_frame_window_and_shared_live_vs_test_trigger() -> None:
    cfg = WakeWordConfig(threshold=0.15, single_frame_threshold=0.35, consecutive_frames=2, frame_window=3)
    det = WakeWordDetector(cfg)
    dummy = np.zeros(1280, dtype=np.int16)

    # Non-consecutive 2 of last 3 frames >= 0.15 triggers (e.g. [0.18, 0.05, 0.16])
    with patch.object(det, "predict_frame", side_effect=[0.18, 0.05, 0.16]):
        _, t1, h1 = det.step_and_check(dummy)
        assert not t1 and h1 == 1
        _, t2, h2 = det.step_and_check(dummy)
        assert not t2 and h2 == 1
        _, t3, h3 = det.step_and_check(dummy)
        assert t3 and h3 == 2

    # 2 hits separated by 2 low frames (gap of 4 frames window) do NOT trigger
    det.reset()
    with patch.object(det, "predict_frame", side_effect=[0.18, 0.05, 0.05, 0.16]):
        for _ in range(4):
            _, trig, _ = det.step_and_check(dummy)
            assert not trig

    # Live WakeListener and run_wake_test_session share the same normalizer type
    listener = WakeListener(cfg, AudioConfig())
    assert type(listener.agc) is type(build_wake_normalizer(cfg))


def test_wake_test_waits_05s_excludes_no_speech_warns_clip_and_saves_background(tmp_path: Path) -> None:
    cfg = WakeWordConfig(threshold=0.15, single_frame_threshold=0.35, consecutive_frames=2, frame_window=3)
    det = WakeWordDetector(cfg)
    samples_dir = tmp_path / "data" / "wake_samples"
    events: list[str] = []
    sleeps: list[float] = []
    lines: list[str] = []

    t = np.arange(1280, dtype=np.float32) / 16000.0
    silent_frame = (0.002 * 32767.0 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.int16)
    speech_frame = (0.30 * 32767.0 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.int16)
    hot_frame = (0.98 * 32767.0 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.int16)

    call_idx = {"n": 0}

    def _capture(_dur: float) -> list[np.ndarray]:
        call_idx["n"] += 1
        events.append(f"capture_{call_idx['n']}")
        if call_idx["n"] == 1:
            return [silent_frame, silent_frame, silent_frame]  # raw_peak < 0.05 -> NO SPEECH HEARD
        if call_idx["n"] <= 3:
            return [speech_frame, speech_frame, speech_frame]
        return [speech_frame] * 4  # Phase B

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        events.append(f"sleep_{sec}")

    # 3 attempts (9 frames) + 4 bg frames
    scores = [0.01, 0.01, 0.01, 0.18, 0.05, 0.19, 0.08, 0.09, 0.07, 0.02, 0.02, 0.02, 0.02]
    with (
        patch.object(det, "load", return_value=None),
        patch.object(det, "predict_frame", side_effect=scores),
    ):
        summary = run_wake_test_session(
            wake_cfg=cfg,
            audio_cfg=AudioConfig(),
            samples_dir=samples_dir,
            detector=det,
            capture_fn=_capture,
            beep_fn=lambda: events.append("beep"),
            sleep_fn=_sleep,
            print_fn=lines.append,
            num_attempts=3,
            attempt_duration_s=0.24,
            background_duration_s=0.32,
            logs_dir=tmp_path / "logs",
            precheck_fn=lambda: [hot_frame],
        )

    assert events[0] == "beep" and events[1] == "sleep_0.5" and events[2] == "capture_1"
    assert summary.no_speech_count == 1
    assert summary.valid_attempts == 2
    assert summary.hits == 1  # attempt 2 hit via 2-of-3 ([0.18, 0.05, 0.19]), attempt 3 missed
    assert summary.attempts[0].no_speech is True
    assert summary.miss_peaks == [0.09]
    assert summary.background_wav_path is not None and summary.background_wav_path.exists()
    out_txt = "\n".join(lines)
    assert "clipping at start" in out_txt
    assert "NO SPEECH HEARD" in out_txt
    assert "1/2 hits (1 excluded: no speech heard <0.05)" in out_txt


def test_wake_replay_and_custom_verifier_training_pipeline(tmp_path: Path) -> None:
    from jarvice.audio.wakeword import _save_pcm16_wav
    from scripts.train_wake_verifier import record_verifier_dataset, train_custom_verifier_from_wavs
    from scripts.wake_replay import eval_trigger_rule, load_wav_frames

    # 1. Verify wake_replay classification & rule eval
    pos_wav = tmp_path / "pos.wav"
    neg_wav = tmp_path / "neg.wav"
    t = np.arange(16000, dtype=np.float32) / 16000.0
    pos_pcm = (0.30 * 32767.0 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.int16)
    neg_pcm = (0.02 * 32767.0 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.int16)
    _save_pcm16_wav(pos_wav, [pos_pcm], sample_rate=16000)
    _save_pcm16_wav(neg_wav, [neg_pcm], sample_rate=16000)

    clip = load_wav_frames(pos_wav)
    assert clip.category == "clean"
    assert eval_trigger_rule([0.16, 0.02, 0.17], 0.15, 0.35, 2, 3)

    # 2. Verify guided 30+30 recording helper (2+2 fast test)
    p_dir = tmp_path / "v_pos"
    n_dir = tmp_path / "v_neg"
    p_out, n_out = record_verifier_dataset(
        p_dir,
        n_dir,
        AudioConfig(),
        num_pos=2,
        num_neg=2,
        clip_duration_s=0.5,
        capture_fn=lambda _d: [pos_pcm],
        beep_fn=lambda: None,
        sleep_fn=lambda _s: None,
        print_fn=lambda _m: None,
    )
    assert len(p_out) == 2 and len(n_out) == 2

    # 3. Verify custom verifier training + loading via WakeWordDetector
    out_pkl = tmp_path / "wake_verifier.pkl"
    saved_pkl, n_pos, n_neg = train_custom_verifier_from_wavs(
        p_out,
        [neg_wav],
        out_pkl,
        WakeWordConfig(),
        feature_threshold=0.0,
        augment_n=2,
        print_fn=lambda _m: None,
    )
    assert saved_pkl.exists() and n_pos > 0 and n_neg > 0

    cfg_v = WakeWordConfig(
        custom_verifier_enabled=True,
        custom_verifier_path=str(saved_pkl),
        custom_verifier_threshold=0.05,
    )
    det_v = WakeWordDetector(cfg_v)
    det_v.load()
    assert det_v._model is not None
    assert "hey_jarvis" in det_v._model.custom_verifier_models
