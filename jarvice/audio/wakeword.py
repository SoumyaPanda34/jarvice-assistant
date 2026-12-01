"""Lightweight wake-word detection (openwakeword 'hey_jarvis'), AGC soft limiter, and Win32 hotkey."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import queue
import re
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sounddevice as sd
from rapidfuzz import fuzz

from jarvice.config import AudioConfig, WakeWordConfig
from jarvice.logger import log_wake_candidate, log_wake_test

logger = logging.getLogger("jarvice.wakeword")

_WAKE_WORD_TARGETS: tuple[str, ...] = ("jarvis", "jarvice")
_WAKE_PHRASE_TARGETS: tuple[str, ...] = ("hey jarvis", "hey jarvice")

_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_SHIFT = 0x0004
_MOD_WIN = 0x0008
_MOD_NOREPEAT = 0x4000

_SPECIAL_VKS: dict[str, int] = {
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}


@dataclass(slots=True)
class WakeEvent:
    """Indicates how Jarvice was woken from idle."""

    source: str  # "wake_word" | "hotkey"
    score: float = 1.0
    gain: float = 1.0
    verified: bool = True
    verify_method: str = ""
    verify_transcript: str = ""
    verify_latency_s: float = 0.0


@dataclass(slots=True)
class AttemptMetrics:
    """Diagnostic metrics from one 4s --wake-test attempt."""

    attempt: int
    hit: bool
    peak_score: float
    frames_above_threshold: int
    raw_peak: float
    gain_used: float
    clipped: bool
    wav_path: Path
    no_speech: bool = False


@dataclass(slots=True)
class WakeTestSummary:
    """Summary returned by --wake-test Phase A + Phase B."""

    attempts: list[AttemptMetrics]
    hits: int
    false_triggers: int
    bg_peak_score: float
    hot_frame_ratio: float
    recommendation: str
    miss_peaks: list[float] = field(default_factory=list)
    suggested_threshold: float = 0.15
    log_path: Path | None = None
    valid_attempts: int = 0
    no_speech_count: int = 0
    clipped_attempts: int = 0
    background_wav_path: Path | None = None


def is_wake_phrase_match(
    text: str,
    *,
    min_word_score: float = 80.0,
    min_phrase_score: float = 84.0,
) -> bool:
    """Fuzzy-match Whisper transcript against 'jarvis', 'jarvice', or 'hey jarvis'."""
    clean = " ".join(re.sub(r"[^a-z0-9\s]", " ", (text or "").lower().replace("'", "")).split())
    if not clean:
        return False
    words = clean.split()
    for word in words:
        if len(word) >= 4:
            for target in _WAKE_WORD_TARGETS:
                if fuzz.ratio(word, target) >= min_word_score:
                    return True
    for idx in range(len(words)):
        for span in (1, 2):
            chunk = " ".join(words[idx : idx + span])
            for target in _WAKE_PHRASE_TARGETS:
                if fuzz.ratio(chunk, target) >= min_phrase_score:
                    return True
    return False


def verify_wake_audio(
    audio_16k: np.ndarray,
    trigger_score: float,
    wake_cfg: WakeWordConfig,
    *,
    stt: Any | None = None,
    song_stt: Any | None = None,
    transcribe_fn: Callable[[np.ndarray], str] | None = None,
) -> tuple[bool, str, str, float]:
    """Two-stage local Whisper check for low/medium openwakeword scores; never makes network calls."""
    bypass = float(getattr(wake_cfg, "wake_verify_bypass_threshold", 0.50))
    if trigger_score >= bypass:
        return True, "high_score_bypass", "", 0.0
    if not getattr(wake_cfg, "wake_verify", True):
        return True, "verify_disabled", "", 0.0

    t0 = time.perf_counter()
    transcript = ""
    backend = ""

    try:
        if transcribe_fn is not None:
            transcript = str(transcribe_fn(audio_16k) or "")
            backend = "custom"
        else:
            res: tuple[str, float] | None = None
            if song_stt is not None and getattr(song_stt, "is_loaded", lambda: False)():
                res = song_stt.transcribe_if_loaded(audio_16k, 16000)
                if res is not None:
                    transcript, _ = res
                    backend = "song_stt_gpu"
            if res is None and stt is not None and getattr(stt, "is_loaded", lambda: False)():
                res = stt.transcribe_if_loaded(audio_16k, 16000)
                if res is not None:
                    transcript, _ = res
                    backend = "stt_cpu"
            if res is None:
                return True, "no_stt_loaded", "", time.perf_counter() - t0
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        logger.warning("Wake verification failed non-fatally: %s", exc)
        return False, f"verify_error:{type(exc).__name__}", "", elapsed

    elapsed = time.perf_counter() - t0
    matched = is_wake_phrase_match(transcript)
    method = f"{backend}:{'match' if matched else 'mismatch'}"
    return matched, method, transcript.strip(), elapsed


def parse_hotkey(spec: str) -> tuple[int, int]:
    """Parse 'ctrl+alt+j' into Win32 (modifiers, virtual_key_code)."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        raise ValueError("Empty hotkey specification")

    mods = _MOD_NOREPEAT
    key_token: str | None = None
    for part in parts:
        if part in {"ctrl", "control"}:
            mods |= _MOD_CONTROL
        elif part == "alt":
            mods |= _MOD_ALT
        elif part == "shift":
            mods |= _MOD_SHIFT
        elif part in {"win", "windows", "super"}:
            mods |= _MOD_WIN
        else:
            key_token = part

    if key_token is None:
        raise ValueError(f"Hotkey '{spec}' is missing a main key")

    if key_token in _SPECIAL_VKS:
        vk = _SPECIAL_VKS[key_token]
    elif len(key_token) == 1 and key_token.isalnum():
        vk = ord(key_token.upper())
    else:
        raise ValueError(f"Unsupported hotkey key token: '{key_token}'")
    return mods, vk


def play_wake_chime(output_device: int | str | None = None, freq_hz: float | None = None) -> None:
    """Play a soft, zero-latency chime when Jarvice starts listening or prompts a test attempt."""
    sr = 24000
    if freq_hz is not None:
        dur = 0.08
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        env = np.sin(np.pi * np.linspace(0.0, 1.0, t.size, dtype=np.float32))
        chime = (0.14 * np.sin(2.0 * np.pi * freq_hz * t) * env).astype(np.float32)
    else:
        dur1 = 0.045
        dur2 = 0.065
        t1 = np.arange(int(sr * dur1), dtype=np.float32) / sr
        t2 = np.arange(int(sr * dur2), dtype=np.float32) / sr
        env1 = np.sin(np.pi * np.linspace(0.0, 1.0, t1.size, dtype=np.float32))
        env2 = np.sin(np.pi * np.linspace(0.0, 1.0, t2.size, dtype=np.float32))
        note1 = 0.12 * np.sin(2.0 * np.pi * 660.0 * t1) * env1
        note2 = 0.14 * np.sin(2.0 * np.pi * 880.0 * t2) * env2
        chime = np.concatenate((note1, note2)).astype(np.float32)

    try:
        sd.play(chime, samplerate=sr, device=output_device, blocking=True)
    except Exception:
        pass


def soft_limit(samples: np.ndarray, threshold: float = 0.80, ceiling: float = 0.98) -> np.ndarray:
    """Smoothly compress peaks above threshold toward ceiling so int16 output never hard-clips."""
    abs_x = np.abs(samples)
    over = abs_x > threshold
    if not np.any(over):
        return samples
    out = samples.copy()
    headroom = max(1e-4, ceiling - threshold)
    excess = (abs_x[over] - threshold) / headroom
    out[over] = np.sign(samples[over]) * (threshold + headroom * np.tanh(excess))
    return out


class RollingPeakNormalizer:
    """Peak-aware rolling-window normalizer with gain cap, peak ceiling, and soft limiter."""

    def __init__(
        self,
        target_peak: float = 0.45,
        min_gain: float = 1.0,
        max_gain: float = 6.0,
        peak_ceiling: float = 0.90,
        window_frames: int = 10,
        min_active_peak: float = 0.015,
    ) -> None:
        self.target_peak = float(target_peak)
        self.min_gain = max(1.0, float(min_gain))
        self.max_gain = max(self.min_gain, float(max_gain))
        self.peak_ceiling = float(max(0.50, min(0.95, peak_ceiling)))
        self.min_active_peak = float(min_active_peak)
        self._peaks: deque[float] = deque(maxlen=max(1, int(window_frames)))
        self.gain = self.min_gain

    def reset(self) -> None:
        self._peaks.clear()
        self.gain = self.min_gain

    def process(self, pcm_int16: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
        """Return (normalized_int16, applied_gain, raw_rms, out_rms, raw_peak)."""
        flt = pcm_int16.astype(np.float32) / 32768.0
        raw_rms = float(np.sqrt(np.mean(np.square(flt)))) if flt.size else 0.0
        raw_peak = float(np.max(np.abs(flt))) if flt.size else 0.0
        self._peaks.append(raw_peak)
        ref_peak = max(self._peaks) if self._peaks else raw_peak

        if ref_peak >= self.min_active_peak:
            desired = float(np.clip(self.target_peak / max(ref_peak, 1e-6), self.min_gain, self.max_gain))
            alpha = 0.45 if desired < self.gain else 0.25
            self.gain = (1.0 - alpha) * self.gain + alpha * desired
        else:
            self.gain = 0.85 * self.gain + 0.15 * self.min_gain

        # Instantaneous peak guard: never let current boosted frame exceed peak_ceiling
        safe_gain = self.gain
        if raw_peak > 1e-6 and (raw_peak * safe_gain) > self.peak_ceiling:
            safe_gain = max(1.0, self.peak_ceiling / raw_peak)

        if abs(safe_gain - 1.0) < 1e-3 and raw_peak <= 0.80:
            return pcm_int16, safe_gain, raw_rms, raw_rms, raw_peak

        boosted = soft_limit(flt * safe_gain, threshold=0.80, ceiling=self.peak_ceiling)
        out_rms = float(np.sqrt(np.mean(np.square(boosted)))) if boosted.size else 0.0
        out_int16 = np.clip(np.rint(boosted * 32768.0), -32768, 32767).astype(np.int16)
        return out_int16, safe_gain, raw_rms, out_rms, raw_peak


class AutomaticGainNormalizer:
    """AGC with configurable min/max gain and soft limiter to prevent clipped wake frames."""

    def __init__(
        self,
        target_rms: float = 0.08,
        min_gain: float = 1.0,
        max_gain: float = 6.0,
        min_active_rms: float = 0.0025,
    ) -> None:
        self.target_rms = target_rms
        self.min_gain = max(1.0, min_gain)
        self.max_gain = max(self.min_gain, max_gain)
        self.min_active_rms = min_active_rms
        self.gain = self.min_gain

    def reset(self) -> None:
        self.gain = self.min_gain

    def process(self, pcm_int16: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
        """Return (normalized_int16, applied_gain, raw_rms, out_rms, raw_peak)."""
        flt = pcm_int16.astype(np.float32) / 32768.0
        raw_rms = float(np.sqrt(np.mean(np.square(flt)))) if flt.size else 0.0
        raw_peak = float(np.max(np.abs(flt))) if flt.size else 0.0

        if raw_rms >= self.min_active_rms:
            desired = float(np.clip(self.target_rms / raw_rms, self.min_gain, self.max_gain))
            alpha = 0.35 if desired < self.gain else 0.20
            self.gain = (1.0 - alpha) * self.gain + alpha * desired
        else:
            self.gain = 0.92 * self.gain + 0.08 * self.min_gain

        boosted = soft_limit(flt * self.gain, threshold=0.80, ceiling=0.90)
        out_rms = float(np.sqrt(np.mean(np.square(boosted)))) if boosted.size else 0.0
        out_int16 = np.clip(np.rint(boosted * 32768.0), -32768, 32767).astype(np.int16)
        return out_int16, self.gain, raw_rms, out_rms, raw_peak


def build_wake_normalizer(wake_cfg: WakeWordConfig) -> RollingPeakNormalizer | AutomaticGainNormalizer:
    """Shared normalizer builder used identically by live mode, --wake-test, and replay."""
    mode = str(getattr(wake_cfg, "gain_mode", "peak") or "peak").strip().lower()
    if mode == "rms":
        return AutomaticGainNormalizer(
            target_rms=wake_cfg.target_rms,
            min_gain=wake_cfg.wake_min_gain,
            max_gain=wake_cfg.max_gain,
        )
    return RollingPeakNormalizer(
        target_peak=float(getattr(wake_cfg, "wake_target_peak", 0.45)),
        min_gain=wake_cfg.wake_min_gain,
        max_gain=wake_cfg.max_gain,
        peak_ceiling=float(getattr(wake_cfg, "wake_peak_ceiling", 0.90)),
        window_frames=int(getattr(wake_cfg, "wake_peak_window_frames", 10)),
    )


class GlobalHotkeyListener:
    """Zero-CPU Win32 RegisterHotKey listener running on a dedicated message thread."""

    def __init__(self, hotkey_spec: str, callback: Callable[[], None]) -> None:
        self.hotkey_spec = hotkey_spec
        self.callback = callback
        self._mods, self._vk = parse_hotkey(hotkey_spec)
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._registered = False
        self._hotkey_id = 1

    @property
    def active(self) -> bool:
        return self._registered

    def start(self) -> bool:
        """Start the hotkey message loop thread and return True if registration succeeded."""
        if self._thread is not None and self._thread.is_alive():
            return self._registered

        self._ready.clear()
        self._thread = threading.Thread(target=self._run_loop, name="JarviceHotkeyThread", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return self._registered

    def _run_loop(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = int(kernel32.GetCurrentThreadId())

        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        ok = bool(user32.RegisterHotKey(None, self._hotkey_id, self._mods, self._vk))
        self._registered = ok
        if not ok:
            err = ctypes.GetLastError()
            logger.warning("RegisterHotKey('%s') failed with Win32 error %d", self.hotkey_spec, err)
            self._ready.set()
            return

        logger.info("Global hotkey '%s' registered.", self.hotkey_spec)
        self._ready.set()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == _WM_HOTKEY and msg.wParam == self._hotkey_id:
                    try:
                        self.callback()
                    except Exception:
                        logger.exception("Error inside hotkey callback")
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            user32.UnregisterHotKey(None, self._hotkey_id)
            self._registered = False

    def stop(self) -> None:
        """Unregister hotkey and terminate the message loop thread."""
        if self._thread_id is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        self._thread = None
        self._thread_id = None


class WakeWordDetector:
    """Lightweight local openwakeword detector with M-of-N frame window OR single-frame trigger rule."""

    FRAME_SAMPLES = 1280  # 80ms at 16 kHz

    def __init__(self, cfg: WakeWordConfig) -> None:
        self.cfg = cfg
        self._model = None
        self._model_key: str | None = None
        self._streak: int = 0
        required = max(1, int(cfg.consecutive_frames))
        win = max(required, int(getattr(cfg, "frame_window", required) or required))
        self._score_window: deque[float] = deque(maxlen=win)

    def _resolve_verifier_models(self) -> dict[str, str]:
        if not getattr(self.cfg, "custom_verifier_enabled", False):
            return {}
        raw_path = str(getattr(self.cfg, "custom_verifier_path", "") or "").strip()
        if not raw_path:
            return {}
        vpath = Path(raw_path).expanduser()
        if not vpath.is_absolute():
            from jarvice.config import PROJECT_ROOT
            vpath = PROJECT_ROOT / vpath
        if not vpath.exists():
            logger.warning("custom_verifier_enabled=true but verifier file missing: %s", vpath)
            return {}
        return {self.cfg.model: str(vpath)}

    def load(self) -> None:
        """Load the lightweight ONNX wake-word model (with optional custom verifier), downloading only if missing."""
        if self._model is not None:
            return
        import openwakeword
        from openwakeword.model import Model

        verifiers = self._resolve_verifier_models()
        model_kwargs: dict[str, Any] = {
            "wakeword_models": [self.cfg.model],
            "inference_framework": "onnx",
        }
        if verifiers:
            model_kwargs["custom_verifier_models"] = verifiers
            model_kwargs["custom_verifier_threshold"] = float(
                getattr(self.cfg, "custom_verifier_threshold", 0.10)
            )

        try:
            self._model = Model(**model_kwargs)
        except Exception:
            openwakeword.utils.download_models([self.cfg.model])
            self._model = Model(**model_kwargs)

        keys = list(self._model.models.keys())
        self._model_key = keys[0] if keys else self.cfg.model
        if verifiers:
            logger.info("Loaded openwakeword model '%s' with custom verifier", self._model_key)
        else:
            logger.info("Loaded openwakeword model '%s'", self._model_key)

    def reset(self) -> None:
        """Clear internal feature buffers, streak, and sliding score window."""
        self._streak = 0
        self._score_window.clear()
        if self._model is not None:
            self._model.reset()

    def predict_frame(self, pcm_int16: np.ndarray) -> float:
        """Score a single 1280-sample 16 kHz mono int16 frame."""
        self.load()
        assert self._model is not None
        scores = self._model.predict(pcm_int16)
        if self._model_key and self._model_key in scores:
            return float(scores[self._model_key])
        return float(max(scores.values())) if scores else 0.0

    def step_and_check(self, pcm_int16: np.ndarray) -> tuple[float, bool, int]:
        """Trigger if M of last N frames >= threshold (e.g. 2 of 3) OR single frame >= single_frame_threshold."""
        score = self.predict_frame(pcm_int16)
        required = max(1, int(self.cfg.consecutive_frames))
        win_len = max(required, int(getattr(self.cfg, "frame_window", required) or required))
        if self._score_window.maxlen != win_len:
            self._score_window = deque(self._score_window, maxlen=win_len)

        self._score_window.append(score)
        if win_len <= required:
            if score >= self.cfg.threshold or score >= self.cfg.single_frame_threshold:
                self._streak += 1
            else:
                self._streak = 0
            win_hits = self._streak
        else:
            win_hits = sum(1 for s in self._score_window if s >= self.cfg.threshold)
            self._streak = win_hits

        if score >= self.cfg.single_frame_threshold:
            return score, True, max(1, win_hits)

        triggered = win_hits >= required
        return score, triggered, win_hits


class WakeListener:
    """Listens simultaneously for 'Hey Jarvis' wake word and global Ctrl+Alt+J hotkey."""

    def __init__(
        self,
        wake_cfg: WakeWordConfig,
        audio_cfg: AudioConfig,
        *,
        stt: Any | None = None,
        song_stt: Any | None = None,
        verify_fn: Callable[[np.ndarray, float], tuple[bool, str, str, float]] | None = None,
        logs_dir: Path | None = None,
    ) -> None:
        self.wake_cfg = wake_cfg
        self.audio_cfg = audio_cfg
        self.detector = WakeWordDetector(wake_cfg)
        self.agc = build_wake_normalizer(wake_cfg)
        self._stt = stt
        self._song_stt = song_stt
        self._verify_fn = verify_fn
        self._logs_dir = logs_dir
        self._hotkey_event = threading.Event()
        self._hotkey = GlobalHotkeyListener(wake_cfg.hotkey, self._on_hotkey)
        self._cooldown_until = 0.0
        self._paused = threading.Event()
        window_s = float(getattr(wake_cfg, "wake_verify_window_s", 1.5) or 1.5)
        self._ring_maxlen = max(1, int(round(window_s * audio_cfg.sample_rate / WakeWordDetector.FRAME_SAMPLES)))
        self._ring_buffer: deque[np.ndarray] = deque(maxlen=self._ring_maxlen)

    def _on_hotkey(self) -> None:
        self._hotkey_event.set()

    @property
    def hotkey_active(self) -> bool:
        return self._hotkey.active

    @property
    def is_paused(self) -> bool:
        """Whether wake-word detection is currently paused (e.g. during wake ack playback)."""
        return self._paused.is_set()

    def pause(self) -> None:
        """Pause wake-word scoring and reset internal detector buffers."""
        self._paused.set()
        self.detector.reset()
        self._ring_buffer.clear()

    def resume(self, cooldown_s: float | None = None) -> None:
        """Resume wake-word scoring with a post-playback cooldown to avoid self-triggering."""
        delay = self.wake_cfg.cooldown_s if cooldown_s is None else cooldown_s
        self.detector.reset()
        self._ring_buffer.clear()
        self._cooldown_until = max(self._cooldown_until, time.monotonic() + max(0.0, delay))
        self._paused.clear()

    def start_hotkey(self) -> bool:
        """Register the global hotkey so it remains active while Jarvice is idle."""
        return self._hotkey.start()

    def stop(self) -> None:
        """Release global hotkey resources."""
        self._hotkey.stop()

    def wait_for_wake(
        self,
        stop_event: threading.Event | None = None,
        enable_mic: bool = True,
        on_level: Callable[[float], None] | None = None,
        debug: bool = False,
    ) -> WakeEvent | None:
        """Block efficiently until wake word or hotkey triggers (or stop_event is set)."""
        if self._hotkey_event.is_set():
            self._hotkey_event.clear()
            return WakeEvent(source="hotkey", score=1.0)

        if not enable_mic:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return None
                if self._hotkey_event.wait(timeout=0.2):
                    self._hotkey_event.clear()
                    return WakeEvent(source="hotkey", score=1.0)

        self.detector.load()
        self.detector.reset()
        frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)

        def _audio_cb(indata: np.ndarray, frames: int, time_info, status) -> None:
            del frames, time_info, status
            try:
                frame_queue.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        last_debug_t = time.monotonic()
        win_peak_score = 0.0
        win_peak_rms = 0.0
        win_last_score = 0.0
        win_last_boosted_rms = 0.0
        win_last_gain = self.agc.min_gain
        win_last_streak = 0
        total_frames = 0
        hot_frames = 0
        warned_hot_mic = False

        with sd.InputStream(
            samplerate=self.audio_cfg.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=WakeWordDetector.FRAME_SAMPLES,
            device=self.audio_cfg.input_device,
            callback=_audio_cb,
        ):
            while True:
                if stop_event is not None and stop_event.is_set():
                    return None

                if self._hotkey_event.is_set():
                    self._hotkey_event.clear()
                    self.detector.reset()
                    self._cooldown_until = time.monotonic() + self.wake_cfg.cooldown_s
                    return WakeEvent(source="hotkey", score=1.0)

                try:
                    frame = frame_queue.get(timeout=0.08)
                except queue.Empty:
                    continue

                if self.wake_cfg.auto_gain:
                    proc_frame, gain, raw_rms, out_rms, raw_peak = self.agc.process(frame)
                else:
                    flt = frame.astype(np.float32) / 32768.0
                    raw_rms = float(np.sqrt(np.mean(np.square(flt)))) if flt.size else 0.0
                    raw_peak = float(np.max(np.abs(flt))) if flt.size else 0.0
                    proc_frame = np.clip(soft_limit(flt) * 32767.0, -32767, 32767).astype(np.int16)
                    out_rms = raw_rms
                    gain = 1.0

                total_frames += 1
                if raw_peak > 0.95:
                    hot_frames += 1
                    if not warned_hot_mic and total_frames >= 50 and (hot_frames / total_frames) > 0.01:
                        warned_hot_mic = True
                        logger.warning(
                            "Raw mic peak exceeded 0.95 on %.1f%% of frames (%d/%d); "
                            "lower Windows mic input level if wake accuracy suffers.",
                            100.0 * hot_frames / total_frames,
                            hot_frames,
                            total_frames,
                        )

                if on_level is not None:
                    on_level(min(1.0, out_rms / 0.15))

                now_m = time.monotonic()
                if self._paused.is_set() or now_m < self._cooldown_until:
                    continue

                self._ring_buffer.append(proc_frame.astype(np.float32) / 32768.0)
                score, triggered, streak = self.detector.step_and_check(proc_frame)
                win_last_score = score
                win_last_boosted_rms = out_rms
                win_last_gain = gain
                win_last_streak = streak
                if score > win_peak_score:
                    win_peak_score = score
                if raw_rms > win_peak_rms:
                    win_peak_rms = raw_rms

                if debug and (now_m - last_debug_t) >= 0.5:
                    print(
                        f"  [WakeDebug] rms={win_peak_rms:.4f} norm_rms={win_last_boosted_rms:.4f} "
                        f"gain={win_last_gain:.1f}x raw_peak={raw_peak:.2f} | score={win_last_score:.3f} "
                        f"peak={win_peak_score:.3f} thresh={self.wake_cfg.threshold:.2f}/"
                        f"{self.wake_cfg.single_frame_threshold:.2f} "
                        f"streak={win_last_streak}/{self.wake_cfg.consecutive_frames}",
                        flush=True,
                    )
                    last_debug_t = now_m
                    win_peak_score = 0.0
                    win_peak_rms = 0.0

                if triggered:
                    clip = (
                        np.concatenate(list(self._ring_buffer)).astype(np.float32, copy=False)
                        if self._ring_buffer
                        else np.zeros(0, dtype=np.float32)
                    )
                    if self._verify_fn is not None:
                        try:
                            accepted, method, transcript, latency_s = self._verify_fn(clip, score)
                        except Exception as exc:
                            logger.warning("Custom wake verify failed non-fatally: %s", exc)
                            accepted, method, transcript, latency_s = (
                                False,
                                f"verify_error:{type(exc).__name__}",
                                "",
                                0.0,
                            )
                    else:
                        accepted, method, transcript, latency_s = verify_wake_audio(
                            clip,
                            score,
                            self.wake_cfg,
                            stt=self._stt,
                            song_stt=self._song_stt,
                        )

                    try:
                        log_wake_candidate(
                            score=score,
                            gain=gain,
                            verified=accepted,
                            method=method,
                            transcript=transcript,
                            latency_s=latency_s,
                            logs_dir=self._logs_dir,
                        )
                    except Exception as exc:
                        logger.debug("Could not write wake_candidates.log: %s", exc)

                    if accepted:
                        if debug or method != "verify_disabled":
                            ver_detail = (
                                f"method={method}"
                                + (f" text={transcript!r}" if transcript else "")
                                + f" latency={latency_s:.3f}s"
                            )
                            print(
                                f"  [Wake verify: ACCEPTED score={score:.3f} gain={gain:.1f}x | {ver_detail}]",
                                flush=True,
                            )
                        self.detector.reset()
                        self._ring_buffer.clear()
                        self._cooldown_until = time.monotonic() + self.wake_cfg.cooldown_s
                        return WakeEvent(
                            source="wake_word",
                            score=score,
                            gain=gain,
                            verified=True,
                            verify_method=method,
                            verify_transcript=transcript,
                            verify_latency_s=latency_s,
                        )

                    print(
                        f"  [Wake verify: REJECTED score={score:.3f} gain={gain:.1f}x | "
                        f"method={method} text={transcript!r} latency={latency_s:.3f}s]",
                        flush=True,
                    )
                    self.detector.reset()
                    self._ring_buffer.clear()


def _save_pcm16_wav(wav_path: Path, frames: list[np.ndarray], sample_rate: int = 16000) -> None:
    """Save raw 16 kHz mono int16 PCM frames to a WAV file using pathlib."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.concatenate(frames).astype(np.int16, copy=False) if frames else np.zeros(0, dtype=np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _capture_frames_from_mic(duration_s: float, audio_cfg: AudioConfig) -> list[np.ndarray]:
    """Record fixed duration of 1280-sample 16 kHz mono int16 frames from sounddevice."""
    target_frames = max(1, int(round(duration_s * audio_cfg.sample_rate / WakeWordDetector.FRAME_SAMPLES)))
    q: queue.Queue[np.ndarray] = queue.Queue()

    def _cb(indata: np.ndarray, frames: int, time_info, status) -> None:
        del frames, time_info, status
        q.put(indata[:, 0].copy())

    collected: list[np.ndarray] = []
    with sd.InputStream(
        samplerate=audio_cfg.sample_rate,
        channels=1,
        dtype="int16",
        blocksize=WakeWordDetector.FRAME_SAMPLES,
        device=audio_cfg.input_device,
        callback=_cb,
    ):
        deadline = time.monotonic() + duration_s + 1.5
        while len(collected) < target_frames and time.monotonic() < deadline:
            try:
                collected.append(q.get(timeout=0.2))
            except queue.Empty:
                continue
    return collected


def suggest_wake_threshold(
    cfg: WakeWordConfig,
    attempts: list[AttemptMetrics],
    false_triggers: int,
    bg_peak_score: float,
) -> float:
    """Compute a suggested openwakeword threshold from valid spoken misses and background peaks."""
    spoken_misses = [a.peak_score for a in attempts if not a.hit and not a.no_speech]
    if spoken_misses:
        reachable = [p for p in spoken_misses if p >= 0.08]
        base = min(reachable) if reachable else max(spoken_misses)
        suggested = max(0.11, min(float(cfg.threshold), round(base * 0.85, 2)))
        return round(suggested, 2)
    if false_triggers >= 2:
        return round(min(0.45, max(float(cfg.threshold) + 0.05, bg_peak_score + 0.03)), 2)
    return round(float(cfg.threshold), 2)


def build_wake_recommendation(
    cfg: WakeWordConfig,
    attempts: list[AttemptMetrics],
    false_triggers: int,
    bg_peak_score: float,
    hot_frame_ratio: float,
) -> str:
    """Generate a non-destructive tuning recommendation from Phase A & Phase B metrics."""
    valid = [a for a in attempts if not a.no_speech]
    hits = sum(1 for a in valid if a.hit)
    denom = len(valid) if valid else len(attempts)
    notes: list[str] = []

    if hot_frame_ratio > 0.01 or any(a.clipped for a in valid):
        notes.append(
            f"Mic is too hot: raw peak exceeded 0.95 on {hot_frame_ratio * 100:.1f}% of frames. "
            "Lower your Windows microphone input level/boost."
        )

    avg_peak = float(np.mean([a.peak_score for a in valid])) if valid else 0.0
    suggested = suggest_wake_threshold(cfg, attempts, false_triggers, bg_peak_score)
    if valid and hits < max(1, int(round(0.8 * len(valid)))):
        if avg_peak < cfg.threshold:
            notes.append(
                f"Low hit rate ({hits}/{denom} valid attempts, avg peak={avg_peak:.3f}). "
                f"Try lowering wake_word.threshold to ~{suggested:.2f} or training a custom verifier."
            )
        else:
            notes.append(
                f"Missed {denom - hits} valid attempts despite avg peak={avg_peak:.3f}. "
                f"Suggested threshold ~{suggested:.2f} or lower single_frame_threshold toward 0.35."
            )

    if false_triggers >= 2:
        notes.append(
            f"Observed {false_triggers} background false triggers (bg peak={bg_peak_score:.3f}). "
            "Keep wake_verify: true or raise threshold by +0.05."
        )
    elif valid and hits >= max(1, int(round(0.8 * len(valid)))) and false_triggers == 0 and hot_frame_ratio <= 0.01:
        notes.append(
            f"Good balance ({hits}/{denom} valid hits, 0 false triggers). Current config looks solid."
        )

    return " ".join(notes) if notes else "Review attempt scores above and adjust config.yaml manually."


def run_wake_test_session(
    wake_cfg: WakeWordConfig,
    audio_cfg: AudioConfig,
    samples_dir: Path,
    detector: WakeWordDetector | None = None,
    capture_fn: Callable[[float], list[np.ndarray]] | None = None,
    beep_fn: Callable[[], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    print_fn: Callable[[str], None] = print,
    num_attempts: int = 10,
    attempt_duration_s: float = 4.0,
    background_duration_s: float = 60.0,
    logs_dir: Path | None = None,
    precheck_fn: Callable[[], list[np.ndarray]] | None = None,
) -> WakeTestSummary:
    """Run --wake-test: precheck + 10 prompted attempts (beep+0.5s+4s) + 60s background check + log."""
    det = detector or WakeWordDetector(wake_cfg)
    det.load()
    agc = build_wake_normalizer(wake_cfg)
    grab = capture_fn or (lambda dur: _capture_frames_from_mic(dur, audio_cfg))
    beep = beep_fn or (lambda: play_wake_chime(output_device=audio_cfg.output_device, freq_hz=880.0))

    transcript_lines: list[str] = []

    def _emit(msg: str) -> None:
        transcript_lines.append(msg)
        print_fn(msg)

    samples_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = time.strftime("%Y%m%d_%H%M%S")
    archive_dir = samples_dir / f"run_{run_stamp}"
    archive_dir.mkdir(parents=True, exist_ok=True)

    win_len = max(int(wake_cfg.consecutive_frames), int(getattr(wake_cfg, "frame_window", 3) or 3))
    _emit(
        f"=== Wake Word Diagnostic (--wake-test) ===\n"
        f"Config: threshold={wake_cfg.threshold:.2f}, single_frame={wake_cfg.single_frame_threshold:.2f}, "
        f"rule={wake_cfg.consecutive_frames}_of_{win_len}, gain_mode={getattr(wake_cfg, 'gain_mode', 'peak')}, "
        f"target_peak={getattr(wake_cfg, 'wake_target_peak', 0.45):.2f}, "
        f"min_gain={wake_cfg.wake_min_gain:.1f}, max_gain={wake_cfg.max_gain:.1f}, cooldown={wake_cfg.cooldown_s:.1f}s\n"
        f"Saving attempts to: {samples_dir} (archive: {archive_dir})"
    )

    # Upfront clipping pre-check on live mic (or injected precheck_fn)
    pre_frames: list[np.ndarray] = []
    if precheck_fn is not None:
        pre_frames = precheck_fn()
    elif capture_fn is None:
        pre_frames = _capture_frames_from_mic(0.4, audio_cfg)
    if pre_frames:
        pre_pcm = np.concatenate(pre_frames).astype(np.float32) / 32768.0
        pre_peak = float(np.max(np.abs(pre_pcm))) if pre_pcm.size else 0.0
        if pre_peak >= 0.95:
            _emit(
                f"WARNING: Mic raw peak is already clipping at start ({pre_peak:.3f} >= 0.95)! "
                "Lower Windows microphone input level/boost before speaking."
            )

    attempts: list[AttemptMetrics] = []
    total_frames = 0
    hot_frames = 0
    warned_clip_start = False

    _emit(f"\n--- Phase A: {num_attempts} Prompted Attempts (beep -> 0.5s wait -> {attempt_duration_s:.0f}s capture) ---")
    for idx in range(1, num_attempts + 1):
        det.reset()
        agc.reset()
        _emit(f"[{idx}/{num_attempts}] Say 'Hey Jarvis' after the beep...")
        beep()
        sleep_fn(0.5)
        frames = grab(attempt_duration_s)

        wav_path = samples_dir / f"attempt_{idx:02d}.wav"
        _save_pcm16_wav(wav_path, frames, sample_rate=audio_cfg.sample_rate)
        _save_pcm16_wav(archive_dir / f"attempt_{idx:02d}.wav", frames, sample_rate=audio_cfg.sample_rate)

        peak_score = 0.0
        frames_above = 0
        raw_peak_max = 0.0
        gains: list[float] = []
        hit = False

        for frame in frames:
            if wake_cfg.auto_gain:
                proc, gain, _raw_rms, _out_rms, raw_peak = agc.process(frame)
            else:
                flt = frame.astype(np.float32) / 32768.0
                raw_peak = float(np.max(np.abs(flt))) if flt.size else 0.0
                proc = frame
                gain = 1.0

            total_frames += 1
            if raw_peak > 0.95:
                hot_frames += 1
            raw_peak_max = max(raw_peak_max, raw_peak)
            gains.append(gain)

            score, triggered, _ = det.step_and_check(proc)
            peak_score = max(peak_score, score)
            if score >= wake_cfg.threshold:
                frames_above += 1
            if triggered:
                hit = True

        avg_gain = float(np.mean(gains)) if gains else 1.0
        clipped = raw_peak_max >= 0.95
        no_speech = raw_peak_max < 0.05
        if clipped and not warned_clip_start:
            warned_clip_start = True
            _emit(f"  ! WARNING: Raw mic clipped (raw_peak={raw_peak_max:.3f} >= 0.95); lower mic gain.")

        metrics = AttemptMetrics(
            attempt=idx,
            hit=False if no_speech else hit,
            peak_score=peak_score,
            frames_above_threshold=frames_above,
            raw_peak=raw_peak_max,
            gain_used=avg_gain,
            clipped=clipped,
            wav_path=wav_path,
            no_speech=no_speech,
        )
        attempts.append(metrics)
        tag = "NO SPEECH HEARD" if no_speech else ("HIT " if metrics.hit else "MISS")
        _emit(
            f"  -> {tag} | peak_score={peak_score:.3f} | "
            f"frames>={wake_cfg.threshold:.2f}: {frames_above:2d} | raw_peak={raw_peak_max:.3f} | "
            f"avg_gain={avg_gain:.2f}x | triggered={'yes' if metrics.hit else 'no'} | "
            f"clipped={'yes' if clipped else 'no'}"
        )
        sleep_fn(0.4)

    valid_attempts_list = [a for a in attempts if not a.no_speech]
    no_speech_count = sum(1 for a in attempts if a.no_speech)
    clipped_count = sum(1 for a in valid_attempts_list if a.clipped)
    hits = sum(1 for a in valid_attempts_list if a.hit)
    miss_peaks = [round(a.peak_score, 3) for a in valid_attempts_list if not a.hit]

    denom = len(valid_attempts_list)
    excl_note = f" ({no_speech_count} excluded: no speech heard <0.05)" if no_speech_count else ""
    _emit(f"\nPhase A Result: {hits}/{denom} hits{excl_note}")
    _emit("Attempt | Peak  | AvgGain | Triggered | Frames>=Thresh | RawPeak | Status")
    for a in attempts:
        status = "no_speech" if a.no_speech else ("clipped" if a.clipped else "clean")
        _emit(
            f"  {a.attempt:2d}    | {a.peak_score:.3f} |  {a.gain_used:4.2f}x  | "
            f"   {'yes' if a.hit else 'no '}    |       {a.frames_above_threshold:2d}       |  "
            f"{a.raw_peak:.3f}  | {status}"
        )
    miss_display = ", ".join(f"{p:.3f}" for p in miss_peaks) if miss_peaks else "none"
    _emit(f"Miss peak scores (spoken only): {miss_display}")

    _emit(
        f"\n--- Phase B: {background_duration_s:.0f}s Background False-Trigger Test ---\n"
        "Play a YouTube video or talk normally without saying 'Hey Jarvis'..."
    )
    det.reset()
    agc.reset()
    bg_frames = grab(background_duration_s)
    bg_wav_path = samples_dir / "background.wav"
    _save_pcm16_wav(bg_wav_path, bg_frames, sample_rate=audio_cfg.sample_rate)
    _save_pcm16_wav(archive_dir / "background.wav", bg_frames, sample_rate=audio_cfg.sample_rate)

    false_triggers = 0
    bg_peak_score = 0.0
    cooldown_frames = max(1, int(round(wake_cfg.cooldown_s * audio_cfg.sample_rate / WakeWordDetector.FRAME_SAMPLES)))
    cooldown_remaining = 0

    for frame in bg_frames:
        if wake_cfg.auto_gain:
            proc, _gain, _raw_rms, _out_rms, raw_peak = agc.process(frame)
        else:
            flt = frame.astype(np.float32) / 32768.0
            raw_peak = float(np.max(np.abs(flt))) if flt.size else 0.0
            proc = frame

        total_frames += 1
        if raw_peak > 0.95:
            hot_frames += 1

        if cooldown_remaining > 0:
            cooldown_remaining -= 1
            continue

        score, triggered, _ = det.step_and_check(proc)
        bg_peak_score = max(bg_peak_score, score)
        if triggered:
            false_triggers += 1
            det.reset()
            cooldown_remaining = cooldown_frames

    hot_ratio = (hot_frames / total_frames) if total_frames else 0.0
    _emit(
        f"Phase B Result: {false_triggers} false trigger(s) in {background_duration_s:.0f}s "
        f"(bg peak_score={bg_peak_score:.3f}, raw_peak>0.95 frames={hot_frames}/{total_frames})"
    )
    if hot_ratio > 0.01:
        _emit(
            f"WARNING: Raw mic peak exceeded 0.95 on {hot_ratio * 100:.1f}% of frames!"
        )

    suggested = suggest_wake_threshold(wake_cfg, attempts, false_triggers, bg_peak_score)
    recommendation = build_wake_recommendation(wake_cfg, attempts, false_triggers, bg_peak_score, hot_ratio)
    _emit(f"Suggested threshold: {suggested:.2f}")
    _emit(f"\nRecommendation (no files modified): {recommendation}")

    target_logs_dir = logs_dir if logs_dir is not None else (samples_dir.parent.parent / "logs")
    written_log = log_wake_test("\n".join(transcript_lines), logs_dir=target_logs_dir)
    _emit(f"Saved wake test log to: {written_log}")

    return WakeTestSummary(
        attempts=attempts,
        hits=hits,
        false_triggers=false_triggers,
        bg_peak_score=bg_peak_score,
        hot_frame_ratio=hot_ratio,
        recommendation=recommendation,
        miss_peaks=miss_peaks,
        suggested_threshold=suggested,
        log_path=written_log,
        valid_attempts=denom,
        no_speech_count=no_speech_count,
        clipped_attempts=clipped_count,
        background_wav_path=bg_wav_path,
    )
