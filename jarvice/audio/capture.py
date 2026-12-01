"""Microphone capture and voice-activity endpointing via sounddevice."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd

from jarvice.config import AudioConfig


def compute_rms(samples: np.ndarray) -> float:
    """Compute root-mean-square energy of an audio buffer."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


@dataclass(slots=True)
class CaptureResult:
    """Captured speech utterance and timing metadata."""

    audio: np.ndarray
    sample_rate: int
    duration_s: float
    peak_rms: float
    vad_stopped_at: float
    last_speech_at: float


class VoiceActivityDetector:
    """Block-based adaptive RMS voice-activity detector for speech endpointing."""

    def __init__(
        self,
        cfg: AudioConfig,
        block_size: int = 480,
        silence_duration_s: float | None = None,
    ) -> None:
        self.cfg = cfg
        self.block_size = block_size
        self.block_duration_s = block_size / float(cfg.sample_rate)

        effective_silence = silence_duration_s if silence_duration_s is not None else cfg.silence_duration_s
        self.pre_roll_blocks = max(1, round(cfg.pre_roll_s / self.block_duration_s))
        self.silence_limit_blocks = max(1, round(effective_silence / self.block_duration_s))
        self.min_speech_blocks = max(1, round(cfg.min_speech_s / self.block_duration_s))
        self.max_blocks = max(1, round(cfg.max_record_s / self.block_duration_s))
        self.tail_keep_blocks = max(1, round(0.15 / self.block_duration_s))

        self.noise_floor: float = cfg.vad_rms_threshold * 0.5
        self.triggered: bool = False
        self.pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_blocks)
        self.recorded: list[np.ndarray] = []
        self.active_blocks: int = 0
        self.silence_blocks: int = 0
        self.peak_rms: float = 0.0
        self.last_speech_at: float = 0.0

    @property
    def threshold(self) -> float:
        """Current adaptive RMS threshold for speech detection."""
        return max(self.cfg.vad_rms_threshold, self.noise_floor * self.cfg.vad_noise_multiplier)

    def reset(self) -> None:
        """Reset state between utterances."""
        self.triggered = False
        self.pre_roll.clear()
        self.recorded.clear()
        self.active_blocks = 0
        self.silence_blocks = 0
        self.peak_rms = 0.0
        self.last_speech_at = 0.0

    def process_block(self, block: np.ndarray, timestamp: float | None = None) -> tuple[bool, float]:
        """Feed one mono float32 audio block. Returns (utterance_complete, rms)."""
        now = timestamp if timestamp is not None else time.perf_counter()
        mono = np.asarray(block, dtype=np.float32).reshape(-1)
        rms = compute_rms(mono)

        if not self.triggered:
            if rms >= self.threshold:
                self.triggered = True
                self.recorded = list(self.pre_roll)
                self.recorded.append(mono.copy())
                self.pre_roll.clear()
                self.active_blocks = 1
                self.silence_blocks = 0
                self.peak_rms = rms
                self.last_speech_at = now
            else:
                self.pre_roll.append(mono.copy())
                # Smoothly track ambient background noise without drifting into speech.
                self.noise_floor = 0.9 * self.noise_floor + 0.1 * min(rms, self.cfg.vad_rms_threshold)
            return False, rms

        self.recorded.append(mono.copy())
        if rms > self.peak_rms:
            self.peak_rms = rms

        if rms >= self.threshold:
            self.active_blocks += 1
            self.silence_blocks = 0
            self.last_speech_at = now
        else:
            self.silence_blocks += 1

        if len(self.recorded) >= self.max_blocks:
            return True, rms

        if self.silence_blocks >= self.silence_limit_blocks:
            if self.active_blocks >= self.min_speech_blocks:
                return True, rms
            # Ignore short accidental noises (coughs, keyboard clicks) and keep listening.
            self.reset()

        return False, rms

    def build_audio(self) -> np.ndarray:
        """Concatenate captured speech frames while trimming excessive trailing silence."""
        if not self.recorded:
            return np.zeros(0, dtype=np.float32)

        trim_count = max(0, self.silence_blocks - self.tail_keep_blocks)
        frames = self.recorded[:-trim_count] if trim_count > 0 else self.recorded
        if not frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(frames).astype(np.float32, copy=False)


class MicRecorder:
    """Records a single spoken utterance using sounddevice and VAD endpointing."""

    def __init__(self, cfg: AudioConfig, block_size: int = 480) -> None:
        self.cfg = cfg
        self.block_size = block_size

    @staticmethod
    def list_input_devices() -> list[dict]:
        """Return available audio input devices."""
        devices = sd.query_devices()
        return [
            {"index": idx, "name": dev["name"], "channels": dev["max_input_channels"]}
            for idx, dev in enumerate(devices)
            if dev["max_input_channels"] > 0
        ]

    def record_utterance(
        self,
        timeout_s: float | None = None,
        on_level: Callable[[float], None] | None = None,
        stop_event: threading.Event | None = None,
        silence_duration_s: float | None = None,
        on_speech_start: Callable[[], None] | None = None,
    ) -> CaptureResult | None:
        """Listen until speech starts and ends (or timeout_s expires before speech starts)."""
        audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        vad = VoiceActivityDetector(
            self.cfg,
            block_size=self.block_size,
            silence_duration_s=silence_duration_s,
        )
        started_at = time.perf_counter()
        notified_speech = False

        def _callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            del frames, time_info, status
            audio_queue.put(indata[:, 0].copy())

        with sd.InputStream(
            samplerate=self.cfg.sample_rate,
            channels=self.cfg.channels,
            dtype="float32",
            blocksize=self.block_size,
            device=self.cfg.input_device,
            callback=_callback,
        ):
            while True:
                if stop_event is not None and stop_event.is_set():
                    return None

                if not vad.triggered and timeout_s is not None:
                    if (time.perf_counter() - started_at) >= timeout_s:
                        return None

                try:
                    block = audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                was_triggered = vad.triggered
                now = time.perf_counter()
                done, rms = vad.process_block(block, timestamp=now)
                if (not was_triggered) and vad.triggered and not notified_speech:
                    notified_speech = True
                    if on_speech_start is not None:
                        try:
                            on_speech_start()
                        except Exception:
                            pass
                if not vad.triggered:
                    notified_speech = False
                if on_level is not None:
                    on_level(min(1.0, rms / 0.15))

                if done:
                    audio = vad.build_audio()
                    if audio.size == 0:
                        return None
                    return CaptureResult(
                        audio=audio,
                        sample_rate=self.cfg.sample_rate,
                        duration_s=audio.size / float(self.cfg.sample_rate),
                        peak_rms=vad.peak_rms,
                        vad_stopped_at=now,
                        last_speech_at=vad.last_speech_at or now,
                    )
