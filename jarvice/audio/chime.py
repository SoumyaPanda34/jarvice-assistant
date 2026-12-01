"""Crisp Siri-style rising two-tone wake chime (precomputed once, zero synthesis lag)."""

from __future__ import annotations

import functools

import numpy as np

CHIME_SAMPLE_RATE = 24000
_NOTE1_HZ = 1046.5  # C6
_NOTE2_HZ = 1568.0  # G6 (a rising fifth)
_NOTE1_S = 0.075
_NOTE2_S = 0.120
_OVERLAP_S = 0.015
_PEAK = 0.22


def _bell(freq_hz: float, dur_s: float, sr: int) -> np.ndarray:
    """Short bell-like tone: 4 ms attack, exponential decay, soft 2nd harmonic, click-free tail."""
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    attack = np.minimum(1.0, t / 0.004)
    decay = np.exp(-t / (dur_s * 0.35))
    tail = np.ones(n, dtype=np.float32)
    fade = max(1, int(sr * 0.008))
    tail[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * freq_hz * t) + 0.18 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
    return (tone * attack * decay * tail).astype(np.float32)


@functools.lru_cache(maxsize=4)
def build_siri_chime(sr: int = CHIME_SAMPLE_RATE) -> np.ndarray:
    """Return the cached mono float32 chime buffer (~0.18 s, peak ~0.22, rising C6 -> G6)."""
    n1 = _bell(_NOTE1_HZ, _NOTE1_S, sr)
    n2 = _bell(_NOTE2_HZ, _NOTE2_S, sr)
    start2 = int(sr * (_NOTE1_S - _OVERLAP_S))
    out = np.zeros(start2 + n2.size, dtype=np.float32)
    out[: n1.size] += 0.85 * n1
    out[start2 : start2 + n2.size] += n2
    peak = float(np.max(np.abs(out))) or 1.0
    out *= _PEAK / peak
    out.setflags(write=False)
    return out


def play_siri_chime(output_device: int | str | None = None, **_kwargs: object) -> None:
    """Play the chime (blocking ~0.18 s so the mic never hears it). Never raises."""
    try:
        import sounddevice as sd

        sd.play(build_siri_chime(), samplerate=CHIME_SAMPLE_RATE, device=output_device, blocking=True)
    except Exception:
        pass
