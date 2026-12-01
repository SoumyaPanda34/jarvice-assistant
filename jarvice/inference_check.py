"""Forward-pass helpers for --check-models: prove the bundled models really run (not just load).

Everything here is check-only: the runtime STT / wake / VAD settings are never changed.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
WAKE_FRAME = 1280  # 80 ms of 16 kHz audio, what openwakeword expects per predict()
VAD_WINDOW = 512
# Model / model-asset files whose Python-level reads from site-packages would mean "not bundled".
_MODEL_SUFFIXES = {".onnx", ".ort", ".tflite", ".bin", ".pt", ".pkl", ".safetensors", ".model"}
_MODEL_FILENAMES = {"tokenizer.json", "vocabulary.txt", "vocabulary.json", "config.json", "preprocessor_config.json"}


def synthetic_speechlike_audio(seconds: float = 3.0, sr: int = SAMPLE_RATE, seed: int = 7) -> np.ndarray:
    """Deterministic voiced, formant-shaped signal with two "syllable" bursts (float32, peak 0.5)."""
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 130.0 + 25.0 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 40):
        h = k * f0
        gain = (
            np.exp(-(((h - 700.0) / 180.0) ** 2))
            + 0.7 * np.exp(-(((h - 1200.0) / 220.0) ** 2))
            + 0.35 * np.exp(-(((h - 2600.0) / 300.0) ** 2))
            + 0.03
        )
        sig += np.where(h < 7800.0, gain / k, 0.0) * np.sin(k * phase)
    env = 0.5 * (1.0 - np.cos(2 * np.pi * 4.0 * t))
    gate = ((t > 0.3) & (t < 1.3)) | ((t > 1.6) & (t < 2.7))
    sig *= env * gate
    sig += np.random.default_rng(seed).normal(0.0, 0.003, n)
    peak = float(np.max(np.abs(sig))) or 1.0
    return (0.5 * sig / peak).astype(np.float32)


def to_int16(audio: np.ndarray) -> np.ndarray:
    return (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)


def resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int = SAMPLE_RATE) -> np.ndarray:
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr or data.size == 0:
        return data
    n_out = int(round(data.size * dst_sr / src_sr))
    x_old = np.linspace(0.0, 1.0, data.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, data).astype(np.float32)


# --------------------------------------------------------------------------- provenance recorders


class OnnxSessionRecorder:
    """Record the model path of every onnxruntime.InferenceSession created inside the block."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        self._original: Any = None

    def __enter__(self) -> "OnnxSessionRecorder":
        import onnxruntime

        self._original = onnxruntime.InferenceSession
        recorder = self
        original = self._original

        class _RecordingSession(original):  # type: ignore[misc, valid-type]
            def __init__(self, path_or_bytes: Any, *args: Any, **kwargs: Any) -> None:
                if isinstance(path_or_bytes, (str, os.PathLike)):
                    recorder.paths.append(str(path_or_bytes))
                else:
                    recorder.paths.append("<in-memory bytes>")
                super().__init__(path_or_bytes, *args, **kwargs)

        onnxruntime.InferenceSession = _RecordingSession
        return self

    def __exit__(self, *_exc: object) -> None:
        import onnxruntime

        if self._original is not None:
            onnxruntime.InferenceSession = self._original


@dataclass
class _AuditState:
    active: bool = False
    data_opens: list[str] = field(default_factory=list)


_AUDIT = _AuditState()
_AUDIT_INSTALLED = False


def _audit_hook(event: str, args: tuple) -> None:
    if not _AUDIT.active or event != "open" or not args:
        return
    target = args[0]
    if isinstance(target, bytes):
        target = target.decode(errors="ignore")
    if not isinstance(target, str):
        return
    low = target.replace("/", "\\").lower()
    name = Path(low).name
    if "site-packages" in low and (Path(low).suffix in _MODEL_SUFFIXES or name in _MODEL_FILENAMES):
        _AUDIT.data_opens.append(target)


class SitePackagesDataAudit:
    """Count Python-level opens of model files (onnx/bin/tokenizer...) under any site-packages folder."""

    def __enter__(self) -> "SitePackagesDataAudit":
        global _AUDIT_INSTALLED
        if not _AUDIT_INSTALLED:
            sys.addaudithook(_audit_hook)  # hooks cannot be removed; the flag below turns it off
            _AUDIT_INSTALLED = True
        _AUDIT.data_opens = []
        _AUDIT.active = True
        return self

    def __exit__(self, *_exc: object) -> None:
        _AUDIT.active = False

    @property
    def data_opens(self) -> list[str]:
        return list(_AUDIT.data_opens)


# --------------------------------------------------------------------------- forward passes


@dataclass(slots=True)
class PassResult:
    ok: bool
    detail: str


def wake_forward_pass(detector: Any, audio: np.ndarray) -> PassResult:
    """Stream audio through openwakeword Model.predict() frame by frame (melspec -> embedding -> classifier)."""
    model = detector._model
    pre = getattr(model, "preprocessor", None)
    before = np.array(pre.feature_buffer[-1], copy=True) if pre is not None else None
    pcm = to_int16(audio)
    frames = pcm.size // WAKE_FRAME
    t0 = time.perf_counter()
    scores = [float(detector.predict_frame(pcm[i * WAKE_FRAME:(i + 1) * WAKE_FRAME])) for i in range(frames)]
    elapsed = time.perf_counter() - t0
    after = np.array(pre.feature_buffer[-1], copy=True) if pre is not None else None
    embedding_updated = before is not None and after is not None and not np.array_equal(before, after)
    finite = bool(scores) and all(np.isfinite(s) and 0.0 <= s <= 1.0 for s in scores)
    ok = finite and frames > 0 and embedding_updated
    return PassResult(
        ok,
        f"frames={frames} max_score={max(scores) if scores else 0.0:.3f} embedding_updated={embedding_updated} "
        f"scores_finite={finite} time={elapsed:.2f}s",
    )


def vad_forward_pass(audio: np.ndarray) -> PassResult:
    """Run Silero VAD (faster-whisper's ONNX wrapper) on real windows of the synthetic audio and on silence."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps, get_vad_model

    model = get_vad_model()
    data = np.asarray(audio, dtype=np.float32)
    pad = (-data.size) % VAD_WINDOW
    padded = np.pad(data, (0, pad))
    t0 = time.perf_counter()
    probs = np.asarray(model(padded)).reshape(-1)
    silence = np.asarray(model(np.zeros(VAD_WINDOW * 32, dtype=np.float32))).reshape(-1)
    segments = get_speech_timestamps(data, VadOptions())
    elapsed = time.perf_counter() - t0
    expected = padded.size // VAD_WINDOW
    finite = probs.size == expected and bool(np.all(np.isfinite(probs))) and bool(np.all((probs >= 0) & (probs <= 1)))
    ok = finite and silence.size == 32 and float(silence.max()) < 0.5
    return PassResult(
        ok,
        f"windows={probs.size}/{expected} max_prob={float(probs.max()):.3f} silence_max={float(silence.max()):.3f} "
        f"speech_segments={len(segments)} time={elapsed:.2f}s",
    )


def whisper_forward_pass(whisper_model: Any, audio: np.ndarray, language: str = "en") -> PassResult:
    """Full encoder + greedy decoder pass (VAD filter off so the decoder always runs)."""
    t0 = time.perf_counter()
    segments, info = whisper_model.transcribe(
        np.asarray(audio, dtype=np.float32),
        language=language or "en",
        beam_size=1,
        vad_filter=False,
        without_timestamps=True,
        condition_on_previous_text=False,
        max_new_tokens=12,  # a tone has no words; cap the greedy loop so the check stays fast
    )
    seg_list = list(segments)  # decoding is lazy: consuming the generator runs ctranslate2 generate()
    elapsed = time.perf_counter() - t0
    text = " ".join(str(getattr(s, "text", "")).strip() for s in seg_list).strip()
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    ok = abs(duration - audio.size / SAMPLE_RATE) < 0.05
    return PassResult(ok, f"duration={duration:.2f}s segments={len(seg_list)} text={text[:60]!r} time={elapsed:.2f}s")


def cudnn_next_to_ctranslate2() -> str:
    try:
        import importlib.util

        spec = importlib.util.find_spec("ctranslate2")
        folder = Path(list(spec.submodule_search_locations)[0]) if spec and spec.submodule_search_locations else None
    except Exception:
        folder = None
    if folder is None:
        return "unknown"
    return "present" if any(folder.glob("cudnn64_*.dll")) else "absent"


def sapi_speech_probe(tts_cfg: Any, detector: Any, whisper_model: Any, phrase: str = "Hey Jarvis. What time is it?") -> str:
    """Informational end-to-end probe with the offline Windows voice (never fails the check)."""
    from dataclasses import replace

    from jarvice.audio.tts import TTSEngine

    engine = TTSEngine(replace(tts_cfg, metallic_reverb=False))
    samples, sr = engine.synthesize_offline(phrase)
    audio = resample_linear(samples, sr)
    peak = float(np.max(np.abs(audio))) or 1.0
    audio = (0.6 * audio / peak).astype(np.float32)
    lead = np.zeros(SAMPLE_RATE, dtype=np.float32)  # 1 s silence so openwakeword's window starts clean
    stream = np.concatenate([lead, audio, lead])
    pcm = to_int16(stream)
    wake_max = max(
        float(detector.predict_frame(pcm[i * WAKE_FRAME:(i + 1) * WAKE_FRAME])) for i in range(pcm.size // WAKE_FRAME)
    )
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    speech_s = sum(s["end"] - s["start"] for s in get_speech_timestamps(stream, VadOptions())) / SAMPLE_RATE
    segments, _ = whisper_model.transcribe(
        stream, language="en", beam_size=1, vad_filter=False, without_timestamps=True, max_new_tokens=24
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return f"wake_max={wake_max:.3f} vad_speech={speech_s:.2f}s text={text!r}"
