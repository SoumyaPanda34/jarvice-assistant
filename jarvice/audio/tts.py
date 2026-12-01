"""Neural TTS via edge-tts (streaming) with metallic/reverb DSP and pyttsx3 fallback."""

from __future__ import annotations

import asyncio
import ctypes
import io
import logging
import queue
import re
import tempfile
import threading
import time
import wave
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import av
import edge_tts
import numpy as np
import sounddevice as sd

from jarvice.audio.capture import compute_rms
from jarvice.brain.context import get_level_prewarm_phrases, sanitize_tts_text
from jarvice.config import TTSConfig
from jarvice.net import ConnectivityTracker, default_network

logger = logging.getLogger("jarvice.tts")

_REVERB_TAPS: tuple[tuple[float, float], ...] = (
    (0.006, 0.28),
    (0.012, 0.22),
    (0.019, 0.16),
    (0.031, 0.10),
    (0.047, 0.06),
)


@dataclass(slots=True)
class TTSResult:
    """Metadata for a completed speech synthesis and playback call."""

    backend: str
    synth_s: float
    playback_started_at: float
    total_s: float


def apply_metallic_reverb(
    samples: np.ndarray,
    sample_rate: int,
    mix: float = 0.22,
) -> np.ndarray:
    """Apply a subtle multi-tap metallic/room sheen without muddying speech."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0 or mix <= 0.0:
        return mono

    tail_samples = int(0.08 * sample_rate)
    dry = np.pad(mono, (0, tail_samples), mode="constant")
    wet = np.zeros_like(dry)

    for delay_s, gain in _REVERB_TAPS:
        delay = int(delay_s * sample_rate)
        if 0 < delay < dry.size:
            wet[delay:] += dry[:-delay] * gain

    if wet.size > 1:
        wet[1:] = wet[1:] - 0.35 * wet[:-1]

    clamped_mix = float(np.clip(mix, 0.0, 0.6))
    blended = (1.0 - clamped_mix) * dry + clamped_mix * wet
    peak = float(np.max(np.abs(blended))) if blended.size else 0.0
    if peak > 0.96:
        blended = blended * (0.96 / peak)
    return blended.astype(np.float32, copy=False)


class StatefulMetallicReverb:
    """Chunk-wise streaming version of apply_metallic_reverb with seamless overlap."""

    def __init__(self, sample_rate: int, mix: float = 0.22) -> None:
        self.sample_rate = sample_rate
        self.mix = float(np.clip(mix, 0.0, 0.6))
        self._delays = [(max(1, int(delay_s * sample_rate)), gain) for delay_s, gain in _REVERB_TAPS]
        self._max_delay = max(d for d, _ in self._delays) + 2
        self._history = np.zeros(self._max_delay, dtype=np.float32)
        self._prev_wet = np.float32(0.0)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Process one mono float32 chunk and return wet-blended samples."""
        mono = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if mono.size == 0 or self.mix <= 0.0:
            return mono

        extended = np.concatenate((self._history, mono))
        wet_full = np.zeros(mono.size, dtype=np.float32)
        h_len = self._history.size

        for delay, gain in self._delays:
            start = h_len - delay
            wet_full += extended[start : start + mono.size] * gain

        # High-pass emphasis matching batch mode across chunk boundaries.
        wet_hp = np.empty_like(wet_full)
        wet_hp[0] = wet_full[0] - 0.35 * self._prev_wet
        if wet_full.size > 1:
            wet_hp[1:] = wet_full[1:] - 0.35 * wet_full[:-1]
        self._prev_wet = wet_full[-1]

        self._history = extended[-self._max_delay :].copy()
        blended = (1.0 - self.mix) * mono + self.mix * wet_hp
        return np.clip(blended, -0.96, 0.96).astype(np.float32, copy=False)

    def flush(self) -> np.ndarray:
        """Emit remaining reverb tail after the final audio chunk."""
        tail_len = int(0.08 * self.sample_rate)
        if tail_len <= 0 or self.mix <= 0.0:
            return np.zeros(0, dtype=np.float32)
        return self.process(np.zeros(tail_len, dtype=np.float32))


class StreamingMP3Decoder:
    """Incremental MP3 byte-chunk decoder using PyAV (zero external ffmpeg.exe)."""

    def __init__(self, target_sample_rate: int = 24000) -> None:
        self._codec = av.CodecContext.create("mp3", "r")
        self._resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sample_rate)

    def feed(self, data: bytes) -> np.ndarray:
        """Decode incoming MP3 bytes into mono float32 PCM samples."""
        if not data:
            return np.zeros(0, dtype=np.float32)
        chunks: list[np.ndarray] = []
        for pkt in self._codec.parse(data):
            for frame in self._codec.decode(pkt):
                for rs in self._resampler.resample(frame):
                    arr = rs.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                    if arr.size:
                        chunks.append(arr)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def flush(self) -> np.ndarray:
        """Flush buffered MP3 frames and resampler tail."""
        chunks: list[np.ndarray] = []
        for pkt in self._codec.parse(b""):
            for frame in self._codec.decode(pkt):
                for rs in self._resampler.resample(frame):
                    arr = rs.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                    if arr.size:
                        chunks.append(arr)
        for frame in self._codec.decode(None):
            for rs in self._resampler.resample(frame):
                arr = rs.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                if arr.size:
                    chunks.append(arr)
        for rs in self._resampler.resample(None):
            arr = rs.to_ndarray().reshape(-1).astype(np.float32, copy=False)
            if arr.size:
                chunks.append(arr)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def decode_mp3_bytes(mp3_bytes: bytes, target_sample_rate: int = 24000) -> tuple[np.ndarray, int]:
    """Decode complete in-memory MP3 audio from edge-tts using PyAV."""
    if not mp3_bytes:
        return np.zeros(0, dtype=np.float32), target_sample_rate

    resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sample_rate)
    chunks: list[np.ndarray] = []

    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                if arr.size:
                    chunks.append(arr)
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
            if arr.size:
                chunks.append(arr)

    if not chunks:
        return np.zeros(0, dtype=np.float32), target_sample_rate
    return np.concatenate(chunks).astype(np.float32, copy=False), target_sample_rate


def _read_wav_mono_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a PCM WAV file generated by SAPI5/pyttsx3 as mono float32 samples."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if not raw:
        return np.zeros(0, dtype=np.float32), sample_rate

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32, copy=False), sample_rate


def _classify_tts_exc(exc: BaseException) -> str:
    """Return a concise failure label ('timed out', 'DNS', or exception class name) for 1-line console logs."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timeout" in name or "timed out" in msg:
        return "timed out"
    if "getaddrinfo" in msg or "dns" in msg or "name resolution" in msg or isinstance(exc, OSError):
        return "DNS"
    return type(exc).__name__


def _split_tts_clauses(text: str) -> list[str]:
    """Split text into short spoken clauses on ', . ; :' for low-latency offline pipelining."""
    clean = (text or "").strip()
    if not clean:
        return []
    parts = [c.strip() for c in re.split(r"(?<=[,.;:])\s+", clean) if c.strip()]
    return parts or [clean]


class TTSEngine:
    """Speaks text using streaming edge-tts (British male neural) with offline pyttsx3 fallback."""

    def __init__(
        self,
        cfg: TTSConfig,
        output_device: int | str | None = None,
        network: ConnectivityTracker | None = None,
    ) -> None:
        self.cfg = cfg
        self.output_device = output_device
        self.network = network or default_network
        self._stop_event = threading.Event()
        self._play_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._phrase_cache: OrderedDict[str, tuple[np.ndarray, int]] = OrderedDict()
        self._cache_limit = 128
        self._turn_lock = threading.Lock()
        self._turn_active: bool = False
        self._turn_generation: int = 0
        self._prewarm_stats: dict[str, int] = {
            "started": 0,
            "completed": 0,
            "deferred": 0,
            "skipped_turn_active": 0,
            "discarded_late": 0,
        }
        self._consecutive_tts_failures: int = 0
        self._pyttsx3_voice_id: str | None = None
        self._pyttsx3_voice_resolved: bool = False

    def set_turn_active(self, active: bool) -> None:
        """Mark whether a live voice turn is active (wake -> return to idle)."""
        with self._turn_lock:
            new_val = bool(active)
            if new_val:
                self._turn_generation += 1
            self._turn_active = new_val

    def is_turn_active(self) -> bool:
        """Return True while a voice turn (wake -> listen -> think -> speak) is active."""
        with self._turn_lock:
            return self._turn_active

    def _get_turn_gen(self) -> int:
        with self._turn_lock:
            return self._turn_generation

    def _bump_turn_gen(self) -> None:
        with self._turn_lock:
            self._turn_generation += 1

    def _inc_prewarm_stat(self, key: str, delta: int = 1) -> int:
        with self._turn_lock:
            self._prewarm_stats[key] = int(self._prewarm_stats.get(key, 0)) + delta
            return self._prewarm_stats[key]

    def get_prewarm_stats(self) -> dict[str, int]:
        """Return a snapshot of prewarm telemetry counters."""
        with self._turn_lock:
            return dict(self._prewarm_stats)

    def is_speaking(self) -> bool:
        """Return True while audio synthesis/playback holds the speaker lock."""
        return self._play_lock.locked()

    def stop(self) -> None:
        """Interrupt active playback."""
        self._stop_event.set()
        try:
            sd.stop()
        except Exception:
            pass

    def is_cached(self, text: str) -> bool:
        """Return True if a phrase is already warm in the in-memory audio cache."""
        with self._cache_lock:
            return text.strip() in self._phrase_cache

    def _cache_get(self, key: str) -> tuple[np.ndarray, int] | None:
        with self._cache_lock:
            item = self._phrase_cache.get(key)
            if item is not None:
                self._phrase_cache.move_to_end(key)
            return item

    def _cache_put(self, key: str, samples: np.ndarray, sr: int) -> None:
        if len(key) > 96 or samples.size == 0:
            return
        with self._cache_lock:
            self._phrase_cache[key] = (samples, sr)
            self._phrase_cache.move_to_end(key)
            while len(self._phrase_cache) > self._cache_limit:
                self._phrase_cache.popitem(last=False)

    def prewarm_phrases(
        self,
        phrases: list[str],
        wait_timeout_s: float | None = None,
        *,
        is_busy_fn: Callable[[], bool] | None = None,
    ) -> threading.Thread | None:
        """Warm short common replies concurrently so cached playback starts almost instantly."""
        if self.network.is_network_offline(reprobe_after_s=10.0) or self.network.is_tts_degraded():
            return None
        targets = [p.strip() for p in phrases if p.strip() and not self.is_cached(p)]
        if not targets:
            return None

        done = threading.Event()

        def _is_busy() -> bool:
            return self.is_turn_active() or self.is_speaking() or (is_busy_fn is not None and is_busy_fn())

        async def _warm_all() -> None:
            sem = asyncio.Semaphore(6)

            async def _warm_one(phrase: str) -> None:
                async with sem:
                    if _is_busy():
                        stat_key = "skipped_turn_active" if self.is_turn_active() else "deferred"
                        cnt = self._inc_prewarm_stat(stat_key)
                        logger.info(
                            "[tts prewarm] skipped startup phrase '%s' (%s=%d)", phrase, stat_key, cnt
                        )
                        return
                    start_gen = self._get_turn_gen()
                    self._inc_prewarm_stat("started")
                    try:
                        mp3_bytes = await asyncio.wait_for(self._fetch_edge_mp3(phrase), timeout=5.0)
                        samples, sr = decode_mp3_bytes(mp3_bytes, target_sample_rate=self.cfg.sample_rate)
                        if self.cfg.metallic_reverb:
                            samples = apply_metallic_reverb(samples, sr, mix=self.cfg.reverb_mix)
                        if self._get_turn_gen() != start_gen or _is_busy():
                            cnt = self._inc_prewarm_stat("discarded_late")
                            logger.info(
                                "[tts prewarm] discarded late startup result for '%s' (discarded=%d)", phrase, cnt
                            )
                            return
                        self._cache_put(phrase, samples, sr)
                        self._inc_prewarm_stat("completed")
                    except Exception:
                        pass

            await asyncio.gather(*(_warm_one(p) for p in targets))

        def _worker() -> None:
            try:
                asyncio.run(_warm_all())
            finally:
                done.set()

        thread = threading.Thread(target=_worker, name="JarviceTTSPrewarm", daemon=True)
        thread.start()
        if wait_timeout_s is not None and wait_timeout_s > 0:
            done.wait(timeout=wait_timeout_s)
        return thread

    def prewarm_level_replies_async(
        self,
        phrases: list[str] | None = None,
        *,
        after_thread: threading.Thread | None = None,
        is_busy_fn: Callable[[], bool] | None = None,
        synth_fn: Callable[[str], tuple[np.ndarray, int]] | None = None,
        poll_interval_s: float = 0.25,
        wait_timeout_s: float | None = None,
    ) -> threading.Thread | None:
        """Low-priority background prewarm for level replies; pauses when turn is active/speaking and discards late results."""
        if self.network.is_network_offline(reprobe_after_s=10.0) or self.network.is_tts_degraded():
            return None
        targets = [p.strip() for p in (phrases if phrases is not None else get_level_prewarm_phrases()) if p.strip()]
        if not targets:
            return None

        done = threading.Event()

        def _is_busy() -> bool:
            return self.is_turn_active() or self.is_speaking() or (is_busy_fn is not None and is_busy_fn())

        def _worker() -> None:
            try:
                try:
                    ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -2)
                except Exception:
                    pass
                if after_thread is not None and after_thread.is_alive():
                    after_thread.join()

                for phrase in targets:
                    if self.is_cached(phrase):
                        continue
                    logged_defer = False
                    while _is_busy():
                        if not logged_defer:
                            logged_defer = True
                            stat_key = "skipped_turn_active" if self.is_turn_active() else "deferred"
                            cnt = self._inc_prewarm_stat(stat_key)
                            logger.info(
                                "[tts prewarm] deferred level prewarm for '%s' (turn_active=%s, %s=%d)",
                                phrase,
                                self.is_turn_active(),
                                stat_key,
                                cnt,
                            )
                        if self.network.is_network_offline() or self.network.is_tts_degraded():
                            return
                        time.sleep(max(0.005, float(poll_interval_s)))
                    if self.network.is_network_offline() or self.network.is_tts_degraded():
                        return
                    start_gen = self._get_turn_gen()
                    if _is_busy():
                        continue
                    self._inc_prewarm_stat("started")
                    if synth_fn is not None:
                        samples, sr = synth_fn(phrase)
                    else:
                        samples, sr = self.synthesize_online(phrase, timeout_s=5.0)
                    if self._get_turn_gen() != start_gen or _is_busy():
                        cnt = self._inc_prewarm_stat("discarded_late")
                        logger.info(
                            "[tts prewarm] discarded late level result for '%s' (arrived during/after active turn, discarded=%d)",
                            phrase,
                            cnt,
                        )
                        continue
                    self._cache_put(phrase, samples, sr)
                    self._inc_prewarm_stat("completed")
            except Exception:
                return
            finally:
                done.set()

        thread = threading.Thread(target=_worker, name="JarviceTTSLevelPrewarm", daemon=True)
        thread.start()
        if wait_timeout_s is not None and wait_timeout_s > 0:
            done.wait(timeout=wait_timeout_s)
        return thread

    async def _fetch_edge_mp3(self, text: str) -> bytes:
        communicate = edge_tts.Communicate(
            text=text,
            voice=self.cfg.voice,
            rate=self.cfg.rate,
            pitch=self.cfg.pitch,
            volume=self.cfg.volume,
        )
        buf = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        if not buf:
            raise RuntimeError("edge-tts returned no audio bytes")
        return bytes(buf)

    def synthesize_online(self, text: str, timeout_s: float = 6.0) -> tuple[np.ndarray, int]:
        """Synthesize complete speech with edge-tts and decode to mono float32 PCM."""
        async def _runner() -> bytes:
            return await asyncio.wait_for(self._fetch_edge_mp3(text), timeout=timeout_s)

        mp3_bytes = asyncio.run(_runner())
        samples, sr = decode_mp3_bytes(mp3_bytes, target_sample_rate=self.cfg.sample_rate)
        if self.cfg.metallic_reverb:
            samples = apply_metallic_reverb(samples, sr, mix=self.cfg.reverb_mix)
        return samples, sr

    def synthesize_offline(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize speech offline via Windows SAPI5 (pyttsx3) into memory via temp WAV."""
        import pyttsx3

        co_init = False
        try:
            hr = ctypes.windll.ole32.CoInitialize(None)
            co_init = hr in (0, 1)
        except Exception:
            co_init = False

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                wav_path = Path(tmpdir) / "jarvice_offline.wav"
                engine = pyttsx3.init()
                engine.setProperty("rate", self.cfg.pyttsx3_rate)

                if self._pyttsx3_voice_resolved:
                    if self._pyttsx3_voice_id:
                        engine.setProperty("voice", self._pyttsx3_voice_id)
                else:
                    voices = engine.getProperty("voices") or []
                    chosen_voice_id: str | None = None
                    for voice in voices:
                        vname = f"{getattr(voice, 'name', '')} {getattr(voice, 'id', '')}".lower()
                        if "george" in vname or "en-gb" in vname or "hazel" in vname or "david" in vname:
                            chosen_voice_id = voice.id
                            break
                    self._pyttsx3_voice_id = chosen_voice_id
                    self._pyttsx3_voice_resolved = True
                    if chosen_voice_id:
                        engine.setProperty("voice", chosen_voice_id)

                engine.save_to_file(text, str(wav_path))
                engine.runAndWait()
                engine.stop()

                if not wav_path.exists() or wav_path.stat().st_size <= 44:
                    raise RuntimeError("pyttsx3 did not produce WAV output")

                samples, sr = _read_wav_mono_float32(wav_path)
                if self.cfg.metallic_reverb:
                    samples = apply_metallic_reverb(samples, sr, mix=self.cfg.reverb_mix)
                return samples, sr
        finally:
            if co_init:
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass

    def _play_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        on_amplitude: Callable[[float], None] | None = None,
        on_playback_start: Callable[[], None] | None = None,
    ) -> float:
        """Play float32 mono PCM in 30ms chunks while reporting amplitude."""
        self._stop_event.clear()
        chunk_size = max(1, int(sample_rate * 0.03))
        playback_started_at = time.perf_counter()

        with sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=self.output_device,
        ) as stream:
            if on_playback_start is not None:
                on_playback_start()
            playback_started_at = time.perf_counter()

            for offset in range(0, samples.size, chunk_size):
                if self._stop_event.is_set():
                    break
                chunk = samples[offset : offset + chunk_size]
                if on_amplitude is not None:
                    on_amplitude(min(1.0, compute_rms(chunk) / 0.25))
                stream.write(chunk.reshape(-1, 1))

        if on_amplitude is not None:
            on_amplitude(0.0)
        return playback_started_at

    def _speak_streaming_online(
        self,
        text: str,
        first_chunk_timeout_s: float = 3.0,
        chunk_timeout_s: float = 5.0,
        on_amplitude: Callable[[float], None] | None = None,
        on_playback_start: Callable[[], None] | None = None,
    ) -> tuple[float, float]:
        """Stream edge-tts MP3 chunks directly to sounddevice as they arrive."""
        pcm_queue: queue.Queue[np.ndarray | BaseException | None] = queue.Queue()
        sr = self.cfg.sample_rate
        decoder = StreamingMP3Decoder(target_sample_rate=sr)
        reverb = StatefulMetallicReverb(sr, mix=self.cfg.reverb_mix) if self.cfg.metallic_reverb else None
        recorded_pcm: list[np.ndarray] = []

        def _producer() -> None:
            async def _stream_task() -> None:
                communicate = edge_tts.Communicate(
                    text=text,
                    voice=self.cfg.voice,
                    rate=self.cfg.rate,
                    pitch=self.cfg.pitch,
                    volume=self.cfg.volume,
                )
                got_audio = False
                stream_gen = communicate.stream()
                try:
                    while True:
                        step_timeout = first_chunk_timeout_s if not got_audio else chunk_timeout_s
                        try:
                            chunk = await asyncio.wait_for(stream_gen.__anext__(), timeout=step_timeout)
                        except StopAsyncIteration:
                            break
                        if self._stop_event.is_set():
                            break
                        if chunk.get("type") != "audio":
                            continue
                        pcm = decoder.feed(chunk["data"])
                        if pcm.size:
                            got_audio = True
                            if reverb is not None:
                                pcm = reverb.process(pcm)
                            recorded_pcm.append(pcm)
                            pcm_queue.put(pcm)
                finally:
                    await stream_gen.aclose()

                tail = decoder.flush()
                if tail.size:
                    got_audio = True
                    if reverb is not None:
                        tail = reverb.process(tail)
                    recorded_pcm.append(tail)
                    pcm_queue.put(tail)
                if reverb is not None and got_audio:
                    rev_tail = reverb.flush()
                    if rev_tail.size:
                        recorded_pcm.append(rev_tail)
                        pcm_queue.put(rev_tail)
                if not got_audio and not self._stop_event.is_set():
                    raise RuntimeError("edge-tts returned no audio chunks")

            try:
                asyncio.run(_stream_task())
            except BaseException as exc:
                pcm_queue.put(exc)
            finally:
                pcm_queue.put(None)

        self._stop_event.clear()
        start = time.perf_counter()
        producer = threading.Thread(target=_producer, daemon=True)
        producer.start()

        first_item = pcm_queue.get(timeout=first_chunk_timeout_s + 1.5)
        if isinstance(first_item, BaseException):
            producer.join(timeout=1.0)
            raise first_item
        if first_item is None:
            producer.join(timeout=1.0)
            raise RuntimeError("edge-tts stream ended without audio")

        first_chunk_elapsed = time.perf_counter() - start
        chunk_size = max(1, int(sr * 0.03))
        playback_started_at = time.perf_counter()

        with sd.OutputStream(
            samplerate=sr,
            channels=1,
            dtype="float32",
            device=self.output_device,
        ) as stream:
            if on_playback_start is not None:
                on_playback_start()
            playback_started_at = time.perf_counter()

            pending: np.ndarray | BaseException | None = first_item
            while pending is not None:
                if isinstance(pending, BaseException):
                    raise pending
                for offset in range(0, pending.size, chunk_size):
                    if self._stop_event.is_set():
                        break
                    sub = pending[offset : offset + chunk_size]
                    if on_amplitude is not None:
                        on_amplitude(min(1.0, compute_rms(sub) / 0.25))
                    stream.write(sub.reshape(-1, 1))
                if self._stop_event.is_set():
                    break
                pending = pcm_queue.get(timeout=chunk_timeout_s + 1.5)

        if on_amplitude is not None:
            on_amplitude(0.0)
        producer.join(timeout=1.0)

        if not self._stop_event.is_set() and recorded_pcm:
            self._cache_put(text, np.concatenate(recorded_pcm), sr)
        return first_chunk_elapsed, playback_started_at

    def _speak_offline_pipelined(
        self,
        text: str,
        start_ts: float,
        on_amplitude: Callable[[float], None] | None = None,
        on_playback_start: Callable[[], None] | None = None,
    ) -> TTSResult:
        """Synthesize and play offline clauses incrementally so first audio starts quickly."""
        clauses = _split_tts_clauses(text)
        # Keep mocked _play_samples test hooks working identically while pipelining real hardware playback
        custom_play_hook = (
            getattr(self._play_samples, "__func__", None) is not TTSEngine._play_samples
        )
        if len(clauses) <= 1 or custom_play_hook:
            samples, sr = self.synthesize_offline(text)
            synth_s = time.perf_counter() - start_ts
            playback_started_at = self._play_samples(
                samples, sr, on_amplitude=on_amplitude, on_playback_start=on_playback_start
            )
            return TTSResult(
                backend="pyttsx3",
                synth_s=synth_s,
                playback_started_at=playback_started_at,
                total_s=time.perf_counter() - start_ts,
            )

        self._stop_event.clear()
        s0, sr0 = self.synthesize_offline(clauses[0])
        first_synth_s = time.perf_counter() - start_ts

        clause_q: queue.Queue[tuple[np.ndarray, int] | BaseException | None] = queue.Queue()

        def _producer() -> None:
            try:
                for clause in clauses[1:]:
                    if self._stop_event.is_set():
                        break
                    clause_q.put(self.synthesize_offline(clause))
            except BaseException as exc:
                clause_q.put(exc)
            finally:
                clause_q.put(None)

        producer = threading.Thread(target=_producer, name="JarviceTTSOfflinePipe", daemon=True)
        producer.start()

        chunk_size = max(1, int(sr0 * 0.03))
        playback_started_at = time.perf_counter()
        try:
            with sd.OutputStream(
                samplerate=sr0,
                channels=1,
                dtype="float32",
                device=self.output_device,
            ) as stream:
                if on_playback_start is not None:
                    on_playback_start()
                playback_started_at = time.perf_counter()

                def _emit_chunked(buf: np.ndarray) -> None:
                    for offset in range(0, buf.size, chunk_size):
                        if self._stop_event.is_set():
                            break
                        sub = buf[offset : offset + chunk_size]
                        if on_amplitude is not None:
                            on_amplitude(min(1.0, compute_rms(sub) / 0.25))
                        stream.write(sub.reshape(-1, 1))

                _emit_chunked(s0)
                while True:
                    if self._stop_event.is_set():
                        break
                    item = clause_q.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    samples_i, _sr_i = item
                    _emit_chunked(samples_i)
        finally:
            if on_amplitude is not None:
                on_amplitude(0.0)
            producer.join(timeout=2.0)

        return TTSResult(
            backend="pyttsx3",
            synth_s=first_synth_s,
            playback_started_at=playback_started_at,
            total_s=time.perf_counter() - start_ts,
        )

    def speak_wait_ack(self, text: str = "One moment.", *, force_offline: bool = False) -> TTSResult | None:
        """Speak cached short wait acknowledgement cleanly without blocking on active playback or network."""
        clean_text = sanitize_tts_text(text).strip()
        if not clean_text:
            return None
        if not self._play_lock.acquire(blocking=False):
            return None
        try:
            start = time.perf_counter()
            if not force_offline:
                cached = self._cache_get(clean_text)
                if cached is not None:
                    samples, sr = cached
                    playback_started_at = self._play_samples(samples, sr)
                    return TTSResult(
                        backend="edge-tts(cache)",
                        synth_s=0.0,
                        playback_started_at=playback_started_at,
                        total_s=time.perf_counter() - start,
                    )
            return self._speak_offline_pipelined(clean_text, start)
        finally:
            self._play_lock.release()

    def speak(
        self,
        text: str,
        force_offline: bool = False,
        on_amplitude: Callable[[float], None] | None = None,
        on_playback_start: Callable[[], None] | None = None,
    ) -> TTSResult:
        """Synthesize and play text with streaming edge-tts, falling back to pyttsx3 if offline."""
        clean_text = sanitize_tts_text(text).strip()
        if not clean_text:
            now = time.perf_counter()
            return TTSResult(backend="none", synth_s=0.0, playback_started_at=now, total_s=0.0)

        with self._play_lock:
            self._bump_turn_gen()
            start = time.perf_counter()

            offline_now = self.network.is_network_offline(reprobe_after_s=10.0)
            tts_bad_now = False if offline_now else self.network.is_tts_degraded()
            use_offline_immediately = force_offline or offline_now or tts_bad_now
            if not use_offline_immediately:
                cached = self._cache_get(clean_text)
                if cached is not None:
                    samples, sr = cached
                    playback_started_at = self._play_samples(
                        samples, sr, on_amplitude=on_amplitude, on_playback_start=on_playback_start
                    )
                    return TTSResult(
                        backend="edge-tts(cache)",
                        synth_s=0.0,
                        playback_started_at=playback_started_at,
                        total_s=time.perf_counter() - start,
                    )

                try:
                    first_chunk_s, playback_started_at = self._speak_streaming_online(
                        clean_text,
                        first_chunk_timeout_s=self.cfg.connect_timeout_s,
                        on_amplitude=on_amplitude,
                        on_playback_start=on_playback_start,
                    )
                    self._consecutive_tts_failures = 0
                    self.network.mark_tts_healthy()
                    return TTSResult(
                        backend="edge-tts(stream)",
                        synth_s=first_chunk_s,
                        playback_started_at=playback_started_at,
                        total_s=time.perf_counter() - start,
                    )
                except Exception as exc1:
                    tag1 = _classify_tts_exc(exc1)
                    last_exc: Exception = exc1
                    # Confirm whether the internet is reachable; only degrade immediately when really offline or after 3 consecutive failed turns
                    if self.network.probe_network_online():
                        logger.warning(
                            "[tts] edge-tts %s (%s) after %.1fs - retrying",
                            tag1,
                            type(exc1).__name__,
                            self.cfg.connect_timeout_s,
                        )
                        logger.debug("edge-tts attempt 1/2 traceback", exc_info=exc1)
                        try:
                            first_chunk_s, playback_started_at = self._speak_streaming_online(
                                clean_text,
                                first_chunk_timeout_s=self.cfg.retry_timeout_s,
                                on_amplitude=on_amplitude,
                                on_playback_start=on_playback_start,
                            )
                            self._consecutive_tts_failures = 0
                            self.network.mark_tts_healthy()
                            return TTSResult(
                                backend="edge-tts(stream)",
                                synth_s=first_chunk_s,
                                playback_started_at=playback_started_at,
                                total_s=time.perf_counter() - start,
                            )
                        except Exception as exc2:
                            last_exc = exc2
                            tag2 = _classify_tts_exc(exc2)
                            if not self.network.probe_network_online():
                                reason = f"offline probe failed on retry ({type(exc2).__name__}: {exc2})"
                                logger.warning(
                                    "[tts] edge-tts retry failed (%s: %s, probe offline) - offline voice for 60s",
                                    tag2,
                                    type(exc2).__name__,
                                )
                                logger.debug("edge-tts retry 2/2 traceback", exc_info=exc2)
                                self.network.mark_tts_degraded(reason)
                            else:
                                self._consecutive_tts_failures += 1
                                if self._consecutive_tts_failures >= 3:
                                    reason = f"3 consecutive failed turns ({type(exc2).__name__}: {exc2})"
                                    logger.warning(
                                        "[tts] edge-tts retry failed 3/3 (%s: %s, probe online) - offline voice for 60s",
                                        tag2,
                                        type(exc2).__name__,
                                    )
                                    logger.debug("edge-tts retry 2/2 traceback", exc_info=exc2)
                                    self.network.mark_tts_degraded(reason)
                                else:
                                    logger.warning(
                                        "[tts] edge-tts retry failed (%s: %s, probe online %d/3) - offline voice for this reply only",
                                        tag2,
                                        type(exc2).__name__,
                                        self._consecutive_tts_failures,
                                    )
                                    logger.debug("edge-tts retry 2/2 traceback", exc_info=exc2)
                    else:
                        reason = f"offline probe failed ({type(exc1).__name__}: {exc1})"
                        logger.warning(
                            "[tts] edge-tts unavailable (%s: %s, probe offline) - offline voice for 60s",
                            tag1,
                            type(exc1).__name__,
                        )
                        logger.debug("edge-tts offline traceback", exc_info=exc1)
                        self.network.mark_tts_degraded(reason)

                    if not self.cfg.offline_fallback:
                        raise last_exc

            return self._speak_offline_pipelined(
                clean_text,
                start,
                on_amplitude=on_amplitude,
                on_playback_start=on_playback_start,
            )
