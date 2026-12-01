"""Offline speech-to-text powered by faster-whisper with Windows CUDA DLL discovery & CPU fallback."""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import re
import site
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel
from rapidfuzz import fuzz

from jarvice.config import STTConfig, SongSTTConfig

logger = logging.getLogger("jarvice.stt")

# Keep Windows os.add_dll_directory handles alive for the lifetime of the process.
_DLL_DIRECTORY_HANDLES: list[Any] = []
_REGISTERED_DLL_PATHS: set[Path] = set()

MAX_WHISPER_PROMPT_TOKENS = 100


def _estimate_token_count(text: str, hf_tokenizer: Any = None) -> int:
    """Count exact Whisper BPE tokens via hf_tokenizer when loaded, else conservative estimate."""
    clean = text.strip()
    if not clean:
        return 0
    if hf_tokenizer is not None:
        try:
            enc = hf_tokenizer.encode(clean, add_special_tokens=False)
            ids = getattr(enc, "ids", enc)
            return len(ids)
        except Exception:
            pass
    # Conservative subword heuristic (~2.5 chars per token or 2 tokens per word)
    return max(len(clean.split()) * 2, (len(clean) + 2) // 3)


def _trim_csv_to_tokens(text: str, token_budget: int, hf_tokenizer: Any = None) -> str:
    """Keep leading comma-separated items while remaining within token_budget."""
    clean = text.strip()
    if not clean or token_budget <= 0:
        return ""
    if _estimate_token_count(clean, hf_tokenizer) <= token_budget:
        return clean

    parts = [p.strip() for p in clean.split(",") if p.strip()]
    if len(parts) <= 1:
        words = clean.split()
        while words and _estimate_token_count(" ".join(words), hf_tokenizer) > token_budget:
            words.pop()
        return " ".join(words)

    kept: list[str] = []
    for item in parts:
        cand = ", ".join(kept + [item])
        if _estimate_token_count(cand, hf_tokenizer) <= token_budget:
            kept.append(item)
        else:
            break
    if not kept:
        # Even the first segment alone is too long -> word-trim it cleanly
        words = parts[0].split()
        while words and _estimate_token_count(" ".join(words), hf_tokenizer) > token_budget:
            words.pop()
        return " ".join(words)
    return ", ".join(kept)


def cap_whisper_prompt_and_hotwords(
    initial_prompt: str | None,
    hotwords: str | None,
    hf_tokenizer: Any = None,
    max_tokens: int = MAX_WHISPER_PROMPT_TOKENS,
) -> tuple[str, str, int]:
    """
    Guarantee initial_prompt + hotwords combined fit safely under max_tokens (~100 << 448),
    preventing Whisper 'position >= 448' / 'maximum decoding length must be > 0' crashes.
    Returns (capped_prompt, capped_hotwords, total_tokens).
    """
    prompt_in = (initial_prompt or "").strip()
    hotwords_in = (hotwords or "").strip()

    if prompt_in and hotwords_in:
        prompt_budget = max(16, max_tokens // 2)
        capped_prompt = _trim_csv_to_tokens(prompt_in, prompt_budget, hf_tokenizer)
        used_p = _estimate_token_count(capped_prompt, hf_tokenizer)
        remaining = max(0, max_tokens - used_p)
        capped_hotwords = _trim_csv_to_tokens(hotwords_in, remaining, hf_tokenizer)
        total = used_p + _estimate_token_count(capped_hotwords, hf_tokenizer)
        return capped_prompt, capped_hotwords, total

    if prompt_in:
        capped_prompt = _trim_csv_to_tokens(prompt_in, max_tokens, hf_tokenizer)
        return capped_prompt, "", _estimate_token_count(capped_prompt, hf_tokenizer)

    if hotwords_in:
        capped_hotwords = _trim_csv_to_tokens(hotwords_in, max_tokens, hf_tokenizer)
        return "", capped_hotwords, _estimate_token_count(capped_hotwords, hf_tokenizer)

    return "", "", 0


def _candidate_cuda_dll_dirs() -> list[Path]:
    """Locate NVIDIA cuBLAS / cuDNN bin & lib directories across venv site-packages using pathlib."""
    roots: list[Path] = []
    get_sp = getattr(site, "getsitepackages", None)  # absent in some frozen (PyInstaller) builds
    get_user_sp = getattr(site, "getusersitepackages", None)
    try:
        site_dirs = list(get_sp()) if callable(get_sp) else []
    except Exception:
        site_dirs = []
    for raw in [sys.prefix, *site_dirs]:
        if raw:
            roots.append(Path(raw))
    try:
        user_site = get_user_sp() if callable(get_user_sp) else ""
    except Exception:
        user_site = ""
    if user_site:
        roots.append(Path(user_site))
    roots.append(Path(ctranslate2.__file__).resolve().parent)

    dirs: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if not p.is_dir():
            return
        try:
            resolved = p.resolve()
        except OSError:
            resolved = p
        if resolved not in seen:
            seen.add(resolved)
            dirs.append(resolved)

    _add(Path(ctranslate2.__file__).resolve().parent)

    for root in roots:
        sp_root = root / "Lib" / "site-packages" if (root / "Lib" / "site-packages").is_dir() else root
        nvidia_dir = sp_root / "nvidia"
        if nvidia_dir.is_dir():
            for pkg_dir in sorted(nvidia_dir.iterdir()):
                if not pkg_dir.is_dir():
                    continue
                _add(pkg_dir / "bin")
                _add(pkg_dir / "lib")
        _add(sp_root / "torch" / "lib")

    # Portable / frozen layouts: optional GPU add-on pack copied next to the EXE or bundled resources.
    for portable_root in _portable_nvidia_roots():
        if portable_root.is_dir():
            for pkg_dir in sorted(portable_root.iterdir()):
                if pkg_dir.is_dir():
                    _add(pkg_dir / "bin")

    return dirs


def _portable_nvidia_roots() -> list[Path]:
    """<app_dir>/nvidia and <resource_dir>/nvidia (GPU add-on pack locations)."""
    try:
        from jarvice.paths import get_app_dir, get_resource_dir

        roots = [get_app_dir() / "nvidia", get_resource_dir() / "nvidia"]
    except Exception:
        return []
    out: list[Path] = []
    for r in roots:
        if r not in out:
            out.append(r)
    return out


def register_cuda_dll_paths() -> list[Path]:
    """
    Register site-packages CUDA DLL directories with Windows loader via os.add_dll_directory & PATH.
    Uses pathlib so usernames containing '!' (e.g. C:\\Users\\user!) are handled safely.
    """
    added: list[Path] = []
    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]

    for dll_dir in _candidate_cuda_dll_dirs():
        if dll_dir not in _REGISTERED_DLL_PATHS:
            if hasattr(os, "add_dll_directory"):
                try:
                    handle = os.add_dll_directory(str(dll_dir))
                    _DLL_DIRECTORY_HANDLES.append(handle)
                except OSError as exc:
                    logger.debug("add_dll_directory failed for %s: %s", dll_dir, exc)
            _REGISTERED_DLL_PATHS.add(dll_dir)
            added.append(dll_dir)

        dir_str = str(dll_dir)
        if dir_str not in path_parts:
            path_parts.insert(0, dir_str)

    if added:
        os.environ["PATH"] = os.pathsep.join(path_parts)
    return added


def detect_cuda_runtime() -> tuple[bool, str]:
    """
    Verify CUDA GPU count via ctranslate2 AND verify required cuBLAS/cuDNN DLLs load on Windows.
    Returns (available, reason).
    """
    register_cuda_dll_paths()
    try:
        gpu_count = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        return False, f"ctranslate2 CUDA check failed ({type(exc).__name__}: {exc})"

    if gpu_count <= 0:
        return False, "no CUDA GPU reported by ctranslate2"

    required_dlls = ("cublas64_12.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll")
    missing: list[str] = []
    for dll_name in required_dlls:
        try:
            ctypes.WinDLL(dll_name)
        except OSError:
            missing.append(dll_name)

    if missing:
        return (
            False,
            f"CUDA GPU detected ({gpu_count}), but missing DLLs: {', '.join(missing)} "
            "(install requirements-gpu.txt)",
        )
    return True, f"CUDA ready ({gpu_count} GPU detected, cuBLAS 12 + cuDNN 9 loaded)"


@dataclass(slots=True)
class STTResult:
    """Transcription output and timing diagnostics."""

    text: str
    language: str
    elapsed_s: float
    audio_duration_s: float


class WhisperSTT:
    """Warm faster-whisper wrapper with automatic CPU base.en fallback and idle/hibernate unload."""

    def __init__(
        self,
        cfg: STTConfig,
        model_factory: Callable[..., Any] = WhisperModel,
        model_resolver: Callable[[str], tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
        self.cfg = cfg
        self._model_factory = model_factory
        # Optional bundled-model lookup (jarvice.models.WhisperModelResolver); None = model name as-is.
        self._model_resolver = model_resolver
        self._model: Any | None = None
        self._lock = threading.RLock()
        self.active_model: str = cfg.model
        self.active_device: str = cfg.device
        self.active_compute_type: str = cfg.compute_type
        self.fallback_used: bool = False
        self.fallback_reason: str = ""
        self.last_used_at: float = 0.0

    def _create_model(self, model_name: str, device: str, compute_type: str) -> Any:
        cpu_threads = min(8, max(2, os.cpu_count() or 4))
        source, extra = (model_name, {})
        if self._model_resolver is not None:
            source, extra = self._model_resolver(model_name)
        return self._model_factory(
            source,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            **extra,
        )

    def _switch_to_cpu_fallback(self, reason: str) -> None:
        logger.warning("STT CUDA unavailable (%s); falling back to CPU base.en int8.", reason)
        self._model = None
        gc.collect()
        self.fallback_used = True
        self.fallback_reason = reason
        self.active_model = "base.en"
        self.active_device = "cpu"
        self.active_compute_type = "int8"
        self._model = self._create_model("base.en", "cpu", "int8")
        self.last_used_at = time.monotonic()

    def load(self) -> None:
        """Preload the configured Whisper model, falling back to CPU base.en int8 on any CUDA error."""
        with self._lock:
            if self._model is not None:
                return

            target_model = self.cfg.model
            target_device = self.cfg.device
            target_compute = self.cfg.compute_type

            if target_device in {"cuda", "auto"}:
                cuda_ok, cuda_msg = detect_cuda_runtime()
                if not cuda_ok:
                    self._switch_to_cpu_fallback(cuda_msg)
                    return
                if target_device == "auto":
                    target_device = "cuda"

            try:
                self._model = self._create_model(target_model, target_device, target_compute)
                self.active_model = target_model
                self.active_device = target_device
                self.active_compute_type = target_compute
                self.fallback_used = False
                self.fallback_reason = ""
                self.last_used_at = time.monotonic()
            except Exception as exc:
                if target_device == "cpu" and target_model == "base.en" and target_compute == "int8":
                    raise
                self._switch_to_cpu_fallback(f"{type(exc).__name__}: {exc}")

    def unload(self) -> bool:
        """Release the loaded Whisper model from RAM/VRAM (idle timer & Phase 7 hibernate hook)."""
        with self._lock:
            if self._model is None:
                return False
            self._model = None
            gc.collect()
            return True

    def reload(self) -> None:
        """Ensure the Whisper model is loaded again after an idle/hibernate unload."""
        self.load()

    def on_hibernate_change(self, active: bool) -> None:
        """Phase 7 hibernate hook: unload when a game/DND activates; leave lazy or reload on exit."""
        if active:
            self.unload()

    def maybe_unload_if_idle(self, now: float | None = None) -> bool:
        """Unload model if stt.unload_when_idle_minutes > 0 and idle duration was exceeded."""
        mins = float(self.cfg.unload_when_idle_minutes or 0.0)
        if mins <= 0.0:
            return False
        with self._lock:
            if self._model is None or self.last_used_at <= 0.0:
                return False
            cur = time.monotonic() if now is None else float(now)
            if (cur - self.last_used_at) >= (mins * 60.0):
                self._model = None
                gc.collect()
                return True
            return False

    def is_loaded(self) -> bool:
        """Return True if the Whisper model is already resident in memory (no network load needed)."""
        with self._lock:
            return self._model is not None

    def transcribe_if_loaded(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        initial_prompt: str = "Hey Jarvis, Jarvice.",
    ) -> tuple[str, float] | None:
        """Run a quick offline check against an already-loaded model; returns None if not loaded."""
        del sample_rate
        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return "", 0.0
        mono = np.clip(mono, -1.0, 1.0)
        with self._lock:
            model = self._model
            if model is None:
                return None
            kwargs: dict[str, Any] = {
                "language": self.cfg.language or "en",
                "beam_size": 1,
                "vad_filter": False,
                "without_timestamps": True,
                "condition_on_previous_text": False,
            }
            if initial_prompt:
                kwargs["initial_prompt"] = initial_prompt
            t0 = time.perf_counter()
            segments, _ = model.transcribe(mono, **kwargs)
            txt = " ".join(str(getattr(seg, "text", "") or "").strip() for seg in segments).strip()
            elapsed = time.perf_counter() - t0
            self.last_used_at = time.monotonic()
            return txt, elapsed

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> STTResult:
        """Transcribe 16 kHz mono float32 audio; auto-fallback to CPU base.en on GPU errors."""
        with self._lock:
            self.load()
            assert self._model is not None

            mono = np.asarray(audio, dtype=np.float32).reshape(-1)
            duration_s = mono.size / float(sample_rate) if sample_rate > 0 else 0.0
            if mono.size == 0:
                return STTResult(
                    text="",
                    language=self.cfg.language or "en",
                    elapsed_s=0.0,
                    audio_duration_s=0.0,
                )

            mono = np.clip(mono, -1.0, 1.0)
            kwargs: dict[str, Any] = {
                "language": self.cfg.language,
                "beam_size": self.cfg.beam_size,
                "vad_filter": self.cfg.vad_filter,
                "without_timestamps": True,
                "condition_on_previous_text": False,
            }
            hf_tok = getattr(self._model, "hf_tokenizer", None)
            capped_prompt, capped_hotwords, _ = cap_whisper_prompt_and_hotwords(
                self.cfg.initial_prompt,
                self.cfg.hotwords,
                hf_tokenizer=hf_tok,
                max_tokens=MAX_WHISPER_PROMPT_TOKENS,
            )
            if capped_prompt:
                kwargs["initial_prompt"] = capped_prompt
            if capped_hotwords:
                kwargs["hotwords"] = capped_hotwords

            self.last_used_at = time.monotonic()
            start = time.perf_counter()
            try:
                segments, info = self._model.transcribe(mono, **kwargs)
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            except Exception as exc:
                if self.active_device != "cpu":
                    self._switch_to_cpu_fallback(f"runtime {type(exc).__name__}: {exc}")
                    start = time.perf_counter()
                    segments, info = self._model.transcribe(mono, **kwargs)
                    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
                else:
                    raise

            elapsed = time.perf_counter() - start
            self.last_used_at = time.monotonic()
            detected_lang = getattr(info, "language", None) or (self.cfg.language or "en")
            return STTResult(
                text=text,
                language=detected_lang,
                elapsed_s=elapsed,
                audio_duration_s=duration_s,
            )


_SONG_HOTWORD_ONLY_TOKENS: frozenset[str] = frozenset(
    {
        "play",
        "pause",
        "resume",
        "next",
        "previous",
        "song",
        "songs",
        "music",
        "track",
        "spotify",
        "youtube",
        "jarvice",
        "jarvis",
        "please",
        "by",
        "from",
    }
)

_SONG_FILLER_JUNK: frozenset[str] = frozenset(
    {
        "mmm",
        "mm",
        "hmm",
        "hm",
        "mhm",
        "mm hm",
        "uh",
        "uhh",
        "um",
        "umm",
        "okay",
        "ok",
        "alright lets go",
        "alright let s go",
        "alright let us go",
        "go ahead",
        "yes",
        "yeah",
        "thank you",
        "thanks",
        "i am listening",
        "im listening",
    }
)


def validate_song_transcript(
    text: str,
    audio: np.ndarray,
    *,
    no_speech_probs: list[float | None] | None = None,
    avg_logprobs: list[float | None] | None = None,
    known_artists: set[str] | None = None,
    known_titles: set[str] | None = None,
    check_artist_only: bool = True,
    rms_threshold: float = 0.004,
    peak_threshold: float = 0.02,
) -> tuple[bool, str]:
    """Validate song-pass Whisper output against silence, low confidence, loops, and artist-only text."""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return False, "empty_audio"
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    if peak < peak_threshold or rms < rms_threshold:
        return False, f"silence_below_threshold(peak={peak:.4f},rms={rms:.4f})"

    for nsp in no_speech_probs or ():
        if nsp is not None and float(nsp) > 0.6:
            return False, f"no_speech_prob={float(nsp):.2f}>0.6"
    for lp in avg_logprobs or ():
        if lp is not None and float(lp) < -1.0:
            return False, f"avg_logprob={float(lp):.2f}<-1.0"

    clean = text.strip()
    if not clean or not any(ch.isalnum() for ch in clean):
        return False, "empty_or_non_alnum"

    # Reject punctuation/tag junk and filler phrases like "Mmm", "Okay.", "Alright, let's go.", "Go ahead."
    norm_spaces = " ".join(re.sub(r"[^a-z0-9\s]", " ", clean.lower()).split())
    norm_no_apos = " ".join(re.sub(r"[^a-z0-9\s]", " ", clean.lower().replace("'", "")).split())
    if not norm_spaces or norm_spaces in _SONG_FILLER_JUNK or norm_no_apos in _SONG_FILLER_JUNK:
        return False, f"filler_or_junk:{norm_spaces}"

    # Reject 3+ identical consecutive words (Whisper hallucination loop)
    words = re.findall(r"[a-z0-9']+", clean.lower())
    for i in range(len(words) - 2):
        if words[i] == words[i + 1] == words[i + 2]:
            return False, f"repeated_word:{words[i]}"

    if check_artist_only:
        stripped = re.sub(
            r"^(?:play|songs?\s+by|music\s+by|track\s+by|by)\s+",
            "",
            norm_no_apos,
            flags=re.IGNORECASE,
        ).strip()
        cand_words = stripped.split()
        if not cand_words or all(w in _SONG_HOTWORD_ONLY_TOKENS for w in cand_words):
            return False, "hotword_only"

        if known_artists:
            has_title_match = any(
                fuzz.ratio(stripped, kt) >= 80.0 for kt in (known_titles or ()) if kt
            )
            if not has_title_match:
                for art in known_artists:
                    if art and fuzz.ratio(stripped, art) >= 88.0:
                        return False, f"artist_only:{stripped}"

    return True, ""


@dataclass(slots=True)
class SongSTTResult:
    """Outcome from the dedicated Stage 3 song-pass Whisper engine."""

    status: str  # "ok" | "not_ready" | "timeout" | "disabled" | "cpu_fallback" | "rejected" | "error"
    text: str = ""
    raw_text: str = ""
    elapsed_s: float = 0.0
    reject_reason: str = ""


def _set_low_thread_priority() -> None:
    """Best-effort lower OS priority for background GPU preloading on Windows."""
    if sys.platform != "win32":
        return
    try:
        handle = ctypes.windll.kernel32.GetCurrentThread()
        ctypes.windll.kernel32.SetThreadPriority(handle, -1)  # THREAD_PRIORITY_BELOW_NORMAL
    except Exception:
        pass


class SongSTT:
    """Resident GPU second-pass Whisper engine for music requests with non-blocking preload & guardrails."""

    def __init__(
        self,
        cfg: SongSTTConfig,
        model_factory: Callable[..., Any] = WhisperModel,
        prompt_provider: Callable[[], tuple[str, str]] | None = None,
        known_artists_provider: Callable[[], set[str]] | None = None,
        known_titles_provider: Callable[[], set[str]] | None = None,
        print_fn: Callable[[str], None] = print,
        model_resolver: Callable[[str], tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
        self.cfg = cfg
        self._model_factory = model_factory
        self._model_resolver = model_resolver
        self._prompt_provider = prompt_provider
        self._known_artists_provider = known_artists_provider
        self._known_titles_provider = known_titles_provider
        self._print_fn = print_fn

        self._lock = threading.RLock()
        self._exec_lock = threading.Lock()
        self._model: Any | None = None
        self._loading: bool = False
        self._load_thread: threading.Thread | None = None
        self.cpu_fallback: bool = False
        self.fallback_reason: str = ""
        self.last_used_at: float = 0.0

    def state_label(self) -> str:
        """Return one of: disabled | cpu fallback | loaded | loading | unloaded."""
        if not self.cfg.enabled:
            return "disabled"
        with self._lock:
            if self.cpu_fallback:
                return "cpu fallback"
            if self._model is not None:
                return "loaded"
            if self._loading:
                return "loading"
            return "unloaded"

    def is_loaded(self) -> bool:
        """Return True if the GPU song model is resident and ready (Phase 7 hibernate hook)."""
        with self._lock:
            return bool(self.cfg.enabled and not self.cpu_fallback and self._model is not None)

    def is_loading(self) -> bool:
        """Return True while background loading is in progress."""
        with self._lock:
            return bool(self._loading)

    def unload(self) -> bool:
        """Free the GPU song model from VRAM cleanly (idle timer & Phase 7 hibernate)."""
        with self._lock:
            if self._model is None:
                return False
            self._model = None
            gc.collect()
            return True

    def maybe_unload_if_idle(self, now: float | None = None) -> bool:
        """Unload the GPU song model if idle_unload_s has elapsed since last song use."""
        limit_s = float(self.cfg.idle_unload_s or 0.0)
        if limit_s <= 0.0:
            return False
        with self._lock:
            if self._model is None or self.last_used_at <= 0.0:
                return False
            cur = time.monotonic() if now is None else float(now)
            if (cur - self.last_used_at) >= limit_s:
                self._model = None
                gc.collect()
                return True
            return False

    def _enter_cpu_fallback(self, reason: str) -> None:
        with self._lock:
            self._model = None
            self._loading = False
            was_fallback = self.cpu_fallback
            self.cpu_fallback = True
            self.fallback_reason = reason
        gc.collect()
        if not was_fallback:
            logger.warning("[song stt: cpu fallback: %s]", reason)
            self._print_fn(f"[song stt: cpu fallback: {reason}]")

    def _load_sync(self, on_ready: Callable[[str], None] | None = None) -> None:
        _set_low_thread_priority()
        try:
            if not self.cfg.enabled:
                return
            if self.cfg.device in {"cuda", "auto"}:
                cuda_ok, cuda_msg = detect_cuda_runtime()
                if not cuda_ok:
                    self._enter_cpu_fallback(cuda_msg)
                    if on_ready:
                        on_ready(self.state_label())
                    return

            cpu_threads = min(8, max(2, os.cpu_count() or 4))
            source, extra = (self.cfg.model, {})
            if self._model_resolver is not None:
                source, extra = self._model_resolver(self.cfg.model)
            model = self._model_factory(
                source,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
                cpu_threads=cpu_threads,
                **extra,
            )
            with self._lock:
                if self.cpu_fallback or not self.cfg.enabled:
                    return
                self._model = model
                self._loading = False
                self.last_used_at = time.monotonic()
            if on_ready:
                on_ready(self.state_label())
        except Exception as exc:
            self._enter_cpu_fallback(f"{type(exc).__name__}: {exc}")
            if on_ready:
                on_ready(self.state_label())
        finally:
            with self._lock:
                self._loading = False

    def preload_async(self, on_ready: Callable[[str], None] | None = None) -> bool:
        """Preload the song model in a low-priority background thread if enabled & preload_at_startup."""
        if not self.cfg.enabled or not self.cfg.preload_at_startup:
            return False
        return self.ensure_loading_async(on_ready=on_ready)

    def ensure_loading_async(self, on_ready: Callable[[str], None] | None = None) -> bool:
        """Trigger non-blocking background load if unloaded and enabled; returns True if thread started."""
        if not self.cfg.enabled:
            return False
        with self._lock:
            if self.cpu_fallback or self._model is not None or self._loading:
                return False
            self._loading = True
            t = threading.Thread(target=self._load_sync, kwargs={"on_ready": on_ready}, daemon=True)
            self._load_thread = t
            t.start()
            return True

    def _build_capped_prompts(self, model: Any) -> tuple[str, str]:
        base_prompt = self.cfg.initial_prompt
        base_hw = self.cfg.hotwords
        if self._prompt_provider is not None:
            try:
                p, hw = self._prompt_provider()
                if p:
                    base_prompt = p
                if hw:
                    base_hw = hw
            except Exception:
                pass
        hf_tok = getattr(model, "hf_tokenizer", None)
        capped_p, capped_hw, _ = cap_whisper_prompt_and_hotwords(
            base_prompt,
            base_hw,
            hf_tokenizer=hf_tok,
            max_tokens=MAX_WHISPER_PROMPT_TOKENS,
        )
        return capped_p, capped_hw

    def transcribe_song(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        check_artist_only: bool = True,
    ) -> SongSTTResult:
        """Run capped second-pass Whisper decoding under timeout_s + hallucination guardrails."""
        del sample_rate
        if not self.cfg.enabled:
            return SongSTTResult(status="disabled")
        with self._lock:
            if self.cpu_fallback:
                return SongSTTResult(status="cpu_fallback", reject_reason=self.fallback_reason)
            model = self._model
        if model is None:
            self.ensure_loading_async()
            return SongSTTResult(status="not_ready")

        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return SongSTTResult(status="rejected", reject_reason="empty_audio")
        mono = np.clip(mono, -1.0, 1.0)

        timeout_s = max(0.05, float(self.cfg.timeout_s or 3.0))
        if not self._exec_lock.acquire(timeout=min(0.15, timeout_s)):
            return SongSTTResult(status="timeout", elapsed_s=0.0, reject_reason="busy")

        capped_prompt, capped_hw = self._build_capped_prompts(model)
        kwargs: dict[str, Any] = {
            "language": self.cfg.language,
            "beam_size": int(self.cfg.beam_size or 1),
            "vad_filter": bool(self.cfg.vad_filter),
            "without_timestamps": True,
            "condition_on_previous_text": bool(self.cfg.condition_on_previous_text),
        }
        if capped_prompt:
            kwargs["initial_prompt"] = capped_prompt
        if capped_hw:
            kwargs["hotwords"] = capped_hw

        done = threading.Event()
        holder: dict[str, Any] = {}
        t0 = time.perf_counter()

        def _worker() -> None:
            try:
                segs_iter, _ = model.transcribe(mono, **kwargs)
                segs = list(segs_iter)
                holder["segs"] = segs
            except Exception as exc:
                holder["exc"] = exc
            finally:
                self._exec_lock.release()
                done.set()

        threading.Thread(target=_worker, daemon=True).start()
        finished = done.wait(timeout=timeout_s)
        elapsed = time.perf_counter() - t0

        if not finished:
            return SongSTTResult(status="timeout", elapsed_s=elapsed, reject_reason="timeout")

        if "exc" in holder:
            exc = holder["exc"]
            reason = f"{type(exc).__name__}: {exc}"
            self._enter_cpu_fallback(reason)
            return SongSTTResult(status="cpu_fallback", elapsed_s=elapsed, reject_reason=reason)

        segs = holder.get("segs") or []
        parts: list[str] = []
        no_speech_probs: list[float | None] = []
        avg_logprobs: list[float | None] = []
        for seg in segs:
            seg_txt = str(getattr(seg, "text", "") or "").strip()
            if seg_txt:
                parts.append(seg_txt)
            no_speech_probs.append(getattr(seg, "no_speech_prob", None))
            avg_logprobs.append(getattr(seg, "avg_logprob", None))
        txt = " ".join(parts).strip()

        with self._lock:
            self.last_used_at = time.monotonic()

        known_artists = self._known_artists_provider() if self._known_artists_provider else None
        known_titles = self._known_titles_provider() if self._known_titles_provider else None
        ok, reject_reason = validate_song_transcript(
            txt,
            mono,
            no_speech_probs=no_speech_probs,
            avg_logprobs=avg_logprobs,
            known_artists=known_artists,
            known_titles=known_titles,
            check_artist_only=check_artist_only,
        )
        if not ok:
            return SongSTTResult(
                status="rejected",
                text="",
                raw_text=txt,
                elapsed_s=elapsed,
                reject_reason=reject_reason,
            )
        return SongSTTResult(status="ok", text=txt, raw_text=txt, elapsed_s=elapsed)

    def transcribe_if_loaded(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        initial_prompt: str = "Hey Jarvis, Jarvice.",
        timeout_s: float = 2.5,
    ) -> tuple[str, float] | None:
        """Run a quick offline wake-check against an already-loaded GPU model; never triggers downloads."""
        del sample_rate
        if not self.cfg.enabled:
            return None
        with self._lock:
            if self.cpu_fallback or self._model is None:
                return None
            model = self._model
        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return "", 0.0
        mono = np.clip(mono, -1.0, 1.0)
        if not self._exec_lock.acquire(timeout=0.05):
            return None
        done = threading.Event()
        holder: dict[str, Any] = {}
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "language": self.cfg.language or "en",
            "beam_size": 1,
            "vad_filter": False,
            "without_timestamps": True,
            "condition_on_previous_text": False,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt

        def _worker() -> None:
            try:
                segs, _ = model.transcribe(mono, **kwargs)
                holder["txt"] = " ".join(str(getattr(seg, "text", "") or "").strip() for seg in segs).strip()
            except Exception as exc:
                holder["exc"] = exc
            finally:
                self._exec_lock.release()
                done.set()

        threading.Thread(target=_worker, daemon=True).start()
        if not done.wait(timeout=max(0.1, float(timeout_s))):
            return None
        elapsed = time.perf_counter() - t0
        if "exc" in holder:
            return None
        with self._lock:
            self.last_used_at = time.monotonic()
        return str(holder.get("txt", "")), elapsed
