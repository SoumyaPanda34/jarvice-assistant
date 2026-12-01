"""Stage 2 GTX 1650 Whisper STT recorder & benchmark (100-token prompt cap, Devanagari->Roman, Stage 1 ranker eval)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import wave
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import sounddevice as sd
from faster_whisper import WhisperModel
from rapidfuzz import fuzz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jarvice.audio.capture import MicRecorder, compute_rms
from jarvice.audio.stt import (
    MAX_WHISPER_PROMPT_TOKENS,
    cap_whisper_prompt_and_hotwords,
    detect_cuda_runtime,
    register_cuda_dll_paths,
)
from jarvice.config import load_config
from jarvice.tools.music_store import (
    MusicStore,
    devanagari_to_roman,
    normalize_hinglish_comparison,
    normalize_music_text,
    score_and_rank_candidates,
    strip_feat_and_version_words,
)

SAMPLE_RATE = 16000
CLIP_DURATION_S = 5.0
V2_SAMPLES_SUBDIR = "bench_samples_v2"
V2_TAKES_PER_TITLE = 3
V2_NUM_TITLES = 10
V2_MAX_SPEECH_S = 6.0
LARGE_V3_VRAM_LIMIT_MIB = 3.2 * 1024.0  # 3276.8 MiB safety ceiling on 4 GB GTX 1650

PRIORITY_V2_KEYWORDS: tuple[str, ...] = (
    "tauba tauba",
    "tum hi ho",
    "kangna tera ni",
    "brown munde",
    "kun faya kun",
    "save your tears",
)

# Re-run matrix focused strictly on Stage 2 candidates
DEFAULT_STAGE2_MATRIX: tuple[tuple[str, str, str, bool], ...] = (
    ("base.en", "cpu", "int8", False),
    ("small", "cuda", "int8_float16", False),
    ("large-v3-turbo", "cuda", "int8_float16", False),
)

DEFAULT_PROMPTS: tuple[str, ...] = (
    "English hit (e.g. 'Starboy')",
    "English with artist (e.g. 'Save Your Tears by The Weeknd')",
    "English multi-word (e.g. 'Lost in the Fire')",
    "English track (e.g. 'Blinding Lights')",
    "Punjabi hit (e.g. 'Kangna Tera Ni')",
    "Punjabi artist/track (e.g. 'Brown Munde by AP Dhillon')",
    "Punjabi recent (e.g. 'Tauba Tauba by Karan Aujla')",
    "Hindi romantic (e.g. 'Tum Hi Ho by Arijit Singh')",
    "Hindi / Sufi (e.g. 'Kun Faya Kun')",
    "Hinglish / favorite from your library",
)


def make_beep(duration_s: float = 0.18, freq_hz: float = 880.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a clean prompt beep tone."""
    t = np.linspace(0.0, duration_s, int(sample_rate * duration_s), endpoint=False, dtype=np.float32)
    env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (duration_s - t) / 0.025)
    return (0.25 * np.sin(2.0 * np.pi * freq_hz * t) * env).astype(np.float32)


def make_beep_only_buffer(total_s: float = 5.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Create a 5 s audio buffer containing only the standalone prompt beep + digital silence."""
    buf = np.zeros(int(total_s * sample_rate), dtype=np.float32)
    beep = make_beep(sample_rate=sample_rate)
    buf[: min(beep.size, buf.size)] = beep[: buf.size]
    return buf


def save_wav_16k(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono float32 samples to 16-bit PCM WAV using pathlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def load_wav_16k(path: Path) -> np.ndarray:
    """Read a mono 16-bit PCM WAV back into float32 numpy samples in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16)
    return (pcm.astype(np.float32) / 32767.0).reshape(-1)


def query_nvidia_smi() -> dict[str, float] | None:
    """Query GTX 1650 VRAM, temperature, and clocks via nvidia-smi (no shell=True)."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,temperature.gpu,clocks.gr,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        first_line = res.stdout.strip().splitlines()[0]
        parts = [float(p.strip()) for p in first_line.split(",")]
        if len(parts) < 5:
            return None
        return {
            "vram_used_mib": parts[0],
            "vram_total_mib": parts[1],
            "gpu_temp_c": parts[2],
            "gpu_clock_mhz": parts[3],
            "mem_clock_mhz": parts[4],
        }
    except Exception:
        return None


def detect_background_apps() -> dict[str, bool]:
    """Report whether Chrome and Spotify are open during resource measurement."""
    running = {"spotify": False, "chrome": False}
    for proc in psutil.process_iter(["name"]):
        try:
            low = (proc.info.get("name") or "").lower()
            if "spotify" in low:
                running["spotify"] = True
            elif "chrome" in low:
                running["chrome"] = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return running


class ResourceMonitor:
    """Polls process RAM, CPU%, GPU VRAM, GPU temp, and clocks during model execution."""

    def __init__(self, interval_s: float = 0.15) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process(os.getpid())
        self.peak_vram_mib: float = 0.0
        self.vram_total_mib: float = 0.0
        self.peak_ram_mib: float = 0.0
        self.max_temp_c: float = 0.0
        self.peak_clock_mhz: float = 0.0
        self.cpu_samples: list[float] = []

    def __enter__(self) -> "ResourceMonitor":
        self._proc.cpu_percent(interval=None)
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        self._sample_once()

    def _sample_once(self) -> None:
        try:
            rss_mib = self._proc.memory_info().rss / (1024.0 * 1024.0)
            self.peak_ram_mib = max(self.peak_ram_mib, rss_mib)
            cpu = float(self._proc.cpu_percent(interval=None))
            self.cpu_samples.append(cpu)
        except Exception:
            pass
        smi = query_nvidia_smi()
        if smi:
            self.peak_vram_mib = max(self.peak_vram_mib, smi["vram_used_mib"])
            self.vram_total_mib = max(self.vram_total_mib, smi["vram_total_mib"])
            self.max_temp_c = max(self.max_temp_c, smi["gpu_temp_c"])
            self.peak_clock_mhz = max(self.peak_clock_mhz, smi["gpu_clock_mhz"])

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    @property
    def avg_cpu_percent(self) -> float:
        return round(statistics.fmean(self.cpu_samples), 1) if self.cpu_samples else 0.0


def record_samples(samples_dir: Path, num_clips: int = 10, duration_s: float = CLIP_DURATION_S) -> list[dict[str, str]]:
    """Interactive prompt -> beep -> 5s mic capture loop storing local WAVs + ground truth."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = samples_dir / "manifest.json"
    beep_audio = make_beep(sample_rate=SAMPLE_RATE)
    save_wav_16k(samples_dir / "silence_5s.wav", np.zeros(int(duration_s * SAMPLE_RATE), dtype=np.float32))
    save_wav_16k(samples_dir / "beep_only_5s.wav", make_beep_only_buffer(duration_s, SAMPLE_RATE))

    clips: list[dict[str, str]] = []
    print(f"\nRecording {num_clips} song/artist clips ({duration_s:.1f}s each) into {samples_dir}")
    print("Speak right after the beep.\n")

    for i in range(1, num_clips + 1):
        hint = DEFAULT_PROMPTS[(i - 1) % len(DEFAULT_PROMPTS)]
        input(f"[{i}/{num_clips}] Press Enter when ready to say {hint}...")
        sd.play(beep_audio, samplerate=SAMPLE_RATE, blocking=True)
        time.sleep(0.08)
        print(f"  Recording {duration_s:.1f}s now...")
        rec = sd.rec(int(duration_s * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        wav_path = samples_dir / f"clip_{i:02d}.wav"
        save_wav_16k(wav_path, rec.reshape(-1), SAMPLE_RATE)

        truth = ""
        while not truth:
            truth = input(f"  Type the exact title/artist you said for clip #{i}: ").strip()
        clips.append({"file": wav_path.name, "truth": truth})

    manifest_path.write_text(json.dumps({"clips": clips}, indent=2), encoding="utf-8")
    print(f"\nSaved {len(clips)} clips and manifest to {manifest_path}")
    return clips


def build_library_hotwords(cfg: Any, store: MusicStore, max_entries: int = 25) -> str:
    """Gather core commands + alias targets + most-played library tracks capped at ~25 items."""
    core_words: list[str] = ["play", "pause", "resume", "next song"]
    song_items: list[str] = []
    seen: set[str] = {w.lower() for w in core_words}

    def _add_song(item: str) -> None:
        clean = item.strip()
        if not clean or len(song_items) >= max_entries:
            return
        low = clean.lower()
        if low not in seen:
            seen.add(low)
            song_items.append(clean)

    # 1. Prioritize alias targets first
    for v in cfg.music.aliases.values():
        _add_song(str(v))

    # 2. Prioritize top / most-played / recently played tracks & artists
    with store._connect() as conn:
        rows = conn.execute(
            """
            SELECT title, artist, source_flags, popularity
            FROM library_tracks
            ORDER BY
                (INSTR(COALESCE(source_flags, ''), 'top') > 0) DESC,
                (INSTR(COALESCE(source_flags, ''), 'recent') > 0) DESC,
                (INSTR(COALESCE(source_flags, ''), 'liked') > 0) DESC,
                popularity DESC
            LIMIT 40
            """
        ).fetchall()
    for title, artist, _, _ in rows:
        _add_song(str(title))
        if artist and len(song_items) < max_entries:
            _add_song(str(artist).split(",")[0])

    for _, name_norm in store.get_top_artists()[:10]:
        _add_song(name_norm)

    return ", ".join(core_words + song_items[:max_entries])


class _CachingSpotifyProxy:
    """In-memory cache for sp.search calls so repeat model configs share identical live API replies cleanly."""

    def __init__(self, sp: Any) -> None:
        self._sp = sp
        self._search_cache: dict[tuple[str, str, int], dict[str, Any]] = {}

    def search(self, q: str, type: str = "track", limit: int = 10) -> dict[str, Any]:
        key = (q, type, limit)
        if key not in self._search_cache:
            self._search_cache[key] = self._sp.search(q=q, type=type, limit=limit)
        return self._search_cache[key]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sp, name)


def _split_song_artist_phrase(text: str) -> tuple[str, str | None]:
    clean = re.sub(r"^(?:play|open spotify and play)\s+", "", text.strip(), flags=re.IGNORECASE).strip()
    m = re.match(r"^(.+?)\s+(?:by|from)\s+(.+)$", clean, flags=re.IGNORECASE)
    if m and m.group(1).strip():
        return m.group(1).strip(), m.group(2).strip()
    return clean, None


_VARIANT_REJECT_WORDS: tuple[str, ...] = (
    "slowed",
    "reverb",
    "remix",
    "karaoke",
    "lofi",
    "sped up",
    "cover",
    "instrumental",
    "tribute",
)


def _track_matches_truth(chosen_title: str, chosen_artist: str, truth: str) -> bool:
    exp_raw = truth.strip().lstrip("'\"")
    exp_title, exp_artist = _split_song_artist_phrase(exp_raw)
    chosen_low = normalize_music_text(chosen_title)
    exp_low = normalize_music_text(exp_raw)
    for tag in _VARIANT_REJECT_WORDS:
        if tag in chosen_low and tag not in exp_low:
            return False
    t_norm_pick = normalize_hinglish_comparison(strip_feat_and_version_words(chosen_title))
    t_norm_exp = normalize_hinglish_comparison(strip_feat_and_version_words(exp_title))
    if not t_norm_pick or not t_norm_exp:
        return False
    title_ratio = fuzz.ratio(t_norm_pick, t_norm_exp)
    if title_ratio < 80.0:
        return False
    if exp_artist:
        a_pick = normalize_hinglish_comparison(chosen_artist)
        a_exp = normalize_hinglish_comparison(exp_artist)
        if a_exp and fuzz.partial_ratio(a_exp, a_pick) < 75.0:
            return False
    return True


def score_transcript(
    transcript: str,
    truth: str,
    store: MusicStore | None = None,
    sp: Any | None = None,
    media_mgr: Any | None = None,
) -> dict[str, Any]:
    """Transliterate Devanagari->Roman, normalize Hinglish, score via rapidfuzz, and evaluate Stage 1 ranker."""
    roman_tx = devanagari_to_roman(transcript)
    norm_roman = normalize_hinglish_comparison(roman_tx)
    norm_gt = normalize_hinglish_comparison(truth.lstrip("'\""))
    truth_is_none = norm_gt == "none"

    if truth_is_none:
        match_score = 100.0 if not norm_roman else 0.0
    else:
        match_score = round(float(fuzz.ratio(norm_roman, norm_gt)) if (norm_roman and norm_gt) else 0.0, 1)

    lib_match_title = ""
    lib_sim = 0.0
    min_title = float(media_mgr.music_cfg.min_title_score) if media_mgr is not None else 70.0
    parsed_query, parsed_artist = _split_song_artist_phrase(roman_tx)
    resolved_query = media_mgr.apply_alias(parsed_query) if (media_mgr is not None and parsed_query) else parsed_query

    if store is not None and resolved_query:
        hits = store.search_library(resolved_query, artist=parsed_artist, min_title_score=min_title, limit=1)
        if hits:
            lib_match_title = f"{hits[0].title} — {hits[0].artist}"
            lib_sim = hits[0].match_score

    # Evaluate Stage 1 ranker decision (what it would AUTO-PLAY)
    decision = "EMPTY"
    autoplay_pick: str | None = None
    top1_preview = ""

    if resolved_query:
        scored = []
        if sp is not None and media_mgr is not None:
            scored, _, _, err_diag, _ = media_mgr._fetch_and_rank_spotify(
                sp, roman_tx, resolved_query, artist=parsed_artist
            )
            if err_diag and not scored:
                decision = f"ERR({err_diag[:24]})"
        elif store is not None:
            # Offline Stage 1 evaluation against music.db candidates
            lib_hits = store.search_library(resolved_query, artist=parsed_artist, min_title_score=0.0, limit=10)
            if lib_hits:
                raw_items = [
                    {
                        "id": h.track_id,
                        "uri": h.uri,
                        "name": h.title,
                        "artist": h.artist,
                        "popularity": h.popularity,
                        "_search_rank": idx,
                    }
                    for idx, h in enumerate(lib_hits)
                ]
                lib_ids, lib_uris, lib_artists = store.get_library_track_keys()
                top_art = {n for _, n in store.get_top_artists()}
                scored = score_and_rank_candidates(
                    resolved_query,
                    raw_items,
                    artist=parsed_artist,
                    library_track_ids=lib_ids,
                    library_uris=lib_uris,
                    library_artists_norm=lib_artists,
                    top_artists_norm=top_art,
                    min_title_score=min_title,
                )

        if scored:
            passing = [sc for sc in scored if sc.title_sim >= min_title]
            if not passing:
                decision = "HARD_STOP"
                top1_preview = f"HARD_STOP(best={scored[0].title} @{scored[0].title_sim:.0f})"
            else:
                top_sc = passing[0]
                top1_preview = f"{top_sc.title} — {top_sc.artist}"
                tie = media_mgr._find_artist_tie_candidate(passing) if media_mgr is not None else None
                is_high = (
                    media_mgr._is_high_confidence(roman_tx, top_sc)
                    if media_mgr is not None
                    else (top_sc.title_sim >= 82.0 or (top_sc.library_boost > 0 and top_sc.title_sim >= 74.0))
                )
                if tie is not None:
                    decision = "ARTIST_TIE"
                elif is_high:
                    decision = "AUTO-PLAY"
                    autoplay_pick = top1_preview
                else:
                    decision = "DID_YOU_MEAN"
        elif decision == "EMPTY":
            decision = "NO_HITS"

    if truth_is_none:
        track_ok = decision != "AUTO-PLAY"
    else:
        if autoplay_pick and " — " in autoplay_pick:
            ch_title, ch_art = autoplay_pick.split(" — ", 1)
            track_ok = _track_matches_truth(ch_title, ch_art, truth)
        else:
            track_ok = False

    is_wrong = not track_ok if (store is not None or sp is not None) else (match_score < 70.0)
    return {
        "transcript": transcript,
        "roman": roman_tx,
        "truth": truth,
        "match_score": match_score,
        "library_match": lib_match_title,
        "library_sim": lib_sim,
        "decision": decision,
        "autoplay_pick": autoplay_pick,
        "top1_preview": top1_preview,
        "track_ok": track_ok,
        "is_wrong": is_wrong,
    }


def _transcribe_raw(
    model: WhisperModel,
    audio: np.ndarray,
    language: str | None,
    initial_prompt: str | None,
    hotwords: str | None,
    vad_filter: bool = False,
    beam_size: int = 1,
) -> tuple[str, float]:
    kwargs: dict[str, Any] = {
        "language": language,
        "beam_size": beam_size,
        "vad_filter": vad_filter,
        "without_timestamps": True,
        "condition_on_previous_text": False,
    }
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    if hotwords:
        kwargs["hotwords"] = hotwords
    t0 = time.perf_counter()
    segs, _ = model.transcribe(audio, **kwargs)
    txt = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
    return txt, time.perf_counter() - t0


@dataclass(slots=True)
class BenchRow:
    model: str
    device: str
    compute_type: str
    lang_label: str
    status: str = "ok"
    prompt_tokens: int = 0
    load_time_s: float = 0.0
    idle_vram_mib: float = 0.0
    idle_ram_mib: float = 0.0
    warm_latency_s: float = 0.0
    clip_avg_s: float = 0.0
    total_time_s: float = 0.0
    peak_vram_mib: float = 0.0
    peak_ram_mib: float = 0.0
    avg_cpu_pct: float = 0.0
    gpu_temp_c: float = 0.0
    gpu_clock_mhz: float = 0.0
    tracks_ok: int = 0
    avg_match: float = 0.0
    errors_out_of_10: int = 0
    lib_hits: int = 0
    silence_hallucination: str = ""
    beep_hallucination: str = ""
    clip01_hallucination: str = ""
    clip_details: list[dict[str, Any]] = field(default_factory=list)


def is_cuda_vram_safe(peak_vram_mib: float, limit_mib: float = LARGE_V3_VRAM_LIMIT_MIB) -> bool:
    """Return True if peak VRAM stays strictly below the 3.2 GB GTX 1650 threshold."""
    return peak_vram_mib <= 0.0 or peak_vram_mib <= limit_mib


def recommend_winner(rows: list[BenchRow]) -> BenchRow | None:
    """Pick the best CUDA config staying below 3.5 GB VRAM: max TracksOK, min hallucinations, high match, fast latency."""
    eligible = [
        r
        for r in rows
        if r.status == "ok" and r.device == "cuda" and (r.peak_vram_mib <= 0.0 or r.peak_vram_mib < 3500.0)
    ]
    if not eligible:
        ok_any = [r for r in rows if r.status == "ok"]
        return ok_any[0] if ok_any else None

    def _rank_key(r: BenchRow) -> tuple[int, int, float, float]:
        halluc_count = sum(1 for h in (r.silence_hallucination, r.beep_hallucination, r.clip01_hallucination) if h)
        lat = r.clip_avg_s if r.clip_avg_s > 0 else r.warm_latency_s
        return (r.tracks_ok, -halluc_count, r.avg_match, -lat)

    return max(eligible, key=_rank_key)


def run_benchmark(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    register_cuda_dll_paths()
    cuda_ok, cuda_msg = detect_cuda_runtime()
    print(f"CUDA status: {cuda_msg}")

    samples_dir = Path(args.samples_dir) if args.samples_dir else (cfg.data_dir / "bench_samples")
    manifest_path = samples_dir / "manifest.json"
    if args.skip_record and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        clips_meta = manifest.get("clips") or []
    else:
        clips_meta = record_samples(samples_dir, num_clips=args.clips, duration_s=args.record_seconds)

    if not clips_meta:
        print("No clips recorded or found in manifest.json.")
        return 1

    clips_audio: list[tuple[str, str, np.ndarray]] = []
    for item in clips_meta:
        wav_path = samples_dir / item["file"]
        clips_audio.append((item["file"], item["truth"], load_wav_16k(wav_path)))

    silence_audio = (
        load_wav_16k(samples_dir / "silence_5s.wav")
        if (samples_dir / "silence_5s.wav").exists()
        else np.zeros(int(CLIP_DURATION_S * SAMPLE_RATE), dtype=np.float32)
    )
    beep_audio = (
        load_wav_16k(samples_dir / "beep_only_5s.wav")
        if (samples_dir / "beep_only_5s.wav").exists()
        else make_beep_only_buffer(CLIP_DURATION_S, SAMPLE_RATE)
    )
    clip01_audio = next((arr for fname, _, arr in clips_audio if fname == "clip_01.wav"), clips_audio[0][2])

    from jarvice.tools.apps import AppManager
    from jarvice.tools.media import MediaManager

    media_mgr = MediaManager(cfg.data_dir, AppManager(cfg.data_dir, cfg.logs_dir, cfg.apps), cfg.music)
    store = media_mgr.store
    hotwords_raw = build_library_hotwords(cfg, store, max_entries=25)

    sp = None
    if args.with_spotify:
        try:
            raw_sp, sp_diag, _ = media_mgr._get_spotify_client(open_browser=False)
            if raw_sp is None:
                print(f"Spotify search check skipped: {sp_diag}")
            else:
                sp = _CachingSpotifyProxy(raw_sp)
                print("Spotify API ranker enabled (with per-session query cache).")
        except Exception as exc:
            print(f"Spotify client init skipped: {exc}")

    bg = detect_background_apps()
    sys_mem = psutil.virtual_memory()
    print(
        f"System RAM: {sys_mem.total / (1024**3):.1f} GB total "
        f"({sys_mem.available / (1024**3):.1f} GB available) | "
        f"Open apps: Spotify={bg['spotify']}, Chrome={bg['chrome']}"
    )

    specs: list[tuple[str, str, str, bool]]
    if args.all_models:
        specs = [("base.en", "cpu", "int8", False)]
        if cuda_ok:
            for m_name in ("small", "medium", "large-v3-turbo"):
                for ct in ("int8_float16", "int8"):
                    specs.append((m_name, "cuda", ct, False))
            for ct in ("int8_float16", "int8"):
                specs.append(("large-v3", "cuda", ct, True))
    else:
        specs = [DEFAULT_STAGE2_MATRIX[0]]
        if cuda_ok:
            specs.extend(DEFAULT_STAGE2_MATRIX[1:])
        else:
            print("WARNING: CUDA DLLs/GPU not ready; only CPU baseline will run.")

    lang_configs: list[tuple[str, str | None, str | None]] = [
        ("en+hotwords", "en", hotwords_raw),
        ("hi", "hi", None),
        ("auto(None)", None, hotwords_raw),
    ]

    all_rows: list[BenchRow] = []
    cpu_threads = min(8, max(2, os.cpu_count() or 4))

    for model_name, device, compute_type, enforce_vram_cap in specs:
        print(f"\n=== Loading {model_name} on {device} ({compute_type}) ===")
        model: WhisperModel | None = None
        load_time_s = 0.0
        idle_vram = 0.0
        idle_ram = 0.0

        with ResourceMonitor() as load_mon:
            t0 = time.perf_counter()
            try:
                model = WhisperModel(model_name, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
                load_time_s = time.perf_counter() - t0
            except Exception as exc:
                err_row = BenchRow(
                    model=model_name,
                    device=device,
                    compute_type=compute_type,
                    lang_label="*",
                    status=f"load_failed: {type(exc).__name__}: {exc}",
                )
                all_rows.append(err_row)
                print(f"  SKIPPED ({err_row.status})")
                continue

        smi_idle = query_nvidia_smi()
        if smi_idle:
            idle_vram = smi_idle["vram_used_mib"]
        idle_ram = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)

        if enforce_vram_cap and not is_cuda_vram_safe(max(idle_vram, load_mon.peak_vram_mib)):
            v_peak = max(idle_vram, load_mon.peak_vram_mib)
            msg = f"skipped: peak VRAM {v_peak:.0f} MiB > 3.2 GB limit ({LARGE_V3_VRAM_LIMIT_MIB:.0f} MiB)"
            print(f"  ABORTING {model_name} ({msg})")
            all_rows.append(
                BenchRow(
                    model=model_name,
                    device=device,
                    compute_type=compute_type,
                    lang_label="*",
                    status=msg,
                    load_time_s=round(load_time_s, 2),
                    idle_vram_mib=round(idle_vram, 1),
                    peak_vram_mib=round(v_peak, 1),
                )
            )
            del model
            gc.collect()
            continue

        hf_tok = getattr(model, "hf_tokenizer", None)
        warmup_clip = next(
            (arr for _, t, arr in clips_audio if normalize_music_text(t) != "none"),
            clips_audio[0][2],
        )

        for lang_label, lang_code, raw_hw in lang_configs:
            prompt_text = f"Songs and artists: {raw_hw}." if raw_hw else None
            capped_prompt, capped_hw, tok_count = cap_whisper_prompt_and_hotwords(
                prompt_text,
                raw_hw,
                hf_tokenizer=hf_tok,
                max_tokens=MAX_WHISPER_PROMPT_TOKENS,
            )
            print(f"  Running config [{lang_label}] (prompt+hotwords tokens={tok_count}/{MAX_WHISPER_PROMPT_TOKENS})...")

            row = BenchRow(
                model=model_name,
                device=device,
                compute_type=compute_type,
                lang_label=lang_label,
                prompt_tokens=tok_count,
                load_time_s=round(load_time_s, 2),
                idle_vram_mib=round(idle_vram, 1),
                idle_ram_mib=round(idle_ram, 1),
            )
            try:
                with ResourceMonitor() as mon:
                    # 1 untimed warmup pass on first real speech clip
                    _transcribe_raw(
                        model,
                        warmup_clip,
                        lang_code,
                        capped_prompt or None,
                        capped_hw or None,
                        vad_filter=False,
                    )

                    scores: list[float] = []
                    clip_times: list[float] = []
                    tracks_ok = 0
                    lib_hits = 0
                    details: list[dict[str, Any]] = []

                    for fname, truth, wav_arr in clips_audio:
                        tx, dt_clip = _transcribe_raw(
                            model,
                            wav_arr,
                            lang_code,
                            capped_prompt or None,
                            capped_hw or None,
                            vad_filter=False,
                        )
                        clip_times.append(dt_clip)
                        sc = score_transcript(tx, truth, store=store, sp=sp, media_mgr=media_mgr)
                        sc["file"] = fname
                        sc["elapsed_s"] = round(dt_clip, 3)
                        scores.append(sc["match_score"])
                        if sc["track_ok"]:
                            tracks_ok += 1
                        if sc["library_match"]:
                            lib_hits += 1
                        details.append(sc)
                        ok_tag = "OK" if sc["track_ok"] else "MISS"
                        pick_str = sc["autoplay_pick"] or sc["decision"]
                        print(
                            f"    [{fname}] truth={truth!r} | tx={tx!r} | roman={sc['roman']!r} "
                            f"| score={sc['match_score']} | ranker={pick_str} [{ok_tag}] ({dt_clip:.3f}s)"
                        )

                    # Hallucination check (vad_filter=True on 5s silence, beep alone, AND clip_01.wav)
                    sil_tx, _ = _transcribe_raw(
                        model, silence_audio, lang_code, capped_prompt or None, capped_hw or None, vad_filter=True
                    )
                    beep_tx, _ = _transcribe_raw(
                        model, beep_audio, lang_code, capped_prompt or None, capped_hw or None, vad_filter=True
                    )
                    c01_tx, _ = _transcribe_raw(
                        model, clip01_audio, lang_code, capped_prompt or None, capped_hw or None, vad_filter=True
                    )

                row.peak_vram_mib = round(mon.peak_vram_mib, 1)
                row.peak_ram_mib = round(mon.peak_ram_mib, 1)
                row.avg_cpu_pct = mon.avg_cpu_percent
                row.gpu_temp_c = round(mon.max_temp_c, 1)
                row.gpu_clock_mhz = round(mon.peak_clock_mhz, 0)
                row.clip_avg_s = round(statistics.fmean(clip_times), 3) if clip_times else 0.0
                row.warm_latency_s = row.clip_avg_s
                row.total_time_s = round(sum(clip_times), 3)
                row.avg_match = round(statistics.fmean(scores), 1) if scores else 0.0
                row.tracks_ok = tracks_ok
                row.errors_out_of_10 = len(clips_audio) - tracks_ok
                row.lib_hits = lib_hits
                row.silence_hallucination = sil_tx
                row.beep_hallucination = beep_tx
                row.clip01_hallucination = c01_tx
                row.clip_details = details

                if enforce_vram_cap and not is_cuda_vram_safe(row.peak_vram_mib):
                    row.status = f"exceeded_3.2GB_cap ({row.peak_vram_mib:.0f} MiB)"
            except Exception as exc:
                row.status = f"runtime_error: {type(exc).__name__}: {exc}"
                print(f"    FAILED: {row.status}")
            all_rows.append(row)

            if enforce_vram_cap and row.status != "ok":
                break

        del model
        gc.collect()

    # Formatted summary table (headline = TracksOK X/10)
    n_clips = len(clips_audio)
    print("\n" + "=" * 144)
    print(
        f"{'Model':15} {'Dev/Comp':18} {'Lang':12} {'Tok':>4} {'Load(s)':>7} {'ClipAvg(s)':>10} {'Total(s)':>9} "
        f"{'IdleVRAM':>8} {'PeakVRAM':>8} {'TracksOK':>9} {'Avg%':>6} {'Halluc':<8} {'Status'}"
    )
    print("-" * 144)
    for r in all_rows:
        has_h = any((r.silence_hallucination, r.beep_hallucination, r.clip01_hallucination))
        h_flag = "YES" if has_h else "NONE"
        tok_str = f"{r.prompt_tokens}" if r.prompt_tokens else "0"
        print(
            f"{r.model:15} {f'{r.device}/{r.compute_type}':18} {r.lang_label:12} {tok_str:>4} "
            f"{r.load_time_s:7.2f} {r.clip_avg_s:10.3f} {r.total_time_s:9.3f} "
            f"{r.idle_vram_mib:8.0f} {r.peak_vram_mib:8.0f} "
            f"{f'{r.tracks_ok}/{n_clips}':>9} {r.avg_match:6.1f} {h_flag:<8} {r.status}"
        )
    print("=" * 144)

    print("\nHallucination Check (vad_filter=True on 5s silence, beep_only_5s, clip_01.wav):")
    for r in all_rows:
        if r.status != "ok":
            continue
        non_empty = []
        if r.silence_hallucination:
            non_empty.append(f"silence={r.silence_hallucination!r}")
        if r.beep_hallucination:
            non_empty.append(f"beep={r.beep_hallucination!r}")
        if r.clip01_hallucination:
            non_empty.append(f"clip_01={r.clip01_hallucination!r}")
        detail = " | ".join(non_empty) if non_empty else "CLEAN (all 3 empty)"
        print(f"  - {r.model} ({r.compute_type}, {r.lang_label}): {detail}")

    winner = recommend_winner(all_rows)
    if winner is not None:
        print(
            f"\nRECOMMENDED WINNER: model={winner.model}, device={winner.device}, "
            f"compute_type={winner.compute_type}, lang={winner.lang_label} "
            f"(TracksOK={winner.tracks_ok}/{n_clips}, avg={winner.avg_match:.1f}%, "
            f"clip_avg={winner.clip_avg_s:.3f}s, total={winner.total_time_s:.3f}s, "
            f"peak_vram={winner.peak_vram_mib:.0f} MiB, idle_vram={winner.idle_vram_mib:.0f} MiB, "
            f"peak_ram={winner.peak_ram_mib:.0f} MiB)"
        )
        vram_headroom = (4096.0 - winner.peak_vram_mib) if winner.peak_vram_mib else 0.0
        if winner.peak_vram_mib >= 3500.0:
            print(f"VRAM WARNING: Peak {winner.peak_vram_mib:.0f} MiB is close to 4096 MiB!")
        elif winner.peak_vram_mib > 0:
            print(f"VRAM Headroom: {vram_headroom:.0f} MiB free below 4096 MiB (with Spotify={bg['spotify']}, Chrome={bg['chrome']}).")

    report_path = samples_dir / "benchmark_report.json"
    report_path.write_text(json.dumps([asdict(r) for r in all_rows], indent=2), encoding="utf-8")
    print(f"Full report saved to {report_path}\nNOTE: config.yaml was NOT modified (awaiting Stage 3 approval).")
    return 0


def _clean_display_title(raw_title: str) -> str:
    """Trim redundant feature/version noise when suggesting a spoken title prompt."""
    base = strip_feat_and_version_words(raw_title).strip()
    return base or raw_title.strip()


def suggest_v2_titles(store: MusicStore, limit: int = 15) -> list[str]:
    """
    Offer up to 15 speakable song titles from data/music.db (top/recent/liked),
    putting Tauba Tauba, Tum Hi Ho, Kangna Tera Ni, Brown Munde, Kun Faya Kun,
    and Save Your Tears first whenever available.
    """
    with store._connect() as conn:
        rows = conn.execute(
            """
            SELECT title, artist, source_flags, popularity
            FROM library_tracks
            ORDER BY
                (INSTR(COALESCE(source_flags, ''), 'top') > 0) DESC,
                (INSTR(COALESCE(source_flags, ''), 'recent') > 0) DESC,
                (INSTR(COALESCE(source_flags, ''), 'liked') > 0) DESC,
                popularity DESC
            """
        ).fetchall()
        mem_rows = conn.execute(
            "SELECT title, artist FROM song_memory ORDER BY updated_at DESC"
        ).fetchall()

    candidates: list[tuple[str, str]] = []
    seen_norm: set[str] = set()

    def _push(title: str, artist: str) -> None:
        t_clean = _clean_display_title(str(title))
        if not t_clean:
            return
        # Keep Latin-script speakable prompts prioritized cleanly
        ascii_ratio = sum(1 for c in t_clean if ord(c) < 128) / max(1, len(t_clean))
        if ascii_ratio < 0.8:
            return
        primary_artist = str(artist or "").split(",")[0].strip()
        label = f"{t_clean} by {primary_artist}" if primary_artist else t_clean
        key = normalize_music_text(t_clean)
        if key and key not in seen_norm:
            seen_norm.add(key)
            candidates.append((t_clean, label))

    for title, artist, _, _ in rows:
        _push(str(title), str(artist or ""))
    for title, artist in mem_rows:
        _push(str(title), str(artist or ""))

    picked: list[str] = []
    used_idx: set[int] = set()

    # 1. Guarantee priority tracks first if present in music.db
    for kw in PRIORITY_V2_KEYWORDS:
        kw_norm = normalize_music_text(kw)
        best_i: int | None = None
        best_score = 0.0
        for idx, (t_clean, _) in enumerate(candidates):
            if idx in used_idx:
                continue
            t_norm = normalize_music_text(t_clean)
            if kw_norm in t_norm:
                score = 100.0
            else:
                score = float(fuzz.ratio(kw_norm, t_norm))
            if score >= 80.0 and score > best_score:
                best_score = score
                best_i = idx
        if best_i is not None:
            used_idx.add(best_i)
            picked.append(candidates[best_i][1])

    # 2. Fill up to 15 from top/recent/liked
    for idx, (_, label) in enumerate(candidates):
        if len(picked) >= limit:
            break
        if idx not in used_idx:
            used_idx.add(idx)
            picked.append(label)

    return picked[:limit]


def _parse_title_selection_tokens(raw_line: str, suggested: list[str]) -> list[str]:
    """Parse Enter, '1-10', '1 2 3', or comma-separated indices/custom titles."""
    text = raw_line.strip()
    if not text:
        return list(suggested[:V2_NUM_TITLES])

    # If purely integers/ranges separated by spaces (no commas), split on whitespace
    if "," not in text and re.fullmatch(r"[\d\s-]+", text):
        parts = text.split()
    else:
        parts = [p.strip() for p in text.split(",") if p.strip()]

    out: list[str] = []
    seen_low: set[str] = set()

    def _add(val: str) -> None:
        v = val.strip()
        if v and v.lower() not in seen_low:
            seen_low.add(v.lower())
            out.append(v)

    for tok in parts:
        rng = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
        if rng:
            lo, hi = int(rng.group(1)), int(rng.group(2))
            step = 1 if hi >= lo else -1
            for n in range(lo, hi + step, step):
                if 1 <= n <= len(suggested):
                    _add(suggested[n - 1])
            continue
        if tok.isdigit():
            n = int(tok)
            if 1 <= n <= len(suggested):
                _add(suggested[n - 1])
            continue
        _add(tok)
    return out


def prompt_select_10_titles(
    suggested: list[str],
    num_titles: int = V2_NUM_TITLES,
    input_fn: Any = input,
) -> list[str]:
    """Display 15 suggested titles from music.db and collect 10 selected/typed titles."""
    print(f"\nTop {len(suggested)} titles from data\\music.db (top/recent/liked):")
    for idx, item in enumerate(suggested, start=1):
        print(f"  [{idx:2d}] {item}")
    print(
        f"\nEnter numbers (e.g. '1-10' or '1,2,4'), custom song titles separated by commas, "
        f"or press Enter for 1-{min(num_titles, len(suggested))}:"
    )

    first = input_fn("Select 10 titles> ")
    chosen = _parse_title_selection_tokens(first, suggested)[:num_titles]
    seen_low = {c.lower() for c in chosen}

    while len(chosen) < num_titles:
        nxt = input_fn(f"  Title #{len(chosen) + 1}/{num_titles} (number 1-{len(suggested)} or custom name)> ").strip()
        if not nxt:
            continue
        parsed = _parse_title_selection_tokens(nxt, suggested)
        for p in parsed:
            if len(chosen) >= num_titles:
                break
            if p.lower() not in seen_low:
                seen_low.add(p.lower())
                chosen.append(p)
    return chosen


def compute_clip_quality_metrics(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    baseline_noise_rms: float | None = None,
) -> dict[str, Any]:
    """Compute peak, RMS, clipping %, estimated noise floor & SNR (dB), and quality flags."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        flags = ["low_peak(<0.1)", "low_snr(<15dB)"]
        return {
            "peak": 0.0,
            "rms": 0.0,
            "clipped_pct": 0.0,
            "noise_floor_rms": 0.0,
            "snr_db": 0.0,
            "quality_flags": flags,
            "is_low_quality": True,
        }

    peak = float(np.max(np.abs(mono)))
    rms = compute_rms(mono)
    clipped_pct = float(100.0 * np.mean(np.abs(mono) >= 0.99))

    frame_len = max(1, int(0.03 * sample_rate))
    n_frames = mono.size // frame_len
    if n_frames >= 3:
        trimmed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(trimmed, dtype=np.float64), axis=1))
        hi_thresh = float(np.percentile(frame_rms, 60))
        speech_frames = frame_rms[frame_rms >= hi_thresh]
        active_rms = float(np.sqrt(np.mean(np.square(speech_frames)))) if speech_frames.size else rms
        clip_p10 = float(np.percentile(frame_rms, 10))
        if baseline_noise_rms is not None and baseline_noise_rms > 0 and clip_p10 > active_rms * 0.45:
            noise_floor = float(baseline_noise_rms)
        else:
            noise_floor = clip_p10
    else:
        active_rms = rms
        noise_floor = float(baseline_noise_rms) if (baseline_noise_rms and baseline_noise_rms > 0) else (rms * 0.1)

    noise_floor = max(1e-6, noise_floor)
    snr_db = float(20.0 * np.log10(max(active_rms, 1e-6) / noise_floor))

    flags: list[str] = []
    if peak < 0.1:
        flags.append("low_peak(<0.1)")
    if clipped_pct > 1.0:
        flags.append("clipping(>1%)")
    if snr_db < 15.0:
        flags.append("low_snr(<15dB)")

    return {
        "peak": round(peak, 4),
        "rms": round(rms, 4),
        "clipped_pct": round(clipped_pct, 3),
        "noise_floor_rms": round(noise_floor, 6),
        "snr_db": round(snr_db, 1),
        "quality_flags": flags,
        "is_low_quality": len(flags) > 0,
    }


def _default_fixed_mic_record(duration_s: float, audio_cfg: Any) -> np.ndarray:
    samples = sd.rec(
        int(duration_s * audio_cfg.sample_rate),
        samplerate=audio_cfg.sample_rate,
        channels=audio_cfg.channels,
        dtype="float32",
        device=audio_cfg.input_device,
    )
    sd.wait()
    if samples.ndim > 1:
        return samples[:, 0].astype(np.float32, copy=False)
    return samples.reshape(-1).astype(np.float32, copy=False)


def record_samples_v2(
    cfg: Any,
    samples_dir: Path | None = None,
    input_fn: Any = input,
    sleep_fn: Any = time.sleep,
    play_fn: Any | None = None,
    recorder_factory: Any | None = None,
    fixed_record_fn: Any | None = None,
) -> dict[str, Any]:
    """
    Stage 2 v3 interactive recorder into data/bench_samples_v2/:
    - Offers 15 titles from data/music.db; picks/types 10 (no typing after takes)
    - Records 3 takes per title via live MicRecorder (VAD endpoint, max 6s)
    - Ready tone -> 0.5 s pause -> capture
    - Records 5 s silence + 5 s room-noise clips and stores signal quality metrics/flags
    """
    target_dir = samples_dir if samples_dir is not None else (cfg.data_dir / V2_SAMPLES_SUBDIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    v2_audio_cfg = replace(cfg.audio, max_record_s=V2_MAX_SPEECH_S)
    sr = int(v2_audio_cfg.sample_rate)

    recorder = recorder_factory(v2_audio_cfg) if recorder_factory is not None else MicRecorder(v2_audio_cfg)
    play_beep = (
        play_fn
        if play_fn is not None
        else (lambda arr, rate: sd.play(arr, samplerate=rate, device=v2_audio_cfg.output_device, blocking=True))
    )
    rec_fixed = fixed_record_fn if fixed_record_fn is not None else _default_fixed_mic_record

    store = MusicStore(cfg.data_dir / "music.db")
    suggested = suggest_v2_titles(store, limit=15)
    titles = prompt_select_10_titles(suggested, num_titles=V2_NUM_TITLES, input_fn=input_fn)
    beep = make_beep(sample_rate=sr)

    clips_meta: list[dict[str, Any]] = []
    print(f"\nRecording {len(titles)} titles x {V2_TAKES_PER_TITLE} takes into {target_dir}")
    print(f"Live capture path: MicRecorder (max {V2_MAX_SPEECH_S:.0f}s, VAD silence={v2_audio_cfg.silence_duration_s:.2f}s).")

    for s_idx, title in enumerate(titles, start=1):
        for take_idx in range(1, V2_TAKES_PER_TITLE + 1):
            while True:
                print("\n" + "-" * 64)
                print(f"[Song {s_idx}/{len(titles)} | Take {take_idx}/{V2_TAKES_PER_TITLE}] SAY ON SCREEN TITLE:")
                print(f"  >>>  {title}  <<<")
                input_fn("Press Enter when ready...")
                play_beep(beep, sr)
                sleep_fn(0.5)
                print(f"  Listening (speak '{title}', max {V2_MAX_SPEECH_S:.0f}s)...")
                cap = recorder.record_utterance(timeout_s=12.0)
                if cap is None or cap.audio.size == 0:
                    ans = input_fn("  No speech detected above VAD threshold. Retry this take? [Y/n] ").strip().lower()
                    if ans in {"n", "no"}:
                        proc_arr = np.zeros(int(0.5 * sr), dtype=np.float32)
                        raw_arr = None
                        break
                    continue
                proc_arr = np.asarray(cap.audio, dtype=np.float32).reshape(-1)
                raw_arr = getattr(cap, "raw_audio", None)
                break

            fname = f"clip_{s_idx:02d}_take_{take_idx}.wav"
            save_wav_16k(target_dir / fname, proc_arr, sample_rate=sr)

            raw_fname: str | None = None
            if raw_arr is not None:
                raw_mono = np.asarray(raw_arr, dtype=np.float32).reshape(-1)
                if raw_mono.shape != proc_arr.shape or not np.allclose(raw_mono, proc_arr, atol=1e-6):
                    raw_fname = f"clip_{s_idx:02d}_take_{take_idx}_raw.wav"
                    save_wav_16k(target_dir / raw_fname, raw_mono, sample_rate=sr)

            prelim_q = compute_clip_quality_metrics(proc_arr, sample_rate=sr)
            print(
                f"  Saved {fname} ({proc_arr.size / float(sr):.2f}s) | "
                f"peak={prelim_q['peak']:.3f} rms={prelim_q['rms']:.4f} "
                f"clip={prelim_q['clipped_pct']:.2f}% snr={prelim_q['snr_db']:.1f}dB"
            )
            clips_meta.append(
                {
                    "file": fname,
                    "raw_file": raw_fname,
                    "song_index": s_idx,
                    "take": take_idx,
                    "truth": title,
                    "duration_s": round(proc_arr.size / float(sr), 3),
                }
            )

    print("\n" + "-" * 64)
    print("[Control 1/2] SILENCE CLIP (5.0 s): stay completely quiet.")
    input_fn("Press Enter when ready...")
    play_beep(beep, sr)
    sleep_fn(0.5)
    print("  Recording 5.0 s silence now...")
    silence_arr = rec_fixed(5.0, v2_audio_cfg)
    save_wav_16k(target_dir / "silence_5s.wav", silence_arr, sample_rate=sr)

    print("\n" + "-" * 64)
    print("[Control 2/2] ROOM NOISE CLIP (5.0 s): normal ambient room noise, do not speak.")
    input_fn("Press Enter when ready...")
    play_beep(beep, sr)
    sleep_fn(0.5)
    print("  Recording 5.0 s room noise now...")
    room_noise_arr = rec_fixed(5.0, v2_audio_cfg)
    save_wav_16k(target_dir / "room_noise_5s.wav", room_noise_arr, sample_rate=sr)

    sil_rms = compute_rms(silence_arr)
    noise_rms = compute_rms(room_noise_arr)
    baseline_noise = noise_rms if noise_rms > 1e-6 else (sil_rms if sil_rms > 1e-6 else None)

    flagged_count = 0
    for item in clips_meta:
        arr = load_wav_16k(target_dir / item["file"])
        q = compute_clip_quality_metrics(arr, sample_rate=sr, baseline_noise_rms=baseline_noise)
        item.update(q)
        if q["is_low_quality"]:
            flagged_count += 1

    manifest = {
        "version": 2,
        "sample_rate": sr,
        "max_record_s": V2_MAX_SPEECH_S,
        "titles": titles,
        "silence_file": "silence_5s.wav",
        "room_noise_file": "room_noise_5s.wav",
        "silence_metrics": compute_clip_quality_metrics(silence_arr, sample_rate=sr),
        "room_noise_metrics": compute_clip_quality_metrics(room_noise_arr, sample_rate=sr),
        "clips": clips_meta,
    }
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2 v3 dataset ({len(clips_meta)} takes + silence + room_noise) to {manifest_path}")
    print(f"Flagged low-quality clips: {flagged_count}/{len(clips_meta)}")
    return manifest


def most_common_transcript(transcripts: list[str]) -> str:
    """Return the most frequent transcript across takes (tie-breaking by earliest order)."""
    cleaned = [t.strip() for t in transcripts if t and t.strip()]
    if not cleaned:
        return "<empty>"
    counts = Counter(t.lower() for t in cleaned)
    best_low = max(counts, key=lambda k: counts[k])
    for t in cleaned:
        if t.lower() == best_low:
            return t
    return cleaned[0]


@dataclass(slots=True)
class V2ModelSummary:
    model: str
    device: str
    compute_type: str
    status: str = "ok"
    prompt_tokens: int = 0
    load_time_s: float = 0.0
    clip_avg_s: float = 0.0
    total_time_s: float = 0.0
    idle_vram_mib: float = 0.0
    peak_vram_mib: float = 0.0
    total_takes: int = 0
    tracks_correct: int = 0
    mishears: int = 0
    wrong_autoplay: int = 0
    no_match_or_ask: int = 0
    avg_match: float = 0.0
    silence_text: str = ""
    room_noise_text: str = ""
    per_song: dict[str, dict[str, Any]] = field(default_factory=dict)
    take_details: list[dict[str, Any]] = field(default_factory=list)


def aggregate_v2_summary(
    model_name: str,
    device: str,
    compute_type: str,
    take_details: list[dict[str, Any]],
    titles: list[str],
    *,
    prompt_tokens: int = 0,
    load_time_s: float = 0.0,
    idle_vram_mib: float = 0.0,
    peak_vram_mib: float = 0.0,
    silence_text: str = "",
    room_noise_text: str = "",
    exclude_low_quality: bool = False,
    status: str = "ok",
) -> V2ModelSummary:
    """Compute per-model Stage 2 v3 metrics and per-song cells (optionally excluding low-quality clips)."""
    pool = [d for d in take_details if not (exclude_low_quality and d.get("is_low_quality"))]
    correct = sum(1 for d in pool if d.get("outcome") == "correct")
    wrong_auto = sum(1 for d in pool if d.get("outcome") == "wrong_autoplay")
    no_match_ask = sum(1 for d in pool if d.get("outcome") == "no_match_or_ask")
    mishears = len(pool) - correct
    avg_match = round(statistics.fmean([float(d.get("match_score", 0.0)) for d in pool]), 1) if pool else 0.0
    times = [float(d.get("elapsed_s", 0.0)) for d in pool]
    clip_avg_s = round(statistics.fmean(times), 3) if times else 0.0
    total_time_s = round(sum(times), 3) if times else 0.0

    per_song: dict[str, dict[str, Any]] = {}
    for title in titles:
        song_takes = [d for d in pool if d.get("truth") == title]
        song_ok = sum(1 for d in song_takes if d.get("outcome") == "correct")
        common_tx = most_common_transcript([str(d.get("transcript", "")) for d in song_takes])
        per_song[title] = {
            "correct": song_ok,
            "total": len(song_takes),
            "most_common_transcript": common_tx,
        }

    return V2ModelSummary(
        model=model_name,
        device=device,
        compute_type=compute_type,
        status=status,
        prompt_tokens=prompt_tokens,
        load_time_s=round(load_time_s, 2),
        clip_avg_s=clip_avg_s,
        total_time_s=total_time_s,
        idle_vram_mib=round(idle_vram_mib, 1),
        peak_vram_mib=round(peak_vram_mib, 1),
        total_takes=len(pool),
        tracks_correct=correct,
        mishears=mishears,
        wrong_autoplay=wrong_auto,
        no_match_or_ask=no_match_ask,
        avg_match=avg_match,
        silence_text=silence_text,
        room_noise_text=room_noise_text,
        per_song=per_song,
        take_details=pool,
    )


def decide_v2_winner(summaries: list[V2ModelSummary]) -> tuple[str | None, str]:
    """
    Recommend a GPU model ONLY if it gets >= 4 more correct tracks than base.en
    AND no more wrong-song autoplays than base.en. Otherwise say 'stay on base.en'.
    """
    base = next((s for s in summaries if s.model == "base.en" and s.status == "ok"), None)
    if base is None:
        return None, "stay on base.en (base.en baseline missing)"

    qualifying: list[V2ModelSummary] = []
    for s in summaries:
        if s.status != "ok" or s.device != "cuda":
            continue
        if (s.tracks_correct - base.tracks_correct) >= 4 and s.wrong_autoplay <= base.wrong_autoplay:
            qualifying.append(s)

    if not qualifying:
        gpus = [s for s in summaries if s.device == "cuda" and s.status == "ok"]
        if not gpus:
            return None, "stay on base.en (no qualifying GPU results)"
        best_gpu = max(gpus, key=lambda g: (g.tracks_correct, -g.wrong_autoplay, g.avg_match, -g.clip_avg_s))
        delta = best_gpu.tracks_correct - base.tracks_correct
        return None, (
            f"stay on base.en (best GPU {best_gpu.model}: delta={delta:+d} vs +4 needed, "
            f"wrong_autoplay={best_gpu.wrong_autoplay} vs base={base.wrong_autoplay})"
        )

    winner = max(qualifying, key=lambda g: (g.tracks_correct, -g.wrong_autoplay, g.avg_match, -g.clip_avg_s))
    delta = winner.tracks_correct - base.tracks_correct
    return winner.model, (
        f"RECOMMEND {winner.model} ({winner.device}/{winner.compute_type}): "
        f"{winner.tracks_correct}/{winner.total_takes} correct ({delta:+d} vs base.en={base.tracks_correct}/{base.total_takes}), "
        f"wrong_autoplay={winner.wrong_autoplay} <= base={base.wrong_autoplay}"
    )


def format_v2_report(
    titles: list[str],
    summaries: list[V2ModelSummary],
    clean_summaries: list[V2ModelSummary],
    flagged_clips: list[dict[str, Any]],
) -> str:
    """Format the Stage 2 v3 side-by-side grid, per-model breakdown, quality exclusions, and decision."""
    lines: list[str] = []
    # 1. Side-by-side grid (rows = song, columns = model)
    lines.append("\n=== SIDE-BY-SIDE GRID (rows = song, cols = model) ===")
    col_w = 34
    song_w = 32
    header = f"{'Song':<{song_w}} | " + " | ".join(f"{f'{s.model} ({s.device})':<{col_w}}" for s in summaries)
    lines.append(header)
    lines.append("-" * len(header))
    for title in titles:
        t_disp = (title[: song_w - 2] + "..") if len(title) > song_w else title
        cells: list[str] = []
        for s in summaries:
            info = s.per_song.get(title, {})
            ok_c = info.get("correct", 0)
            tot_c = info.get("total", 0)
            tx = str(info.get("most_common_transcript", "-"))
            cell = f"{ok_c}/{tot_c} | {tx}"
            if len(cell) > col_w:
                cell = cell[: col_w - 2] + ".."
            cells.append(f"{cell:<{col_w}}")
        lines.append(f"{t_disp:<{song_w}} | " + " | ".join(cells))

    # 2. Per-model summary table (full takes)
    lines.append("\n=== PER-MODEL METRICS (ALL TAKES) ===")
    m_hdr = (
        f"{'Model':15} {'Dev/Comp':18} {'Tok':>4} {'Correct':>9} {'Mishear':>8} "
        f"{'WrongAuto':>9} {'NoMatch/Ask':>11} {'Avg%':>6} {'Lat(s)':>7} {'IdleVRAM':>8} {'PeakVRAM':>8} {'Status'}"
    )
    lines.append(m_hdr)
    lines.append("-" * len(m_hdr))
    for s in summaries:
        lines.append(
            f"{s.model:15} {f'{s.device}/{s.compute_type}':18} {s.prompt_tokens:4d} "
            f"{f'{s.tracks_correct}/{s.total_takes}':>9} {s.mishears:8d} "
            f"{s.wrong_autoplay:9d} {s.no_match_or_ask:11d} {s.avg_match:6.1f} "
            f"{s.clip_avg_s:7.3f} {s.idle_vram_mib:8.0f} {s.peak_vram_mib:8.0f} {s.status}"
        )

    lines.append("\n=== SILENCE & ROOM NOISE CHECKS (language='en', vad_filter=True, 100-tok prompt) ===")
    for s in summaries:
        sil_disp = s.silence_text if s.silence_text else "<empty>"
        noi_disp = s.room_noise_text if s.room_noise_text else "<empty>"
        lines.append(f"  - {s.model:15}: silence={sil_disp!r} | room_noise={noi_disp!r}")

    # 3. Flagged low-quality clips & excluded results
    lines.append("\n=== FLAGGED LOW-QUALITY CLIPS (peak<0.1, clipping>1%, SNR<15dB) ===")
    if not flagged_clips:
        lines.append("  None (all clips met peak >= 0.1, clipping <= 1%, and SNR >= 15 dB).")
    else:
        for fc in flagged_clips:
            lines.append(
                f"  - {fc['file']} ({fc['truth']!r}): peak={fc.get('peak')}, "
                f"rms={fc.get('rms')}, clipped={fc.get('clipped_pct')}%, "
                f"snr={fc.get('snr_db')} dB | flags={fc.get('quality_flags')}"
            )
        lines.append("\n=== PER-MODEL METRICS (EXCLUDING FLAGGED CLIPS) ===")
        for cs in clean_summaries:
            lines.append(
                f"  - {cs.model:15}: {cs.tracks_correct}/{cs.total_takes} correct | "
                f"mishears={cs.mishears} | wrong_autoplay={cs.wrong_autoplay} | "
                f"no_match/ask={cs.no_match_or_ask} | avg={cs.avg_match:.1f}%"
            )

    _, decision_line = decide_v2_winner(summaries)
    lines.append(f"\nDECISION: {decision_line}")
    return "\n".join(lines)


def run_benchmark_v2(
    args: argparse.Namespace,
    *,
    model_factory: Any = WhisperModel,
    sp_override: Any | None = None,
    cfg_override: Any | None = None,
) -> int:
    """Run the fair Stage 2 v3 comparison on data/bench_samples_v2/ using identical decode settings."""
    cfg = cfg_override if cfg_override is not None else load_config(args.config)
    register_cuda_dll_paths()
    cuda_ok, cuda_msg = detect_cuda_runtime()
    print(f"CUDA status: {cuda_msg}")

    samples_dir = Path(args.samples_dir) if args.samples_dir else (cfg.data_dir / V2_SAMPLES_SUBDIR)
    manifest_path = samples_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"Missing v2 dataset manifest: {manifest_path}\nRun with --record-v2 first.")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips_meta: list[dict[str, Any]] = manifest.get("clips") or []
    titles: list[str] = manifest.get("titles") or list(dict.fromkeys(str(c["truth"]) for c in clips_meta))
    if not clips_meta:
        print("Manifest contains no recorded clips.")
        return 1

    silence_file = samples_dir / str(manifest.get("silence_file") or "silence_5s.wav")
    noise_file = samples_dir / str(manifest.get("room_noise_file") or "room_noise_5s.wav")
    silence_audio = load_wav_16k(silence_file) if silence_file.exists() else np.zeros(5 * SAMPLE_RATE, dtype=np.float32)
    noise_audio = load_wav_16k(noise_file) if noise_file.exists() else np.zeros(5 * SAMPLE_RATE, dtype=np.float32)
    baseline_noise = compute_rms(noise_audio) or compute_rms(silence_audio) or None

    clips_loaded: list[tuple[dict[str, Any], np.ndarray]] = []
    flagged_clips: list[dict[str, Any]] = []
    for item in clips_meta:
        arr = load_wav_16k(samples_dir / item["file"])
        if "is_low_quality" not in item:
            item.update(compute_clip_quality_metrics(arr, sample_rate=int(cfg.audio.sample_rate), baseline_noise_rms=baseline_noise))
        if item.get("is_low_quality"):
            flagged_clips.append(item)
        clips_loaded.append((item, arr))

    from jarvice.tools.apps import AppManager
    from jarvice.tools.media import MediaManager

    media_mgr = MediaManager(cfg.data_dir, AppManager(cfg.data_dir, cfg.logs_dir, cfg.apps), cfg.music)
    store = media_mgr.store
    hotwords_raw = build_library_hotwords(cfg, store, max_entries=25)

    sp = sp_override
    if sp is None and not getattr(args, "offline", False):
        try:
            raw_sp, sp_diag, _ = media_mgr._get_spotify_client(open_browser=False)
            if raw_sp is None:
                print(f"Spotify API skipped ({sp_diag}); using offline music.db ranker.")
            else:
                sp = _CachingSpotifyProxy(raw_sp)
                print("End-to-end ranker: live Spotify API + data/music.db (with query cache).")
        except Exception as exc:
            print(f"Spotify client init skipped ({exc}); using offline music.db ranker.")

    specs = [DEFAULT_STAGE2_MATRIX[0]]
    if cuda_ok or model_factory is not WhisperModel:
        specs.extend(DEFAULT_STAGE2_MATRIX[1:])
    else:
        print("WARNING: CUDA DLLs/GPU not ready; only CPU base.en will run.")

    beam_size = int(cfg.stt.beam_size or 1)
    cpu_threads = min(8, max(2, os.cpu_count() or 4))
    summaries: list[V2ModelSummary] = []
    clean_summaries: list[V2ModelSummary] = []

    for model_name, device, compute_type, _ in specs:
        print(f"\n=== V2 Benchmark: {model_name} on {device} ({compute_type}) [lang=en, vad=True, beam={beam_size}] ===")
        with ResourceMonitor() as load_mon:
            t0 = time.perf_counter()
            try:
                model = model_factory(model_name, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
                load_time_s = time.perf_counter() - t0
            except Exception as exc:
                msg = f"load_failed: {type(exc).__name__}: {exc}"
                summaries.append(
                    V2ModelSummary(model=model_name, device=device, compute_type=compute_type, status=msg)
                )
                clean_summaries.append(
                    V2ModelSummary(model=model_name, device=device, compute_type=compute_type, status=msg)
                )
                continue

        smi_idle = query_nvidia_smi()
        idle_vram = smi_idle["vram_used_mib"] if smi_idle else max(0.0, load_mon.peak_vram_mib)

        capped_prompt, capped_hw, tok_count = cap_whisper_prompt_and_hotwords(
            f"Songs and artists: {hotwords_raw}.",
            hotwords_raw,
            hf_tokenizer=getattr(model, "hf_tokenizer", None),
            max_tokens=MAX_WHISPER_PROMPT_TOKENS,
        )
        print(f"  Prompt+hotwords capped at {tok_count}/{MAX_WHISPER_PROMPT_TOKENS} tokens")

        take_details: list[dict[str, Any]] = []
        with ResourceMonitor() as run_mon:
            # 1 untimed warmup pass using identical settings
            _transcribe_raw(
                model,
                clips_loaded[0][1],
                "en",
                capped_prompt or None,
                capped_hw or None,
                vad_filter=True,
                beam_size=beam_size,
            )

            for item, wav_arr in clips_loaded:
                tx, dt_clip = _transcribe_raw(
                    model,
                    wav_arr,
                    "en",
                    capped_prompt or None,
                    capped_hw or None,
                    vad_filter=True,
                    beam_size=beam_size,
                )
                sc = score_transcript(tx, item["truth"], store=store, sp=sp, media_mgr=media_mgr)
                if sc["track_ok"]:
                    outcome = "correct"
                elif sc["decision"] == "AUTO-PLAY":
                    outcome = "wrong_autoplay"
                else:
                    outcome = "no_match_or_ask"

                detail = {
                    "file": item["file"],
                    "song_index": item.get("song_index"),
                    "take": item.get("take"),
                    "truth": item["truth"],
                    "transcript": tx,
                    "roman": sc["roman"],
                    "match_score": sc["match_score"],
                    "decision": sc["decision"],
                    "autoplay_pick": sc["autoplay_pick"],
                    "outcome": outcome,
                    "elapsed_s": round(dt_clip, 3),
                    "is_low_quality": bool(item.get("is_low_quality")),
                }
                take_details.append(detail)
                print(
                    f"    [{item['file']}] {item['truth']!r} -> {tx!r} | "
                    f"{sc['autoplay_pick'] or sc['decision']} [{outcome}] ({dt_clip:.3f}s)"
                )

            sil_tx, _ = _transcribe_raw(
                model, silence_audio, "en", capped_prompt or None, capped_hw or None, vad_filter=True, beam_size=beam_size
            )
            noise_tx, _ = _transcribe_raw(
                model, noise_audio, "en", capped_prompt or None, capped_hw or None, vad_filter=True, beam_size=beam_size
            )

        peak_vram = max(idle_vram, run_mon.peak_vram_mib)
        summaries.append(
            aggregate_v2_summary(
                model_name,
                device,
                compute_type,
                take_details,
                titles,
                prompt_tokens=tok_count,
                load_time_s=load_time_s,
                idle_vram_mib=idle_vram,
                peak_vram_mib=peak_vram,
                silence_text=sil_tx,
                room_noise_text=noise_tx,
                exclude_low_quality=False,
            )
        )
        clean_summaries.append(
            aggregate_v2_summary(
                model_name,
                device,
                compute_type,
                take_details,
                titles,
                prompt_tokens=tok_count,
                load_time_s=load_time_s,
                idle_vram_mib=idle_vram,
                peak_vram_mib=peak_vram,
                silence_text=sil_tx,
                room_noise_text=noise_tx,
                exclude_low_quality=True,
            )
        )
        del model
        gc.collect()

    report_text = format_v2_report(titles, summaries, clean_summaries, flagged_clips)
    print(report_text)

    _, decision_line = decide_v2_winner(summaries)
    out_json = samples_dir / "benchmark_report_v2.json"
    out_json.write_text(
        json.dumps(
            {
                "titles": titles,
                "flagged_clips": flagged_clips,
                "models": [asdict(s) for s in summaries],
                "models_excluding_flagged": [asdict(cs) for cs in clean_summaries],
                "decision": decision_line,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved v2 report to {out_json}\nNOTE: config.yaml was NOT modified (Stage 3 not started).")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Jarvice Stage 2 GTX 1650 STT Benchmark")
    p.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    p.add_argument("--samples-dir", type=Path, default=None, help="WAV sample directory")
    p.add_argument("--clips", type=int, default=10, help="Number of song/artist clips to record (v1 mode, default 10)")
    p.add_argument("--record-seconds", type=float, default=5.0, help="Recording length per clip (v1 mode, default 5.0)")
    p.add_argument("--skip-record", action="store_true", help="Reuse existing WAVs + manifest.json without re-recording")
    p.add_argument("--with-spotify", action="store_true", help="Also run Stage 1 Spotify + music.db ranker evaluation (v1 mode)")
    p.add_argument("--all-models", action="store_true", help="Include medium and large-v3 in addition to the Stage 2 trio (v1 mode)")
    p.add_argument("--record-v2", action="store_true", help="Record Stage 2 v3 dataset (10 titles x 3 takes + silence + room noise via live MicRecorder) into data/bench_samples_v2")
    p.add_argument("--bench-v2", action="store_true", help="Run fair Stage 2 v3 comparison on data/bench_samples_v2")
    p.add_argument("--offline", action="store_true", help="Skip live Spotify API search in --bench-v2 (offline music.db only)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.record_v2:
        cfg = load_config(args.config)
        target_dir = Path(args.samples_dir) if args.samples_dir else (cfg.data_dir / V2_SAMPLES_SUBDIR)
        record_samples_v2(cfg, samples_dir=target_dir)
        return 0
    if args.bench_v2:
        return run_benchmark_v2(args)
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
