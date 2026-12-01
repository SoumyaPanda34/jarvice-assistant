"""Offline replay and parameter sweep for saved --wake-test WAV clips using real detector code."""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jarvice.audio.wakeword import (
    AutomaticGainNormalizer,
    RollingPeakNormalizer,
    WakeWordDetector,
    soft_limit,
)
from jarvice.config import WakeWordConfig
from jarvice.paths import get_active_paths

FRAME_SAMPLES = WakeWordDetector.FRAME_SAMPLES
CLIPPED_RAW_PEAK = 0.95
QUIET_NO_SPEECH_PEAK = 0.05


class ReplayClip:
    """Loaded WAV clip split into 80ms int16 frames with source quality tag."""

    def __init__(self, name: str, path: Path, frames: list[np.ndarray], raw_peak: float, raw_rms: float, category: str) -> None:
        self.name = name
        self.path = path
        self.frames = frames
        self.raw_peak = raw_peak
        self.raw_rms = raw_rms
        self.category = category


class StrategyClipResult:
    """Detector scores & peak stats for one clip under one gain strategy."""

    def __init__(self, clip_name: str, category: str, raw_peak: float, peak_score: float, scores: list[float], avg_gain: float, max_boosted_peak: float) -> None:
        self.clip_name = clip_name
        self.category = category
        self.raw_peak = raw_peak
        self.peak_score = peak_score
        self.scores = scores
        self.avg_gain = avg_gain
        self.max_boosted_peak = max_boosted_peak


def load_wav_frames(wav_path: Path, frame_samples: int = FRAME_SAMPLES) -> ReplayClip:
    """Load 16 kHz mono int16 WAV into 1280-sample frames and classify clean/clipped/no_speech."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    flt = pcm.astype(np.float32) / 32768.0 if pcm.size else np.zeros(0, dtype=np.float32)
    raw_peak = float(np.max(np.abs(flt))) if flt.size else 0.0
    raw_rms = float(np.sqrt(np.mean(np.square(flt, dtype=np.float64)))) if flt.size else 0.0

    if raw_peak < QUIET_NO_SPEECH_PEAK:
        category = "no_speech"
    elif raw_peak >= CLIPPED_RAW_PEAK:
        category = "clipped"
    else:
        category = "clean"

    frames: list[np.ndarray] = []
    for start in range(0, pcm.size, frame_samples):
        chunk = pcm[start : start + frame_samples]
        if chunk.size < frame_samples:
            chunk = np.pad(chunk, (0, frame_samples - chunk.size))
        frames.append(chunk)

    return ReplayClip(
        name=wav_path.name,
        path=wav_path,
        frames=frames,
        raw_peak=raw_peak,
        raw_rms=raw_rms,
        category=category,
    )


def make_gain_processor(strategy: str) -> Callable[[np.ndarray], tuple[np.ndarray, float, float]]:
    """Build a per-frame gain processor backed by real RollingPeakNormalizer/AGC/soft_limit."""
    if strategy == "none":
        def _proc(fr: np.ndarray) -> tuple[np.ndarray, float, float]:
            flt = fr.astype(np.float32) / 32768.0
            return fr, 1.0, float(np.max(np.abs(flt))) if flt.size else 0.0
        return _proc

    if strategy.startswith("fixed_"):
        factor = float(strategy.split("_", 1)[1].rstrip("x"))
        def _proc(fr: np.ndarray) -> tuple[np.ndarray, float, float]:
            flt = fr.astype(np.float32) / 32768.0
            rp = float(np.max(np.abs(flt))) if flt.size else 0.0
            if abs(factor - 1.0) < 1e-3 and rp <= 0.80:
                return fr, 1.0, rp
            scaled = soft_limit(flt * factor, threshold=0.80, ceiling=0.90)
            out = np.clip(np.rint(scaled * 32768.0), -32768, 32767).astype(np.int16)
            return out, factor, float(np.max(np.abs(scaled))) if scaled.size else 0.0
        return _proc

    if strategy.startswith("peak_"):
        target = float(strategy.split("_", 1)[1])
        norm = RollingPeakNormalizer(target_peak=target, min_gain=1.0, max_gain=6.0, peak_ceiling=0.90, window_frames=10)
        def _proc(fr: np.ndarray) -> tuple[np.ndarray, float, float]:
            out, gain, _rr, _or, _rp = norm.process(fr)
            flt = out.astype(np.float32) / 32768.0
            return out, gain, float(np.max(np.abs(flt))) if flt.size else 0.0
        return _proc

    if strategy.startswith("rms_old_"):
        agc = AutomaticGainNormalizer(target_rms=0.08, min_gain=5.0, max_gain=12.0)
        def _proc(fr: np.ndarray) -> tuple[np.ndarray, float, float]:
            out, gain, _r, _o, _p = agc.process(fr)
            flt = out.astype(np.float32) / 32768.0
            return out, gain, float(np.max(np.abs(flt))) if flt.size else 0.0
        return _proc

    if strategy.startswith("rms_1x_") or strategy == "rms":
        agc = AutomaticGainNormalizer(target_rms=0.08, min_gain=1.0, max_gain=6.0)
        def _proc(fr: np.ndarray) -> tuple[np.ndarray, float, float]:
            out, gain, _r, _o, _p = agc.process(fr)
            flt = out.astype(np.float32) / 32768.0
            return out, gain, float(np.max(np.abs(flt))) if flt.size else 0.0
        return _proc

    raise ValueError(f"Unknown gain strategy: {strategy}")


def eval_trigger_rule(
    scores: list[float],
    threshold: float,
    single_frame_threshold: float,
    frames_required: int,
    frame_window: int,
) -> bool:
    """Evaluate real WakeWordDetector.step_and_check trigger logic over precomputed scores."""
    cfg = WakeWordConfig(
        threshold=threshold,
        single_frame_threshold=single_frame_threshold,
        consecutive_frames=frames_required,
        frame_window=frame_window,
    )
    det = WakeWordDetector(cfg)
    it = iter(scores)
    det.predict_frame = lambda _pcm: next(it)  # type: ignore[method-assign]
    dummy = np.zeros(0, dtype=np.int16)
    for _ in scores:
        _, triggered, _ = det.step_and_check(dummy)
        if triggered:
            return True
    return False


def count_triggers_in_stream(
    scores: list[float],
    threshold: float,
    single_frame_threshold: float,
    frames_required: int,
    frame_window: int,
    cooldown_frames: int = 19,
) -> int:
    """Count false triggers on background audio via real WakeWordDetector.step_and_check + cooldown."""
    cfg = WakeWordConfig(
        threshold=threshold,
        single_frame_threshold=single_frame_threshold,
        consecutive_frames=frames_required,
        frame_window=frame_window,
    )
    det = WakeWordDetector(cfg)
    det._model = object()
    it = iter(scores)
    det.predict_frame = lambda _pcm: next(it)  # type: ignore[method-assign]
    dummy = np.zeros(0, dtype=np.int16)
    cd = 0
    hits = 0
    for _ in scores:
        s, triggered, _ = det.step_and_check(dummy)
        del s
        if cd > 0:
            cd -= 1
            det._streak = 0
            det._score_window.clear()
            continue
        if triggered:
            hits += 1
            det._streak = 0
            det._score_window.clear()
            cd = cooldown_frames
    return hits


def score_clips_for_strategy(
    detector: WakeWordDetector,
    clips: list[ReplayClip],
    strategy: str,
) -> list[StrategyClipResult]:
    """Score every clip once under a gain strategy through the real openwakeword detector."""
    results: list[StrategyClipResult] = []
    for clip in clips:
        detector.reset()
        proc_fn = make_gain_processor(strategy)
        scores: list[float] = []
        gains: list[float] = []
        max_bpeak = 0.0
        for fr in clip.frames:
            proc_fr, g, bpeak = proc_fn(fr)
            max_bpeak = max(max_bpeak, bpeak)
            gains.append(g)
            scores.append(detector.predict_frame(proc_fr))
        results.append(
            StrategyClipResult(
                clip_name=clip.name,
                category=clip.category,
                raw_peak=clip.raw_peak,
                peak_score=max(scores) if scores else 0.0,
                scores=scores,
                avg_gain=float(np.mean(gains)) if gains else 1.0,
                max_boosted_peak=max_bpeak,
            )
        )
    return results


def discover_wavs(dirs: list[Path], include_background: bool = False) -> tuple[list[ReplayClip], list[ReplayClip]]:
    """Load wake attempt WAVs (and archived run_* attempts) plus optional background WAVs."""
    wake_clips: list[ReplayClip] = []
    bg_clips: list[ReplayClip] = []
    for d in dirs:
        if not d.exists():
            continue
        candidates = list(sorted(d.glob("*.wav")))
        for sub in sorted(d.glob("run_*")):
            if sub.is_dir():
                candidates.extend(sorted(sub.glob("*.wav")))
        for wav_path in candidates:
            low = wav_path.name.lower()
            if "background" in low or "silence" in low or "noise" in low or "beep" in low:
                if include_background:
                    bg_clips.append(load_wav_frames(wav_path))
            else:
                label = wav_path.name if wav_path.parent == d else f"{wav_path.parent.name}/{wav_path.name}"
                clip = load_wav_frames(wav_path)
                clip.name = label
                wake_clips.append(clip)
    return wake_clips, bg_clips


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay saved wake WAVs across gain & trigger sweeps.")
    parser.add_argument(
        "--dir",
        type=Path,
        nargs="+",
        default=[get_active_paths().data_dir / "wake_samples"],
        help="Directories containing wake attempt WAV files",
    )
    parser.add_argument(
        "--bg-dir",
        type=Path,
        nargs="*",
        default=[get_active_paths().data_dir / "bench_samples_v2"],
        help="Optional directories of non-wake/background WAV files for false-trigger estimation",
    )
    args = parser.parse_args(argv)

    wake_clips, bg_from_wake = discover_wavs(args.dir, include_background=True)
    bg_clips = list(bg_from_wake)
    for bd in args.bg_dir or []:
        if bd.exists():
            for wp in sorted(bd.glob("*.wav")):
                bg_clips.append(load_wav_frames(wp))

    if not wake_clips:
        print("No wake WAV clips found.")
        return 1

    clean_clips = [c for c in wake_clips if c.category == "clean"]
    clipped_clips = [c for c in wake_clips if c.category == "clipped"]
    quiet_clips = [c for c in wake_clips if c.category == "no_speech"]

    print(
        f"Loaded {len(wake_clips)} wake clip(s): "
        f"{len(clean_clips)} clean, {len(clipped_clips)} clipped-at-source (raw_peak>=0.95), "
        f"{len(quiet_clips)} no-speech (<0.05)."
    )
    print(f"Loaded {len(bg_clips)} non-wake/background clip(s) for false-trigger scoring.")

    detector = WakeWordDetector(WakeWordConfig())
    detector.load()

    strategies = [
        "none",
        "fixed_1x",
        "fixed_2x",
        "fixed_3x",
        "fixed_5x",
        "peak_0.3",
        "peak_0.45",
        "peak_0.5",
        "peak_0.7",
        "rms_1x_0.08",
        "rms_old_0.08",
    ]

    cached: dict[str, list[StrategyClipResult]] = {}
    bg_cached: dict[str, list[StrategyClipResult]] = {}
    for strat in strategies:
        cached[strat] = score_clips_for_strategy(detector, wake_clips, strat)
        bg_cached[strat] = score_clips_for_strategy(detector, bg_clips, strat) if bg_clips else []

    print("\n=== PER-CLIP PEAK SCORES BY GAIN STRATEGY ===")
    header = "Clip            | Cat     | RawPk | " + " | ".join(f"{s:>12s}" for s in strategies)
    print(header)
    print("-" * len(header))
    for group_label, group_filter in [("CLEAN", "clean"), ("CLIPPED", "clipped"), ("NO_SPEECH", "no_speech")]:
        indices = [i for i, c in enumerate(wake_clips) if c.category == group_filter]
        if not indices:
            continue
        print(f"-- {group_label} ({len(indices)}) --")
        for i in indices:
            c = wake_clips[i]
            vals = " | ".join(f"{cached[s][i].peak_score:12.3f}" for s in strategies)
            print(f"{c.name:15s} | {c.category:7s} | {c.raw_peak:5.3f} | {vals}")

    print("\n=== SWEEP SUMMARY (CLEAN vs ALL CLIPS + NON-WAKE FALSE TRIGGERS) ===")
    print(
        f"{'Strategy':12s} | {'Thresh':6s} | {'Rule':8s} | {'Single':6s} | "
        f"{'CleanHits':9s} | {'ClippHits':9s} | {'AllHits':7s} | {'BG_Peak':7s} | {'BG_Trig':7s}"
    )
    print("-" * 92)
    thresholds = [0.12, 0.15, 0.20, 0.25, 0.30]
    rules = [("2_consec", 2, 2), ("2_of_3", 2, 3)]
    singles = [0.35, 0.40]

    best_rows: list[tuple[int, int, int, float, str, str, float, int, int, int, float, int]] = []
    for strat in strategies:
        res_list = cached[strat]
        bg_list = bg_cached[strat]
        bg_peak = max((r.peak_score for r in bg_list), default=0.0)
        for thr in thresholds:
            for rule_name, req, win in rules:
                for sf in singles:
                    c_hits = sum(
                        1 for r in res_list
                        if r.category == "clean" and eval_trigger_rule(r.scores, thr, sf, req, win)
                    )
                    cl_hits = sum(
                        1 for r in res_list
                        if r.category == "clipped" and eval_trigger_rule(r.scores, thr, sf, req, win)
                    )
                    all_hits = sum(
                        1 for r in res_list
                        if eval_trigger_rule(r.scores, thr, sf, req, win)
                    )
                    bg_trig = sum(
                        count_triggers_in_stream(r.scores, thr, sf, req, win)
                        for r in bg_list
                    )
                    best_rows.append((c_hits, -bg_trig, all_hits, thr, strat, rule_name, sf, c_hits, cl_hits, all_hits, bg_peak, bg_trig))

    for row in sorted(best_rows, key=lambda x: (-x[0], -x[1], -x[2], -x[3], -x[6]))[:40]:
        _, _, _, thr, strat, rule_name, sf, c_hits, cl_hits, all_hits, bg_peak, bg_trig = row
        print(
            f"{strat:12s} | {thr:6.2f} | {rule_name:8s} | {sf:6.2f} | "
            f"{c_hits:2d}/{len(clean_clips):<6d} | {cl_hits:2d}/{len(clipped_clips):<6d} | "
            f"{all_hits:2d}/{len(wake_clips):<4d} | {bg_peak:7.3f} | {bg_trig:7d}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
