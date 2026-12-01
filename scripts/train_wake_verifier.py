"""Record clean positive/negative voice clips and train openWakeWord's custom verifier."""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jarvice.audio.wakeword import (
    _capture_frames_from_mic,
    _save_pcm16_wav,
    play_wake_chime,
)
from jarvice.config import AudioConfig, WakeWordConfig, load_config


def record_verifier_dataset(
    pos_dir: Path,
    neg_dir: Path,
    audio_cfg: AudioConfig,
    *,
    num_pos: int = 30,
    num_neg: int = 30,
    clip_duration_s: float = 3.0,
    capture_fn: Callable[[float], list[np.ndarray]] | None = None,
    beep_fn: Callable[[], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    print_fn: Callable[[str], None] = print,
    max_retries_per_clip: int = 2,
) -> tuple[list[Path], list[Path]]:
    """Capture num_pos clean 'Hey Jarvis' WAVs and num_neg non-wake speech/noise WAVs."""
    pos_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)
    grab = capture_fn or (lambda dur: _capture_frames_from_mic(dur, audio_cfg))
    beep = beep_fn or (lambda: play_wake_chime(output_device=audio_cfg.output_device, freq_hz=880.0))

    pos_paths: list[Path] = []
    print_fn(f"\n--- Step 1/2: Record {num_pos} clean 'Hey Jarvis' clips ({clip_duration_s:.1f}s each) ---")
    for idx in range(1, num_pos + 1):
        out_path = pos_dir / f"pos_{idx:02d}.wav"
        chosen_frames: list[np.ndarray] = []
        for attempt in range(max_retries_per_clip + 1):
            print_fn(f"[POS {idx}/{num_pos}] Say 'Hey Jarvis' after the beep...")
            beep()
            sleep_fn(0.5)
            frames = grab(clip_duration_s)
            pcm = np.concatenate(frames) if frames else np.zeros(0, dtype=np.int16)
            raw_peak = float(np.max(np.abs(pcm.astype(np.float32) / 32768.0))) if pcm.size else 0.0
            if raw_peak < 0.05 and attempt < max_retries_per_clip:
                print_fn(f"  -> Too quiet (raw_peak={raw_peak:.3f} < 0.05); retrying...")
                continue
            if raw_peak >= 0.95 and attempt < max_retries_per_clip:
                print_fn(f"  -> Clipped (raw_peak={raw_peak:.3f} >= 0.95); retrying slightly quieter...")
                continue
            chosen_frames = frames
            break
        _save_pcm16_wav(out_path, chosen_frames, sample_rate=audio_cfg.sample_rate)
        pos_paths.append(out_path)
        sleep_fn(0.3)

    neg_paths: list[Path] = []
    print_fn(
        f"\n--- Step 2/2: Record {num_neg} non-wake speech/noise clips ({clip_duration_s:.1f}s each) ---\n"
        "Speak normal sentences, read random words, or play background speech WITHOUT saying 'Hey Jarvis'."
    )
    for idx in range(1, num_neg + 1):
        out_path = neg_dir / f"neg_{idx:02d}.wav"
        print_fn(f"[NEG {idx}/{num_neg}] Speak random non-wake words or room audio after the beep...")
        beep()
        sleep_fn(0.5)
        frames = grab(clip_duration_s)
        _save_pcm16_wav(out_path, frames, sample_rate=audio_cfg.sample_rate)
        neg_paths.append(out_path)
        sleep_fn(0.3)

    return pos_paths, neg_paths


def collect_clean_existing_wavs(wake_dir: Path, neg_dir: Path) -> tuple[list[Path], list[Path]]:
    """Collect clean spoken wake WAVs (0.05 <= peak < 0.95) and non-wake WAVs from existing folders."""
    import wave

    def _peak(p: Path) -> float:
        with wave.open(str(p), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        return float(np.max(np.abs(pcm.astype(np.float32) / 32768.0))) if pcm.size else 0.0

    pos: list[Path] = []
    for search_dir in (wake_dir / "verifier_pos", wake_dir):
        if not search_dir.exists():
            continue
        for wp in sorted(search_dir.glob("*.wav")):
            low = wp.name.lower()
            if "background" in low:
                continue
            pk = _peak(wp)
            if 0.05 <= pk < 0.95:
                pos.append(wp)

    neg: list[Path] = []
    for search_dir in (wake_dir / "verifier_neg", neg_dir):
        if not search_dir.exists():
            continue
        for wp in sorted(search_dir.glob("*.wav")):
            neg.append(wp)
    bg = wake_dir / "background.wav"
    if bg.exists():
        neg.append(bg)
    return pos, neg


def train_custom_verifier_from_wavs(
    pos_wavs: list[Path],
    neg_wavs: list[Path],
    output_path: Path,
    wake_cfg: WakeWordConfig,
    *,
    feature_threshold: float = 0.05,
    augment_n: int = 5,
    print_fn: Callable[[str], None] = print,
) -> tuple[Path, int, int]:
    """Extract openWakeWord features from WAVs and train/save the logistic regression verifier."""
    from openwakeword import custom_verifier_model as cvm
    from openwakeword.model import Model

    if not pos_wavs:
        raise ValueError("No clean positive WAV clips found for custom verifier training.")
    if not neg_wavs:
        raise ValueError("No negative WAV clips found for custom verifier training.")

    oww = Model(wakeword_models=[wake_cfg.model], inference_framework="onnx")
    model_key = list(oww.models.keys())[0]

    pos_batches = []
    for p in pos_wavs:
        feats = cvm.get_reference_clip_features(
            str(p), oww, model_key, threshold=feature_threshold, N=augment_n
        )
        if feats.shape[0] > 0:
            pos_batches.append(feats)
    if not pos_batches:
        raise ValueError(
            f"No frames in positive clips exceeded feature_threshold={feature_threshold}. "
            "Record clearer 'Hey Jarvis' clips or lower --feature-threshold."
        )
    positive_features = np.vstack(pos_batches)

    neg_batches = []
    for p in neg_wavs:
        feats = cvm.get_reference_clip_features(str(p), oww, model_key, threshold=0.0, N=1)
        if feats.shape[0] > 0:
            neg_batches.append(feats)
    if not neg_batches:
        raise ValueError("No frames extracted from negative clips.")
    negative_features = np.vstack(neg_batches)

    features = np.vstack((positive_features, negative_features))
    labels = np.array([1] * positive_features.shape[0] + [0] * negative_features.shape[0])
    lr_model = cvm.train_verifier_model(features, labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(lr_model, handle)

    print_fn(
        f"Saved custom verifier to {output_path} "
        f"(pos_examples={positive_features.shape[0]}, neg_examples={negative_features.shape[0]})."
    )
    print_fn(
        "To enable it in config.yaml (disabled by default):\n"
        f"  wake_word.custom_verifier_enabled: true\n"
        f"  wake_word.custom_verifier_path: \"{output_path}\""
    )
    return output_path, int(positive_features.shape[0]), int(negative_features.shape[0])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record custom wake clips & train openWakeWord verifier.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--record", action="store_true", help="Record 30 positive + 30 negative WAV clips")
    parser.add_argument("--from-existing", action="store_true", help="Include clean WAVs already in data/wake_samples")
    parser.add_argument("--train", action="store_true", help="Train data/wake_verifier.pkl from recorded WAVs")
    parser.add_argument("--num-pos", type=int, default=30)
    parser.add_argument("--num-neg", type=int, default=30)
    parser.add_argument("--feature-threshold", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=None, help="Output .pkl path (default data/wake_verifier.pkl)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    wake_dir = cfg.data_dir / "wake_samples"
    pos_dir = wake_dir / "verifier_pos"
    neg_dir = wake_dir / "verifier_neg"
    out_path = args.output or (cfg.data_dir / "wake_verifier.pkl")

    do_train = args.train or not args.record
    pos_wavs: list[Path] = []
    neg_wavs: list[Path] = []

    if args.record:
        pos_wavs, neg_wavs = record_verifier_dataset(
            pos_dir,
            neg_dir,
            cfg.audio,
            num_pos=args.num_pos,
            num_neg=args.num_neg,
        )
        do_train = True

    if args.from_existing or (do_train and not pos_wavs):
        ex_pos, ex_neg = collect_clean_existing_wavs(wake_dir, cfg.data_dir / "bench_samples_v2")
        pos_wavs.extend(p for p in ex_pos if p not in pos_wavs)
        neg_wavs.extend(p for p in ex_neg if p not in neg_wavs)

    if do_train:
        train_custom_verifier_from_wavs(
            pos_wavs,
            neg_wavs,
            out_path,
            cfg.wake_word,
            feature_threshold=args.feature_threshold,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
