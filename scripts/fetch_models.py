"""Download Jarvice models into <repo>\\models (or --models-dir) for offline / portable use.

Default: faster-whisper base.en + openwakeword ONNX files (hey_jarvis + melspectrogram + embedding).
Optional: --turbo (large-v3-turbo, ~1.6 GB, GPU song pass) and/or --small (~0.5 GB).

Layout produced (picked up automatically by Jarvice with local_files_only=True):
  models\\faster-whisper-base.en\\        model.bin, config.json, tokenizer.json, vocabulary.*
  models\\faster-whisper-large-v3-turbo\\ (optional)
  models\\faster-whisper-small\\          (optional)
  models\\openwakeword\\                  hey_jarvis_v0.1.onnx, melspectrogram.onnx, embedding_model.onnx
  models\\silero_vad\\                    silero_vad_v6.onnx (copied from faster-whisper, used by vad_filter)

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\fetch_models.py [--turbo] [--small] [--models-dir PATH] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jarvice.models import (  # noqa: E402
    SILERO_VAD_FILE,
    SILERO_VAD_SUBDIR,
    WAKE_FEATURE_FILES,
    WAKE_SUBDIR,
    download_wake_model_files,
    installed_silero_vad_path,
    wake_model_filename,
    whisper_folder_name,
)

# faster-whisper model name -> Hugging Face repo used by faster_whisper.download_model
WHISPER_MODELS: dict[str, str] = {
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def folder_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def fetch_whisper(model_name: str, models_dir: Path) -> Path:
    from faster_whisper import download_model

    target = models_dir / whisper_folder_name(model_name)
    if (target / "model.bin").is_file():
        print(f"  {model_name}: already present at {target}")
        return target
    print(f"  {model_name}: downloading into {target} ...")
    target.mkdir(parents=True, exist_ok=True)
    download_model(model_name, output_dir=str(target))
    return target


def fetch_silero_vad(models_dir: Path) -> Path:
    """Copy faster-whisper's bundled silero_vad_v6.onnx into models\\silero_vad (no network)."""
    import shutil

    target = models_dir / SILERO_VAD_SUBDIR / SILERO_VAD_FILE
    if target.is_file():
        print(f"  silero vad: already present at {target}")
        return target
    src = installed_silero_vad_path()
    if src is None:
        raise FileNotFoundError("faster-whisper assets do not contain silero_vad_v6.onnx")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    print(f"  silero vad: copied {src} -> {target}")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Jarvice models for offline/portable use")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models", help="Target folder")
    parser.add_argument("--turbo", action="store_true", help="Also fetch large-v3-turbo (~1.6 GB, GPU song pass)")
    parser.add_argument("--small", action="store_true", help="Also fetch small (~0.5 GB)")
    parser.add_argument("--wake-model", default="hey_jarvis", help="openwakeword model name (default hey_jarvis)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be downloaded and exit")
    args = parser.parse_args(argv)

    models_dir: Path = args.models_dir.expanduser().resolve()
    whisper = ["base.en"] + (["large-v3-turbo"] if args.turbo else []) + (["small"] if args.small else [])
    wake_files = [wake_model_filename(args.wake_model), *WAKE_FEATURE_FILES]

    print(f"Models folder: {models_dir}")
    if args.dry_run:
        for name in whisper:
            print(f"  would fetch whisper {name} ({WHISPER_MODELS.get(name, name)}) -> {models_dir / whisper_folder_name(name)}")
        for f in wake_files:
            print(f"  would fetch openwakeword {f} -> {models_dir / WAKE_SUBDIR / f}")
        print(f"  would copy silero vad {SILERO_VAD_FILE} -> {models_dir / SILERO_VAD_SUBDIR / SILERO_VAD_FILE}")
        return 0

    results: list[tuple[str, Path]] = []
    failures: list[str] = []
    for name in whisper:
        try:
            results.append((f"whisper {name}", fetch_whisper(name, models_dir)))
        except Exception as exc:
            failures.append(f"whisper {name}: {type(exc).__name__}: {exc}")

    try:
        print(f"  openwakeword: fetching {', '.join(wake_files)} ...")
        files = download_wake_model_files(args.wake_model, models_dir / WAKE_SUBDIR)
        for p in (files.model_path, files.melspec_path, files.embedding_path):
            results.append((f"openwakeword {p.name}", p))
    except Exception as exc:
        failures.append(f"openwakeword: {type(exc).__name__}: {exc}")

    try:
        results.append(("silero vad", fetch_silero_vad(models_dir)))
    except Exception as exc:
        failures.append(f"silero vad: {type(exc).__name__}: {exc}")

    print("\nDownloaded / present:")
    total = 0.0
    for label, path in results:
        size = folder_size_mb(path)
        total += size
        print(f"  {label:<36} {size:9.2f} MB  {path}")
    print(f"  {'TOTAL':<36} {total:9.2f} MB")
    if failures:
        print("\nFailed:")
        for f in failures:
            print(f"  {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
