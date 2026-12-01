"""Bundled-model lookup for Whisper and openwakeword (Phase 4.5 portable foundation).

Order for Whisper (faster-whisper):
  1. <models_dir>\\faster-whisper-<name> (or <resource_dir>\\models\\...) containing model.bin
     -> passed as a folder with local_files_only=True (no network, no HF cache).
  2. otherwise the model name exactly as before (Hugging Face cache; downloads there if missing).

Order for openwakeword:
  1. <models_dir>\\openwakeword\\{<model>.onnx, melspectrogram.onnx, embedding_model.onnx}
  2. the openwakeword package's resources\\models folder (identical to the pre-4.5 behaviour)
  3. download the three ONNX files into the writable models dir (never into site-packages);
     if offline -> report "The wake word model is missing and I'm offline" and run hotkey-only.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("jarvice.models")

WHISPER_FOLDER_PREFIX = "faster-whisper-"
WAKE_SUBDIR = "openwakeword"
WAKE_FEATURE_FILES: tuple[str, str] = ("melspectrogram.onnx", "embedding_model.onnx")
WAKE_RELEASE_BASE = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/"
_KNOWN_WAKE_FILES: dict[str, str] = {
    "alexa": "alexa_v0.1.onnx",
    "hey_mycroft": "hey_mycroft_v0.1.onnx",
    "hey_jarvis": "hey_jarvis_v0.1.onnx",
    "hey_rhasspy": "hey_rhasspy_v0.1.onnx",
    "timer": "timer_v0.1.onnx",
    "weather": "weather_v0.1.onnx",
}
WAKE_MISSING_OFFLINE_MSG = "The wake word model is missing and I'm offline"
WAKE_MISSING_DOWNLOAD_FAILED_MSG = "The wake word model is missing and I couldn't download it"


# ---------------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------------


def whisper_folder_name(model_name: str) -> str:
    return f"{WHISPER_FOLDER_PREFIX}{model_name.strip()}"


def find_bundled_whisper(model_name: str, search_dirs: list[Path]) -> Path | None:
    """Return <dir>\\faster-whisper-<name> containing model.bin from the first search dir that has it."""
    name = (model_name or "").strip()
    if not name or os.sep in name or "/" in name:
        return None
    for base in search_dirs:
        cand = Path(base) / whisper_folder_name(name)
        if (cand / "model.bin").is_file():
            return cand
    return None


def hf_cache_dir() -> Path:
    """Where faster-whisper/huggingface_hub downloads models when no bundled copy exists."""
    try:
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)
    except Exception:
        return Path.home() / ".cache" / "huggingface" / "hub"


class WhisperModelResolver:
    """Callable mapping a Whisper model name -> (model_size_or_path, extra WhisperModel kwargs)."""

    def __init__(self, search_dirs: list[Path], print_fn: Callable[[str], None] = print) -> None:
        self.search_dirs = [Path(d) for d in search_dirs]
        self._print_fn = print_fn
        self._announced: set[str] = set()

    def __call__(self, model_name: str) -> tuple[str, dict[str, Any]]:
        bundled = find_bundled_whisper(model_name, self.search_dirs)
        if bundled is not None:
            self._announce(model_name, f"[models] {model_name}: using bundled {bundled} (local_files_only)")
            return str(bundled), {"local_files_only": True}
        where = self.search_dirs[0] if self.search_dirs else "models"
        self._announce(
            model_name,
            f"[models] {model_name}: no bundled copy in {where}; using the Hugging Face cache "
            f"{hf_cache_dir()} (downloads there if missing)",
        )
        return model_name, {}

    def _announce(self, key: str, msg: str) -> None:
        if key in self._announced:
            return
        self._announced.add(key)
        try:
            self._print_fn(msg)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# openwakeword
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WakeModelFiles:
    model_path: Path
    melspec_path: Path
    embedding_path: Path
    source: str  # "bundled" | "package" | "downloaded"

    @property
    def folder(self) -> Path:
        return self.model_path.parent


@dataclass(slots=True)
class WakeModelResolution:
    files: WakeModelFiles | None
    message: str = ""


def wake_model_filename(model_name: str) -> str:
    """'hey_jarvis' -> 'hey_jarvis_v0.1.onnx'; an explicit '*.onnx' path keeps its basename."""
    name = (model_name or "").strip()
    if name.lower().endswith(".onnx"):
        return Path(name).name
    key = name.replace(" ", "_")
    return _KNOWN_WAKE_FILES.get(key, f"{key}_v0.1.onnx")


def package_wake_dir() -> Path | None:
    """openwakeword's own resources/models folder, located without importing the package."""
    try:
        spec = importlib.util.find_spec("openwakeword")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0]) / "resources" / "models"


def _files_in(folder: Path, model_file: str, source: str) -> WakeModelFiles | None:
    model_path = folder / model_file
    mel = folder / WAKE_FEATURE_FILES[0]
    emb = folder / WAKE_FEATURE_FILES[1]
    if model_path.is_file() and mel.is_file() and emb.is_file():
        return WakeModelFiles(model_path=model_path, melspec_path=mel, embedding_path=emb, source=source)
    return None


def find_wake_model_files(
    model_name: str,
    search_dirs: list[Path],
    package_dir: Path | None | object = ...,
) -> WakeModelFiles | None:
    """Bundled <models>\\openwakeword first, then the package resources folder."""
    model_file = wake_model_filename(model_name)
    for base in search_dirs:
        found = _files_in(Path(base) / WAKE_SUBDIR, model_file, "bundled")
        if found is not None:
            return found
    pkg = package_wake_dir() if package_dir is ... else package_dir
    if isinstance(pkg, Path):
        return _files_in(pkg, model_file, "package")
    return None


def _urllib_download(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=30) as resp, open(tmp, "wb") as fh:  # noqa: S310 (fixed https URL)
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, dest)


def download_wake_model_files(
    model_name: str,
    target_dir: Path,
    download_fn: Callable[[str, Path], None] = _urllib_download,
) -> WakeModelFiles:
    """Download the wake ONNX + feature ONNX files into target_dir (skipping files already there)."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    model_file = wake_model_filename(model_name)
    for fname in (model_file, *WAKE_FEATURE_FILES):
        dest = target_dir / fname
        if not dest.is_file():
            download_fn(WAKE_RELEASE_BASE + fname, dest)
    found = _files_in(target_dir, model_file, "downloaded")
    if found is None:
        raise FileNotFoundError(f"Wake model files incomplete in {target_dir}")
    return found


def resolve_wake_model(
    model_name: str,
    search_dirs: list[Path],
    download_dir: Path | Callable[[], Path],
    *,
    online_fn: Callable[[], bool],
    download_fn: Callable[[str, Path], None] = _urllib_download,
    package_dir: Path | None | object = ...,
    print_fn: Callable[[str], None] = print,
) -> WakeModelResolution:
    """Find the wake model, downloading it into the writable models dir when missing and online."""
    found = find_wake_model_files(model_name, search_dirs, package_dir=package_dir)
    if found is not None:
        return WakeModelResolution(found)
    if not online_fn():
        return WakeModelResolution(None, WAKE_MISSING_OFFLINE_MSG)
    target = (download_dir() if callable(download_dir) else Path(download_dir)) / WAKE_SUBDIR
    print_fn(f"[wake] '{model_name}' model not found; downloading it into {target} ...")
    try:
        files = download_wake_model_files(model_name, target, download_fn=download_fn)
    except Exception as exc:
        logger.warning("Wake model download failed: %s", exc)
        return WakeModelResolution(None, WAKE_MISSING_DOWNLOAD_FAILED_MSG)
    return WakeModelResolution(files)


def _sklearn_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("sklearn", "scipy"))


def ensure_openwakeword_importable() -> bool:
    """Let `openwakeword` import when scipy/scikit-learn are not installed (Jarvice Lite).

    openwakeword/__init__.py eagerly imports custom_verifier_model, which needs scipy + sklearn
    (~170 MB) only for *training* custom verifiers. When they are missing, register a tiny stand-in
    module first. Returns True when the stand-in was installed (never when sklearn is available).
    """
    name = "openwakeword.custom_verifier_model"
    if name in sys.modules or _sklearn_available():
        return False
    stub = types.ModuleType(name)

    def train_custom_verifier(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("Custom wake verifier training needs scikit-learn, which Jarvice Lite does not include.")

    stub.train_custom_verifier = train_custom_verifier  # type: ignore[attr-defined]
    sys.modules[name] = stub
    return True


def load_wake_detector(detector: Any, files: WakeModelFiles) -> None:
    """Load `detector` (WakeWordDetector) from resolved files without changing detection logic.

    Every source (bundled, downloaded, package) builds the same onnx openwakeword Model with the
    wake model, melspectrogram and embedding paths passed explicitly, then hands it to the detector.
    So a bundled models\\openwakeword folder means zero reads from site-packages, and
    WakeWordDetector.load()'s download-into-site-packages fallback is never reached (detector.load()
    returns early once _model is set). wakeword.py itself is unchanged.
    """
    ensure_openwakeword_importable()
    from openwakeword.model import Model

    stem = files.model_path.stem
    kwargs: dict[str, Any] = {
        "wakeword_models": [str(files.model_path)],
        "inference_framework": "onnx",
        "melspec_model_path": str(files.melspec_path),
        "embedding_model_path": str(files.embedding_path),
    }
    verifier_paths = list(detector._resolve_verifier_models().values())
    if verifier_paths and not _sklearn_available():
        logger.warning("Custom wake verifier needs scikit-learn (not in Jarvice Lite); using the base wake model only.")
        verifier_paths = []
    if verifier_paths:
        kwargs["custom_verifier_models"] = {stem: verifier_paths[0]}
        kwargs["custom_verifier_threshold"] = float(getattr(detector.cfg, "custom_verifier_threshold", 0.10))
    model = Model(**kwargs)
    keys = list(model.models.keys())
    detector._model = model
    detector._model_key = keys[0] if keys else stem
    logger.info("Loaded openwakeword model '%s' from %s (%s)", detector._model_key, files.folder, files.source)


# ---------------------------------------------------------------------------
# Silero VAD (faster-whisper vad_filter=True)
# ---------------------------------------------------------------------------

SILERO_VAD_FILE = "silero_vad_v6.onnx"
SILERO_VAD_SUBDIR = "silero_vad"


def find_bundled_silero_vad(search_dirs: list[Path]) -> Path | None:
    """<models>\\silero_vad\\silero_vad_v6.onnx from the first search dir that has it."""
    for base in search_dirs:
        cand = Path(base) / SILERO_VAD_SUBDIR / SILERO_VAD_FILE
        if cand.is_file():
            return cand
    return None


def installed_silero_vad_path() -> Path | None:
    """faster-whisper's own assets copy (inside _MEIPASS only if PyInstaller collected the data)."""
    try:
        import faster_whisper.utils as fw_utils

        cand = Path(fw_utils.get_assets_path()) / SILERO_VAD_FILE
        return cand if cand.is_file() else None
    except Exception:
        return None


def install_silero_vad_path(search_dirs: list[Path], print_fn: Callable[[str], None] = print) -> Path | None:
    """Point faster-whisper's VAD loader at a bundled silero_vad_v6.onnx when present.

    faster_whisper.vad.get_vad_model() reads os.path.join(get_assets_path(), "silero_vad_v6.onnx"),
    i.e. the package's assets folder. A frozen build only has that file if PyInstaller collected
    faster_whisper's data files, so prefer <models>\\silero_vad when it exists (path hook only;
    VAD parameters and decoding settings are untouched). Returns the file that will be used.
    """
    bundled = find_bundled_silero_vad(search_dirs)
    if bundled is not None:
        try:
            import faster_whisper.vad as fw_vad

            folder = str(bundled.parent)
            fw_vad.get_assets_path = lambda: folder
            fw_vad.get_vad_model.cache_clear()
            return bundled
        except Exception as exc:
            logger.warning("Could not install bundled Silero VAD path: %s", exc)
    installed = installed_silero_vad_path()
    if installed is None:
        try:
            print_fn(
                f"[models] Silero VAD ({SILERO_VAD_FILE}) not found in models\\{SILERO_VAD_SUBDIR} or faster-whisper "
                "assets; speech-to-text with vad_filter will fail until it is restored (scripts\\fetch_models.py)."
            )
        except Exception:
            pass
    return installed
