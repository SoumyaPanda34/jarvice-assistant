# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: Jarvice Lite, CPU-only, console --onedir (dist\\Jarvice\\Jarvice.exe).

Build with scripts\\build_lite.py (runs this spec inside .venv-lite, then places the neutral
config.yaml and the bundled models next to Jarvice.exe and runs the privacy/bloat scan).

Layout produced:
  dist\\Jarvice\\Jarvice.exe          console launcher
  dist\\Jarvice\\_internal\\          Python runtime + packages (sys._MEIPASS / resource_dir)
  dist\\Jarvice\\config.yaml          neutral defaults (copied by build_lite.py)
  dist\\Jarvice\\models\\...          base.en, openwakeword (3 ONNX), silero_vad (copied by build_lite.py)
"""

import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

ROOT = Path(SPECPATH).resolve().parent  # noqa: F821  (SPECPATH is injected by PyInstaller)

hiddenimports = [
    # TTS / Windows COM
    "pyttsx3.drivers",
    "pyttsx3.drivers.sapi5",
    "comtypes",
    "comtypes.client",
    "comtypes.stream",
    "win32com",
    "win32com.client",
    "pythoncom",
    "pywintypes",
    "winreg",
    # Reminders: APScheduler resolves executors/jobstores/triggers through entry points
    "apscheduler.schedulers.background",
    "apscheduler.executors.pool",
    "apscheduler.jobstores.memory",
    "apscheduler.triggers.date",
    "apscheduler.triggers.interval",
    "apscheduler.triggers.cron",
    "tzlocal",
    # Speech / wake / audio
    "faster_whisper",
    "faster_whisper.vad",
    "ctranslate2",
    "tokenizers",
    "onnxruntime",
    "openwakeword.model",
    "openwakeword.utils",
    "openwakeword.vad",
    "sounddevice",
    "edge_tts",
    # Music (imported lazily inside functions)
    "spotipy",
    "spotipy.oauth2",
    "yt_dlp",
    "PIL.ImageGrab",
]

datas = []
datas += copy_metadata("APScheduler")  # entry_points() groups apscheduler.executors/jobstores/triggers
datas += copy_metadata("tzlocal")
datas += collect_data_files("faster_whisper")  # assets\\silero_vad_v6.onnx kept as a fallback copy
datas += collect_data_files("certifi")  # edge-tts / spotipy TLS roots

binaries = []
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("onnxruntime")

excludes = [
    # GPU / heavy ML not used by Lite
    "torch", "torchvision", "torchaudio", "tensorflow", "tflite_runtime", "jax",
    "nvidia", "cupy",
    # openwakeword only needs these for *training* custom verifiers (stubbed in jarvice.models)
    "scipy", "sklearn", "joblib", "threadpoolctl",
    # dev / test / notebook / GUI toolkits
    "pytest", "_pytest", "pluggy", "IPython", "jupyter", "notebook", "matplotlib", "pandas",
    "tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "wx",
    # optional backends never used by Jarvice
    "redis",
]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "jarvice_entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Drop CUDA/cuDNN DLLs (ctranslate2 ships a cudnn64_9.dll stub; CPU base.en never loads it), any
# openwakeword package models (Lite loads models\\openwakeword explicitly) and personal files.
_DROP = re.compile(
    r"(cudnn|cublas|cufft|curand|cusparse|cusolver|nvrtc|nvidia|[\\/]torch[\\/]"
    r"|openwakeword[\\/]resources[\\/]models"
    r"|user_config\.yaml|spotify_token|music\.db|reminders\.db|config\.yaml\.bak|STATUS\.md|main\.py\.bak)",
    re.IGNORECASE,
)


def _keep(entry):
    dest, src = entry[0], entry[1]
    return not (_DROP.search(dest or "") or _DROP.search(str(src or "")))


a.binaries = [b for b in a.binaries if _keep(b)]
a.datas = [d for d in a.datas if _keep(d)]

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Jarvice",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

# Phase 7: JarviceTray.exe = tiny windowless stdlib launcher for "Jarvice.exe --background" (CREATE_NO_WINDOW).
# A second full EXE would embed another ~18 MB copy of the Python archive; this stub keeps growth to ~1-2 MB.
a_tray = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "jarvice_tray_stub.py")],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Third-party + clearly unused stdlib only: PyInstaller's own runtime hooks need zipfile/pathlib/urllib.
    excludes=excludes + ["jarvice", "numpy", "PIL", "yaml", "psutil", "sounddevice", "unittest", "pydoc",
                         "asyncio", "sqlite3"],
    noarchive=False,
    optimize=0,
)
pyz_tray = PYZ(a_tray.pure)  # noqa: F821

exe_tray = EXE(  # noqa: F821
    pyz_tray,
    a_tray.scripts,
    [],
    exclude_binaries=True,
    name="JarviceTray",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(  # noqa: F821
    exe,
    exe_tray,
    a.binaries,
    a.datas,
    [b for b in a_tray.binaries if _keep(b)],
    [d for d in a_tray.datas if _keep(d)],
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Jarvice",
)
