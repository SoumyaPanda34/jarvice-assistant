"""Build Jarvice Lite (CPU-only, console --onedir) into dist\\Jarvice and verify it.

Steps:
  1. Check bundled models exist (scripts\\fetch_models.py) - base.en, openwakeword x3, silero_vad.
  2. Run PyInstaller on packaging\\jarvice_lite.spec inside .venv-lite (never the dev .venv).
  3. Place neutral config.yaml + models next to Jarvice.exe (<app_dir>\\config.yaml, <app_dir>\\models).
  4. Record the exact build environment in packaging\\lite-freeze.txt.
  5. Print total size + top 10 largest files and folders.
  6. Privacy/bloat scan: fail if personal files, the developer's home path, "boss!", or any
     nvidia/cublas/cudnn binary ended up inside dist\\Jarvice.
  7. Only after the scan passes: dist\\Jarvice-Lite-v<version>-win64.zip (+ its own name scan) and
     dist\\SHA256SUMS.txt. With --installer and ISCC.exe present: Inno Setup per-user installer too.

Usage:
  .\\.venv-lite\\Scripts\\python.exe scripts\\build_lite.py [--skip-build] [--smoke] [--installer] [--no-zip]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "packaging" / "jarvice_lite.spec"
DIST = ROOT / "dist"
BUILD = ROOT / "build"
APP = DIST / "Jarvice"
VENV_LITE_PY = ROOT / ".venv-lite" / "Scripts" / "python.exe"
README_SRC = ROOT / "packaging" / "README_LITE.txt"
ISS = ROOT / "packaging" / "jarvice_lite.iss"
INSTALLED_MARKER = "jarvice_installed.marker"  # only the installer writes it; never in the portable folder/ZIP


def app_version() -> str:
    text = (ROOT / "jarvice" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else "0.0.0"


def zip_path(version: str) -> Path:
    return DIST / f"Jarvice-Lite-v{version}-win64.zip"

REQUIRED_MODELS = (
    Path("faster-whisper-base.en") / "model.bin",
    Path("faster-whisper-base.en") / "config.json",
    Path("faster-whisper-base.en") / "tokenizer.json",
    Path("faster-whisper-base.en") / "vocabulary.txt",
    Path("openwakeword") / "hey_jarvis_v0.1.onnx",
    Path("openwakeword") / "melspectrogram.onnx",
    Path("openwakeword") / "embedding_model.onnx",
    Path("silero_vad") / "silero_vad_v6.onnx",
)
MODEL_DIRS = ("faster-whisper-base.en", "openwakeword", "silero_vad")  # never large-v3-turbo / small

FORBIDDEN_NAMES = {
    "user_config.yaml", "spotify_token", "music.db", "reminders.db", "learning.db", "ducking_state.json",
    "app_index.json", "app_choices.json", "config.yaml.bak", "status.md", "main.py.bak",
    "wake_verifier.pkl",
}
FORBIDDEN_TOP_DIRS = {"data", "logs", "user_data"}
FORBIDDEN_NAMES_PORTABLE = FORBIDDEN_NAMES | {INSTALLED_MARKER}
FORBIDDEN_BINARY_MARKERS = ("nvidia", "cublas", "cudnn", "cufft", "curand", "cusparse", "nvrtc")


def _mb(n: int) -> float:
    return n / (1024 * 1024)


def check_models(models_dir: Path) -> list[str]:
    return [str(models_dir / rel) for rel in REQUIRED_MODELS if not (models_dir / rel).is_file()]


LOCK_FILE = ROOT / ".build_lite.lock"  # one build at a time: a second build cleaning dist\ breaks the first one


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def acquire_build_lock(lock_file: Path = LOCK_FILE) -> str | None:
    """Create the lock atomically. Returns None on success, or a message naming the build that holds it.

    A lock left by a crashed build (its PID no longer running) is reclaimed automatically.
    """
    for _attempt in range(2):
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner = int((lock_file.read_text(encoding="utf-8").split() or ["0"])[0])
            except (OSError, ValueError):
                owner = 0
            if owner and owner != os.getpid() and _pid_alive(owner):
                return f"another build_lite.py is running (pid {owner}); wait for it to finish (nothing was changed)"
            lock_file.unlink(missing_ok=True)  # stale lock from a crashed/killed build
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()}\n")
        return None
    return "could not create the build lock"


def release_build_lock(lock_file: Path = LOCK_FILE) -> None:
    try:
        owner = int((lock_file.read_text(encoding="utf-8").split() or ["0"])[0])
    except (OSError, ValueError):
        return
    if owner == os.getpid():
        lock_file.unlink(missing_ok=True)


def running_dist_processes() -> list[str]:
    """Jarvice.exe processes started from dist\\Jarvice (their open files make PyInstaller's clean fail midway)."""
    try:
        import psutil
    except ImportError:
        return []
    app = str(APP.resolve()).lower()
    found = []
    for p in psutil.process_iter(["pid", "exe", "name"]):
        try:
            exe = (p.info.get("exe") or "").lower()
            if exe.startswith(app):
                found.append(f"pid {p.info['pid']} {p.info.get('name')}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def run_pyinstaller() -> None:
    if not VENV_LITE_PY.is_file():
        sys.exit(f"Missing {VENV_LITE_PY}. Create it: py -3.12 -m venv .venv-lite && "
                 r".\.venv-lite\Scripts\python.exe -m pip install -r requirements-build.txt")
    cmd = [str(VENV_LITE_PY), "-m", "PyInstaller", str(SPEC), "--noconfirm", "--clean",
           "--distpath", str(DIST), "--workpath", str(BUILD)]
    print("[build] " + " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        sys.exit(f"PyInstaller failed with exit code {res.returncode}")


def place_runtime_files(models_src: Path) -> None:
    shutil.copy2(ROOT / "config.yaml", APP / "config.yaml")
    dst_models = APP / "models"
    if dst_models.exists():
        shutil.rmtree(dst_models)
    for name in MODEL_DIRS:
        shutil.copytree(models_src / name, dst_models / name, ignore=shutil.ignore_patterns(".cache", "*.part", "*.tmp"))
    readme = README_SRC.read_text(encoding="utf-8").replace("{version}", app_version())
    (APP / "README_LITE.txt").write_text(readme, encoding="utf-8", newline="\r\n")  # CRLF for Notepad
    print(f"[build] placed config.yaml, README_LITE.txt and models ({', '.join(MODEL_DIRS)}) next to Jarvice.exe")


def record_freeze() -> None:
    out = subprocess.run([str(VENV_LITE_PY), "-m", "pip", "freeze", "--all"], capture_output=True, text=True)
    lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
    (ROOT / "packaging" / "lite-freeze.txt").write_text(
        "# Exact .venv-lite environment used for the last Jarvice Lite build (scripts\\build_lite.py)\n"
        + "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def size_report(app: Path) -> int:
    files = [p for p in app.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    dir_sizes: dict[Path, int] = {}
    for p in files:
        size = p.stat().st_size
        for parent in p.relative_to(app).parents:
            if str(parent) != ".":
                dir_sizes[parent] = dir_sizes.get(parent, 0) + size
    print(f"\n[size] dist\\Jarvice total: {_mb(total):.1f} MB in {len(files)} files")
    print("[size] top 10 largest files:")
    for p in sorted(files, key=lambda x: x.stat().st_size, reverse=True)[:10]:
        print(f"  {_mb(p.stat().st_size):8.1f} MB  {p.relative_to(app)}")
    print("[size] top 10 largest folders:")
    for d, size in sorted(dir_sizes.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        print(f"  {_mb(size):8.1f} MB  {d}\\")
    return total


def _content_markers() -> list[bytes]:
    markers = {"boss!", str(Path.home())}
    out: list[bytes] = []
    for m in markers:
        if m:
            out.append(m.encode("utf-8"))
            out.append(m.encode("utf-16-le"))
    return out


def privacy_scan(app: Path) -> list[str]:
    problems: list[str] = []
    for top in FORBIDDEN_TOP_DIRS:
        if (app / top).exists():
            problems.append(f"personal folder present: {top}\\")
    markers = _content_markers()
    longest = max(len(m) for m in markers)
    for p in app.rglob("*"):
        rel = str(p.relative_to(app))
        low = p.name.lower()
        if low in FORBIDDEN_NAMES_PORTABLE:
            problems.append(f"personal file: {rel}")
        if "boss!" in rel.lower():
            problems.append(f"personal path name: {rel}")
        if p.is_file() and any(m in low for m in FORBIDDEN_BINARY_MARKERS):
            problems.append(f"GPU/CUDA binary: {rel}")
        if p.is_file():
            with open(p, "rb") as fh:
                tail = b""
                while True:
                    chunk = fh.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    window = tail + chunk
                    hit = next((m for m in markers if m in window), None)
                    if hit is not None:
                        problems.append(f"personal string {hit.decode('utf-8', 'replace')[:40]!r} inside {rel}")
                        break
                    tail = window[-longest:]
    return problems


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_zip(app: Path, dest: Path) -> int:
    """Zip dist\\Jarvice as a top-level "Jarvice" folder (deflate). Returns the archive size."""
    tmp = dest.with_suffix(".zip.tmp")
    tmp.unlink(missing_ok=True)
    files = sorted(p for p in app.rglob("*") if p.is_file())
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, arcname=str(Path("Jarvice") / p.relative_to(app)))
    os.replace(tmp, dest)
    return dest.stat().st_size


def scan_zip(dest: Path) -> list[str]:
    """Second line of defence: names inside the archive (file contents were scanned on disk already)."""
    problems: list[str] = []
    with zipfile.ZipFile(dest) as zf:
        bad = zf.testzip()
        if bad:
            problems.append(f"corrupt member: {bad}")
        for name in zf.namelist():
            parts = [x.lower() for x in Path(name).parts]
            if len(parts) > 1 and parts[1] in FORBIDDEN_TOP_DIRS:
                problems.append(f"personal folder in zip: {name}")
            if parts and parts[-1] in FORBIDDEN_NAMES_PORTABLE:
                problems.append(f"personal/installer file in zip: {name}")
            if "boss!" in name.lower():
                problems.append(f"personal path name in zip: {name}")
            if parts and any(m in parts[-1] for m in FORBIDDEN_BINARY_MARKERS):
                problems.append(f"GPU/CUDA binary in zip: {name}")
    return problems


def find_iscc() -> Path | None:
    for name in ("ISCC.exe", "iscc"):
        found = shutil.which(name)
        if found:
            return Path(found)
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
    ]
    return next((c for c in candidates if c.is_file()), None)


def build_installer(version: str) -> Path | None:
    iscc = find_iscc()
    if iscc is None:
        print(f"[installer] ISCC.exe (Inno Setup 6) not found - script is ready at {ISS.relative_to(ROOT)}; "
              "install Inno Setup 6 and re-run with --installer to compile it.")
        return None
    cmd = [str(iscc), f"/DAppVersion={version}", f"/DSourceDir={APP}", f"/DOutputDir={DIST}", str(ISS)]
    print("[installer] " + " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ISS.parent))
    out = DIST / f"Jarvice-Lite-Setup-v{version}.exe"
    if res.returncode != 0 or not out.is_file():
        print(f"[installer] FAILED (exit {res.returncode})")
        return None
    print(f"[installer] {out.name}: {_mb(out.stat().st_size):.1f} MB")
    return out


def write_sums(artifacts: list[Path]) -> Path:
    sums = DIST / "SHA256SUMS.txt"
    lines = [f"{_sha256(a)} *{a.name}" for a in artifacts]
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(f"[sha256] {ln}")
    return sums


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build and verify Jarvice Lite (dist\\Jarvice)")
    ap.add_argument("--skip-build", action="store_true", help="Only re-place files, report and scan an existing build")
    ap.add_argument("--smoke", action="store_true", help="Run scripts\\smoke_lite.py against the build afterwards")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--no-zip", action="store_true", help="Skip the portable ZIP + SHA256SUMS.txt")
    ap.add_argument("--installer", action="store_true", help="Also compile packaging\\jarvice_lite.iss if ISCC.exe is installed")
    args = ap.parse_args(argv)
    lock_problem = acquire_build_lock()
    if lock_problem:
        print(f"[build] {lock_problem}")
        return 4
    try:
        return _build(args)
    finally:
        release_build_lock()


def _build(args: argparse.Namespace) -> int:
    version = app_version()
    busy = running_dist_processes()
    if busy:
        print("[build] dist\\Jarvice is in use - close these Jarvice windows first (nothing was changed):")
        for b in busy:
            print(f"  - {b}")
        return 3
    # Never leave stale artifacts that a failed scan could appear to "bless".
    for old in (zip_path(version), DIST / "SHA256SUMS.txt"):
        old.unlink(missing_ok=True)

    missing = check_models(args.models_dir)
    if missing:
        print("[build] Missing bundled models - run scripts\\fetch_models.py first:")
        for m in missing:
            print(f"  - {m}")
        return 1

    if not args.skip_build:
        run_pyinstaller()
    if not (APP / "Jarvice.exe").is_file():
        print(f"[build] {APP / 'Jarvice.exe'} not found")
        return 1
    stray = APP / "user_data"
    if stray.exists():  # left by a previous smoke run; never ship it
        shutil.rmtree(stray)
    (APP / INSTALLED_MARKER).unlink(missing_ok=True)
    place_runtime_files(args.models_dir)
    record_freeze()
    size_report(APP)

    problems = privacy_scan(APP)
    if problems:
        print("\n[scan] FAILED privacy/bloat scan:")
        for p in problems:
            print(f"  - {p}")
        return 2
    print("\n[scan] privacy/bloat scan: OK (no personal files, home path, 'boss!', or CUDA DLLs)")

    artifacts: list[Path] = []
    if not args.no_zip:
        dest = zip_path(version)
        print(f"[zip] writing {dest.name} ...")
        size = make_zip(APP, dest)
        zip_problems = scan_zip(dest)
        if zip_problems:
            dest.unlink(missing_ok=True)
            print("[zip] FAILED archive scan (archive deleted):")
            for p in zip_problems:
                print(f"  - {p}")
            return 2
        print(f"[zip] {dest.name}: {_mb(size):.1f} MB (archive scan OK)")
        artifacts.append(dest)
    if args.installer:
        inst = build_installer(version)
        if inst is not None:
            artifacts.append(inst)
    elif find_iscc() is None:
        print(f"[installer] not built: ISCC.exe not installed (script ready: {ISS.relative_to(ROOT)}; "
              "install Inno Setup 6 and use --installer)")
    else:
        print("[installer] ISCC.exe found; add --installer to compile the per-user setup")
    if artifacts:
        write_sums(artifacts)

    if args.smoke:
        return subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke_lite.py")], cwd=str(ROOT)).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
