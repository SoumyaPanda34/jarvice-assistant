"""--reset-user-data: delete personal state under data_dir (CLI only, requires typing YES).

Deletes: spotify_token, music.db, app_index.json, app_choices.json, user_config.yaml, reminders.db
(+ SQLite sidecar files), recorded samples (wake_samples, bench_samples*) and the logs folder contents.
Never touches models, config.yaml, or anything outside data_dir / logs_dir.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable

from jarvice.paths import AppPaths

RESET_FILES: tuple[str, ...] = (
    "spotify_token",
    "music.db",
    "app_index.json",
    "app_choices.json",
    "user_config.yaml",
    "reminders.db",
    "learning.db",
    "ducking_state.json",
)
_SQLITE_SIDECARS: tuple[str, ...] = ("-wal", "-shm", "-journal")
RESET_SAMPLE_GLOBS: tuple[str, ...] = ("wake_samples", "bench_samples*")
CONFIRM_WORD = "YES"


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _protected_roots(paths: AppPaths) -> list[Path]:
    return [paths.models_dir, paths.default_config_path]


def plan_reset(paths: AppPaths) -> list[Path]:
    """Return the existing files/folders that --reset-user-data would delete."""
    data = paths.data_dir
    targets: list[Path] = []
    for name in RESET_FILES:
        base = data / name
        if base.exists():
            targets.append(base)
        if name.endswith(".db"):
            for suffix in _SQLITE_SIDECARS:
                side = data / f"{name}{suffix}"
                if side.exists():
                    targets.append(side)
    for pattern in RESET_SAMPLE_GLOBS:
        targets.extend(sorted(p for p in data.glob(pattern) if p.is_dir()))
    if paths.logs_dir.is_dir():
        targets.extend(sorted(paths.logs_dir.iterdir()))

    safe: list[Path] = []
    allowed_roots = [paths.data_dir, paths.logs_dir]
    for t in targets:
        if not any(_is_within(t, root) for root in allowed_roots):
            continue
        if any(_is_within(t, prot) or _is_within(prot, t) for prot in _protected_roots(paths)):
            continue
        if t not in safe:
            safe.append(t)
    return safe


def _delete(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def run_reset_user_data(
    paths: AppPaths,
    input_fn: Callable[[str], str] | None = None,
    print_fn: Callable[[str], None] = print,
    before_delete: Callable[[AppPaths], None] | None = None,
) -> int:
    """Interactive reset. Returns 0 when deleted (or nothing to delete), 1 when cancelled/failed."""
    targets = plan_reset(paths)
    print_fn(f"Jarvice user data folder: {paths.data_dir}")
    if not targets:
        print_fn("Nothing to reset; no personal data found.")
        return 0
    print_fn("This permanently deletes (models and config.yaml are kept):")
    for t in targets:
        print_fn(f"  - {t}{os.sep if t.is_dir() else ''}")
    try:
        answer = (input_fn or input)(f"Type {CONFIRM_WORD} to delete these files: ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if (answer or "").strip() != CONFIRM_WORD:
        print_fn("Cancelled; nothing was deleted.")
        return 1

    if before_delete is not None:
        try:
            before_delete(paths)
        except Exception as exc:
            print_fn(f"(pre-reset step skipped: {type(exc).__name__}: {exc})")

    failed: list[str] = []
    for t in targets:
        try:
            _delete(t)
        except FileNotFoundError:
            continue  # already gone (e.g. the ducker restore removed ducking_state.json) == deleted
        except OSError as exc:
            failed.append(f"{t} ({type(exc).__name__}: {exc})")
    deleted = len(targets) - len(failed)
    print_fn(f"Deleted {deleted} item(s).")
    if failed:
        print_fn("Could not delete (close Jarvice/Spotify login windows and retry):")
        for f in failed:
            print_fn(f"  - {f}")
        return 1
    return 0

