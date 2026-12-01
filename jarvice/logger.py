"""Logging utilities for runtime diagnostics and action audit trails.

Log files live in the active logs_dir (see jarvice.paths). If that folder cannot be written,
Jarvice says so once and keeps running with console-only logging.
"""

from __future__ import annotations

import copy
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

from jarvice.paths import get_active_paths

_ACTIVE_LOGS_DIR: Path | None = None
_FILE_LOGGING_ENABLED: bool = True
_WRITE_FAILURE_REPORTED: bool = False


def set_logs_dir(logs_dir: Path | None, file_logging: bool = True) -> None:
    """Set the default logs folder used when callers pass logs_dir=None."""
    global _ACTIVE_LOGS_DIR, _FILE_LOGGING_ENABLED
    _ACTIVE_LOGS_DIR = Path(logs_dir) if logs_dir is not None else None
    _FILE_LOGGING_ENABLED = bool(file_logging)


def _target_dir(logs_dir: Path | None) -> Path:
    if logs_dir is not None:
        return Path(logs_dir)
    if _ACTIVE_LOGS_DIR is not None:
        return _ACTIVE_LOGS_DIR
    return get_active_paths().logs_dir


def _report_write_failure(path: Path, exc: Exception) -> None:
    global _WRITE_FAILURE_REPORTED
    if _WRITE_FAILURE_REPORTED:
        return
    _WRITE_FAILURE_REPORTED = True
    print(f"[logs] Cannot write {path} ({type(exc).__name__}: {exc}); continuing with console-only logging.")


def _append_line(logs_dir: Path | None, filename: str, text: str) -> Path:
    target_dir = _target_dir(logs_dir)
    target = target_dir / filename
    if logs_dir is None and not _FILE_LOGGING_ENABLED:
        return target
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as exc:
        _report_write_failure(target, exc)
    return target


class _ConsoleNoTracebackFormatter(logging.Formatter):
    """Keep console logs single-line by hiding tracebacks unless console handler level is DEBUG."""

    def __init__(self, fmt: str, datefmt: str | None = None, *, handler: logging.Handler | None = None) -> None:
        super().__init__(fmt, datefmt=datefmt)
        self._handler = handler

    def format(self, record: logging.LogRecord) -> str:
        if (
            self._handler is not None
            and self._handler.level > logging.DEBUG
            and (record.exc_info or record.exc_text or record.stack_info)
        ):
            rec_copy = copy.copy(record)
            rec_copy.exc_info = None
            rec_copy.exc_text = None
            rec_copy.stack_info = None
            return super().format(rec_copy)
        return super().format(record)

    def formatException(self, ei: object) -> str:
        if self._handler is not None and self._handler.level <= logging.DEBUG:
            return super().formatException(ei)  # type: ignore[arg-type]
        return ""

    def formatStack(self, stack_info: str) -> str:
        if self._handler is not None and self._handler.level <= logging.DEBUG:
            return super().formatStack(stack_info)
        return ""


def setup_logging(
    logs_dir: Path | None = None,
    level: int = logging.INFO,
    file_logging: bool = True,
) -> logging.Logger:
    """Configure console + rotating file logging under <logs_dir>/jarvice.log (console-only on failure)."""
    logger = logging.getLogger("jarvice")
    if logger.handlers:
        return logger

    logger.setLevel(min(level, logging.DEBUG))
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    file_formatter = logging.Formatter(fmt, datefmt=datefmt)

    if file_logging:
        target_dir = _target_dir(logs_dir)
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                target_dir / "jarvice.log",
                maxBytes=1_000_000,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setLevel(min(level, logging.DEBUG))
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
        except OSError as exc:
            _report_write_failure(target_dir / "jarvice.log", exc)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(_ConsoleNoTracebackFormatter(fmt, datefmt=datefmt, handler=stream_handler))
    logger.addHandler(stream_handler)
    return logger


def log_action(
    action: str,
    detail: str = "",
    success: bool = True,
    logs_dir: Path | None = None,
) -> Path:
    """Append an auditable line to <logs_dir>/actions.log and return the log file path."""
    timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    status = "OK" if success else "FAIL"
    clean_detail = detail.replace("\n", " ").strip()
    return _append_line(logs_dir, "actions.log", f"{timestamp} | {status} | {action} | {clean_detail}\n")


def log_unmatched(transcript: str, logs_dir: Path | None = None) -> Path:
    """Append an unmatched user transcript with timestamp to <logs_dir>/unmatched.log."""
    timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    clean = " ".join(transcript.replace("\n", " ").split())
    return _append_line(logs_dir, "unmatched.log", f"{timestamp} | {clean}\n")


def log_wake_candidate(
    score: float,
    gain: float,
    verified: bool,
    *,
    method: str = "",
    transcript: str = "",
    latency_s: float = 0.0,
    logs_dir: Path | None = None,
) -> Path:
    """Append every wake-word candidate event (score, gain, verified yes/no) to wake_candidates.log."""
    timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    ver_label = "yes" if verified else "no"
    clean_text = " ".join(transcript.replace("\n", " ").split())
    line = (
        f"{timestamp} | score={score:.3f} | gain={gain:.2f}x | verified={ver_label} "
        f"| method={method or '-'} | latency={latency_s:.3f}s | text={clean_text!r}\n"
    )
    return _append_line(logs_dir, "wake_candidates.log", line)


def log_wake_test(report_text: str, logs_dir: Path | None = None) -> Path:
    """Append a complete --wake-test diagnostic report to wake_tests.log."""
    timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    block = f"\n=== wake-test @ {timestamp} ===\n{report_text.rstrip()}\n"
    return _append_line(logs_dir, "wake_tests.log", block)
