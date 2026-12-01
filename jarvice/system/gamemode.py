"""Game mode detection: a cheap poller that reports enter/exit events (debounced) to the voice loop.

Detection = the foreground process exe is in ``hibernate.games``, or (``hibernate.auto_fullscreen``) Windows reports
``QUNS_RUNNING_D3D_FULL_SCREEN``. Presentation mode / "busy" do not count. The detector never *applies* anything:
the voice loop applies pause/resume between turns, so game mode can never start in the middle of a turn.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)

QUNS_RUNNING_D3D_FULL_SCREEN = 3
DEBOUNCE_POLLS = 2


@dataclass(slots=True)
class GameModeEvent:
    kind: str  # "enter" | "exit"
    exe: str = ""
    duration_s: float = 0.0


class ForegroundProcess:
    """Foreground window -> lower-case process exe name (cached per PID; psutil only on PID change)."""

    def __init__(self) -> None:
        self._last_pid = -1
        self._last_name = ""
        self._user32 = None
        if sys.platform == "win32":
            try:
                u = ctypes.WinDLL("user32", use_last_error=True)
                u.GetForegroundWindow.argtypes = []
                u.GetForegroundWindow.restype = wintypes.HWND
                u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
                u.GetWindowThreadProcessId.restype = wintypes.DWORD
                self._user32 = u
            except Exception:
                self._user32 = None

    def __call__(self) -> str:
        if self._user32 is None:
            return ""
        try:
            hwnd = self._user32.GetForegroundWindow()
            if not hwnd:
                return ""
            pid = wintypes.DWORD(0)
            self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if int(pid.value) == self._last_pid:
                return self._last_name
            import psutil  # noqa: PLC0415

            name = (psutil.Process(int(pid.value)).name() or "").lower()
            self._last_pid, self._last_name = int(pid.value), name
            return name
        except Exception:
            return ""


def _default_notification_state() -> int:
    from jarvice.ui.overlay import query_user_notification_state  # noqa: PLC0415

    return query_user_notification_state()


class GameModeDetector:
    """Pure, clock-injected state machine. ``poll()`` returns an event when game mode should enter/exit."""

    def __init__(
        self,
        games: list[str] | tuple[str, ...],
        *,
        enabled_fn: Callable[[], bool] = lambda: True,
        auto_fullscreen: bool = True,
        foreground_fn: Callable[[], str] | None = None,
        notification_state_fn: Callable[[], int] = _default_notification_state,
        turn_active_fn: Callable[[], bool] = lambda: False,
        clock_fn: Callable[[], float] = time.monotonic,
        debounce_polls: int = DEBOUNCE_POLLS,
    ) -> None:
        self.games = {str(g).strip().lower() for g in games if str(g).strip()}
        self._enabled_fn = enabled_fn
        self.auto_fullscreen = auto_fullscreen
        self._foreground_fn = foreground_fn if foreground_fn is not None else ForegroundProcess()
        self._notification_state_fn = notification_state_fn
        self._turn_active_fn = turn_active_fn
        self._clock = clock_fn
        self._debounce = max(1, int(debounce_polls))
        self.active = False
        self.exe = ""
        self._entered_at = 0.0
        self._hits = 0
        self._misses = 0

    def condition(self) -> tuple[bool, str]:
        """(game-like foreground?, exe label)."""
        exe = ""
        try:
            exe = (self._foreground_fn() or "").lower()
        except Exception:
            exe = ""
        if exe and exe in self.games:
            return True, exe
        if self.auto_fullscreen:
            try:
                state = int(self._notification_state_fn())
            except Exception:
                state = 0
            if state == QUNS_RUNNING_D3D_FULL_SCREEN:
                return True, exe or "fullscreen app"
        return False, exe

    def poll(self) -> GameModeEvent | None:
        enabled = bool(self._enabled_fn())
        if not enabled:
            self._hits = 0
            if self.active:
                return self._exit()
            return None
        cond, exe = self.condition()
        if not self.active:
            self._hits = self._hits + 1 if cond else 0
            if self._hits >= self._debounce and not self._turn_active_fn():
                self.active = True
                self.exe = exe
                self._entered_at = self._clock()
                self._misses = 0
                return GameModeEvent("enter", exe=exe)
            return None
        self._misses = 0 if cond else self._misses + 1
        if self._misses >= self._debounce:
            return self._exit()
        return None

    def _exit(self) -> GameModeEvent:
        dur = max(0.0, self._clock() - self._entered_at)
        exe = self.exe
        self.active = False
        self.exe = ""
        self._hits = 0
        self._misses = 0
        return GameModeEvent("exit", exe=exe, duration_s=dur)


class GameModeMonitor:
    """Daemon thread (``jarvice-gamemode``) polling a detector every ``poll_interval_s``."""

    def __init__(
        self,
        detector: GameModeDetector,
        on_event: Callable[[GameModeEvent], None],
        poll_interval_s: float = 2.0,
    ) -> None:
        self.detector = detector
        self._on_event = on_event
        self._interval = max(0.2, float(poll_interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="jarvice-gamemode", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                evt = self.detector.poll()
            except Exception:
                logger.exception("gamemode | poll failed")
                continue
            if evt is not None:
                try:
                    self._on_event(evt)
                except Exception:
                    logger.exception("gamemode | event handler failed")

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout_s)
        self._thread = None
