"""Thread-safe bridge between the tray/game-mode threads and the voice loop (main thread).

Other threads only ``submit()`` commands; the voice loop drains and applies them between turns, so pause/game mode
never interrupts a turn. ``submit()`` also sets the current wake-wait stop event, so an idle wait returns at once.
Also hosts the strict "pause listening" / "resume listening" voice tools (never reachable from the LLM path).
"""

from __future__ import annotations

import queue
import threading
from typing import Any

from jarvice.brain.registry import ToolResult, ToolSpec, ToolRegistry


class ListeningControl:
    def __init__(self, hotkey_label: str = "Ctrl+Alt+J") -> None:
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._wait_stop: threading.Event | None = None
        self.quit_requested = threading.Event()
        self.loop_done = threading.Event()
        self.turn_active = False
        self.user_paused = False  # applied state, maintained by the voice loop
        self.game_active = False
        self.hotkey_label = hotkey_label

    # ---- any thread
    def submit(self, cmd: str, **payload: Any) -> None:
        if cmd == "quit":
            self.quit_requested.set()
        self._queue.put((cmd, payload))
        with self._lock:
            ev = self._wait_stop
        if ev is not None:
            ev.set()

    # ---- voice loop
    def new_wait_event(self) -> threading.Event:
        """Fresh stop event for the next wake wait (pre-set when commands are already queued)."""
        ev = threading.Event()
        with self._lock:
            self._wait_stop = ev
        if not self._queue.empty() or self.quit_requested.is_set():
            ev.set()
        return ev

    def drain(self) -> list[tuple[str, dict[str, Any]]]:
        out: list[tuple[str, dict[str, Any]]] = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except queue.Empty:
                return out

    # ---- voice tools (run on the main thread inside a turn; applied when the turn ends)
    def pause_listening(self) -> ToolResult:
        if self.user_paused:
            return ToolResult(reply=f"Listening is already paused. Press {self.hotkey_label} and say resume listening when you need me.")
        self.submit("pause")
        return ToolResult(
            reply=f"Okay, I've paused listening. Press {self.hotkey_label} and say resume listening, or use the tray icon.",
            end_conversation=True,
        )

    def resume_listening(self) -> ToolResult:
        if not self.user_paused:
            return ToolResult(reply="I'm already listening.")
        self.submit("resume")
        return ToolResult(reply="Listening again.", end_conversation=True)


def hotkey_label(raw: str) -> str:
    parts = [p.strip() for p in (raw or "ctrl+alt+j").split("+") if p.strip()]
    return "+".join(p.upper() if len(p) == 1 else p.capitalize() for p in parts) or "Ctrl+Alt+J"


def register_listening_tools(registry: ToolRegistry, control: ListeningControl) -> None:
    registry.register(ToolSpec(name="pause_listening", description="Pause wake-word listening.", handler=control.pause_listening))
    registry.register(ToolSpec(name="resume_listening", description="Resume wake-word listening.", handler=control.resume_listening))
