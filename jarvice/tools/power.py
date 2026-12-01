"""Windows power controls (shutdown, restart, sleep, lock) with strict confirmation & dry-run."""

from __future__ import annotations

import ctypes
import subprocess
import time
from typing import Callable

from jarvice.brain.context import PendingInteraction
from jarvice.brain.registry import ToolRegistry, ToolResult, ToolSpec
from jarvice.config import PowerConfig


class PowerManager:
    """Executes Windows power commands safely with dry_run support and shutdown/restart confirmation."""

    def __init__(
        self,
        cfg: PowerConfig,
        run_cmd_fn: Callable[..., object] = subprocess.run,
        lock_fn: Callable[[], object] | None = None,
        sleep_fn: Callable[[int, int, int], object] | None = None,
    ) -> None:
        self.cfg = cfg
        self._run_cmd = run_cmd_fn
        self._lock_fn = lock_fn or (lambda: ctypes.windll.user32.LockWorkStation())
        self._sleep_fn = sleep_fn or (lambda a, b, c: ctypes.windll.powrprof.SetSuspendState(a, b, c))

    def execute(self, action: str, confirmed: bool = False) -> ToolResult:
        """Perform or dry-run lock/sleep/shutdown/restart; always confirm shutdown/restart first."""
        act = action.strip().lower()
        if act not in {"shutdown", "restart", "sleep", "lock"}:
            return ToolResult(reply=f"Unknown power action {action}, boss.", success=False)

        if act in {"shutdown", "restart", "sleep"} and not confirmed:
            verb = {
                "shutdown": "Shut down",
                "restart": "Restart",
                "sleep": "Put the laptop to sleep",
            }[act]
            return ToolResult(
                reply=f"{verb} the laptop, boss? Say yes to confirm" if act != "sleep" else "Put the laptop to sleep, boss? Say yes to confirm",
                followup=PendingInteraction(
                    kind="confirm",
                    tool_name="power_action",
                    partial_args={"action": act},
                    expires_at=time.monotonic() + self.cfg.confirm_timeout_s,
                    max_reasks=0,
                ),
                keep_boss=True,
            )

        if self.cfg.dry_run:
            dry_phrases = {
                "shutdown": "Dry run: I would shut down the laptop, boss.",
                "restart": "Dry run: I would restart the laptop, boss.",
                "sleep": "Dry run: I would put the laptop to sleep, boss.",
                "lock": "Dry run: I would lock the laptop, boss.",
            }
            return ToolResult(reply=dry_phrases[act], data={"action": act, "dry_run": True})

        if act == "shutdown":
            self._run_cmd(["shutdown", "/s", "/t", "5"], check=True)
            return ToolResult(reply="Shutting down the laptop now, boss.", data={"action": act, "dry_run": False})

        if act == "restart":
            self._run_cmd(["shutdown", "/r", "/t", "5"], check=True)
            return ToolResult(reply="Restarting the laptop now, boss.", data={"action": act, "dry_run": False})

        if act == "lock":
            self._lock_fn()
            return ToolResult(reply="Laptop locked, boss.", data={"action": act, "dry_run": False})

        # sleep
        self._sleep_fn(0, 1, 0)
        return ToolResult(reply="Putting the laptop to sleep, boss.", data={"action": act, "dry_run": False})


def register_power_tools(registry: ToolRegistry, manager: PowerManager) -> None:
    """Register Phase 3 power control tool onto the whitelisted registry."""
    registry.register(
        ToolSpec(
            name="power_action",
            description="Lock, sleep, restart, or shut down Windows (shutdown/restart always require confirmation).",
            handler=manager.execute,
            param_types={"action": str, "confirmed": bool},
            required=("action",),
            destructive=True,
        )
    )
