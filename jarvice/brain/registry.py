"""Whitelisted tool registry with strict argument validation and audit logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from jarvice.brain.context import PendingInteraction
from jarvice.logger import log_action


class ToolPermissionError(PermissionError):
    """Raised when an unknown or non-whitelisted tool call is attempted."""


@dataclass(slots=True)
class ToolResult:
    """Standardized return object from any Jarvice tool function."""

    reply: str
    success: bool = True
    data: dict[str, Any] = field(default_factory=dict)
    followup: PendingInteraction | None = None
    is_reask: bool = False
    is_unmatched: bool = False
    is_unsupported: bool = False
    keep_boss: bool = False
    end_conversation: bool = False
    should_exit: bool = False


@dataclass(slots=True)
class ToolSpec:
    """Declarative specification for a whitelisted Jarvice tool."""

    name: str
    description: str
    handler: Callable[..., ToolResult]
    param_types: dict[str, type | tuple[type, ...]] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    destructive: bool = False


class ToolRegistry:
    """Enforces that only registered, validated tool functions can be executed."""

    def __init__(self, logs_dir: Path | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.logs_dir = logs_dir

    def register(self, spec: ToolSpec) -> None:
        """Register a whitelisted tool function."""
        self._tools[spec.name] = spec

    def is_registered(self, name: str) -> bool:
        """Check whether a tool name exists in the whitelist."""
        return name in self._tools

    def list_specs(self) -> list[ToolSpec]:
        """Return all registered tool specifications."""
        return list(self._tools.values())

    def validate_args(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        """Validate tool existence, required arguments, unknown keys, and value types."""
        spec = self._tools.get(name)
        if spec is None:
            log_action(f"blocked:{name}", f"args={args}", success=False, logs_dir=self.logs_dir)
            raise ToolPermissionError(f"Tool '{name}' is not in the Jarvice whitelist.")

        provided = dict(args or {})
        for req in spec.required:
            val = provided.get(req)
            if val is None or (isinstance(val, str) and not val.strip()):
                raise ValueError(f"Missing required argument '{req}' for tool '{name}'.")

        validated: dict[str, Any] = {}
        for key, val in provided.items():
            if key not in spec.param_types:
                raise ValueError(f"Unexpected argument '{key}' for tool '{name}'.")
            expected_type = spec.param_types[key]
            if val is not None and not isinstance(val, expected_type):
                raise ValueError(
                    f"Invalid type for '{key}' on tool '{name}': expected {expected_type}, got {type(val).__name__}."
                )
            validated[key] = val.strip() if isinstance(val, str) else val

        return validated

    def execute(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        """Validate and run a whitelisted tool, writing an audit entry to logs/actions.log."""
        validated = self.validate_args(name, args)
        spec = self._tools[name]
        try:
            result = spec.handler(**validated)
        except Exception as exc:
            log_action(
                f"tool:{name}",
                f"args={validated} error={type(exc).__name__}: {exc}",
                success=False,
                logs_dir=self.logs_dir,
            )
            return ToolResult(
                reply=f"I hit a snag running {name.replace('_', ' ')}, boss: {exc}",
                success=False,
            )

        log_action(
            f"tool:{name}",
            f"args={validated} reply='{result.reply}'",
            success=result.success,
            logs_dir=self.logs_dir,
        )
        return result
