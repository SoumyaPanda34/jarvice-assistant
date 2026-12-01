"""Move personal values out of the shippable config.yaml into <data_dir>/user_config.yaml (Phase 4.5).

The migration is idempotent: once config.yaml only holds neutral defaults, running it again changes
nothing. config.yaml is backed up once to config.yaml.bak before its first rewrite, and comments in
config.yaml are preserved (only the affected value lines are rewritten).
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from jarvice.config import deep_merge, read_yaml_mapping

# (key path, neutral shippable value). Values in config.yaml that differ are personal.
NEUTRAL_VALUES: tuple[tuple[tuple[str, ...], Any], ...] = (
    (("assistant", "user_title"), "boss"),
    (("audio", "input_device"), None),
    (("audio", "output_device"), None),
    (("music_provider_order",), ["spotify_uri", "youtube"]),
    (("music_spotify_client_id",), ""),
    (("music_aliases",), {}),
    (("artist_aliases",), {}),
    (("screenshot_dir",), None),
    (("song_stt_enabled",), False),
)

# Song-STT settings travel together: when any differs from neutral, all present keys are copied to
# user_config.yaml (so the personal GPU setup is complete there). Only song_stt_enabled is reset in
# config.yaml; the other values stay as harmless shippable defaults.
SONG_STT_GROUP: tuple[str, ...] = (
    "song_stt_enabled",
    "song_stt_model",
    "song_stt_device",
    "song_stt_compute_type",
    "song_stt_idle_unload_s",
    "song_stt_preload_at_startup",
    "song_stt_timeout_s",
)

_MISSING = object()

USER_CONFIG_HEADER = (
    "# Jarvice personal settings (deep-merged over config.yaml at startup).\n"
    "# Lives in the writable data folder; never shipped. Delete it (or run --reset-user-data) to go back to defaults.\n"
)


@dataclass(slots=True)
class MigrationResult:
    changed: bool
    moved: dict[str, Any] = field(default_factory=dict)
    backup_path: Path | None = None
    user_config_path: Path | None = None
    message: str = ""


def _get(raw: dict[str, Any], key_path: tuple[str, ...]) -> Any:
    cur: Any = raw
    for key in key_path:
        if not isinstance(cur, dict) or key not in cur:
            return _MISSING
        cur = cur[key]
    return cur


def _set(target: dict[str, Any], key_path: tuple[str, ...], value: Any) -> None:
    cur = target
    for key in key_path[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    cur[key_path[-1]] = value


def _is_neutral(value: Any, neutral: Any) -> bool:
    if value is _MISSING:
        return True
    if isinstance(neutral, dict):
        return isinstance(value, dict) and not value
    if neutral is None:
        return value is None or (isinstance(value, str) and not value.strip())
    if isinstance(neutral, str):
        return isinstance(value, str) and value.strip() == neutral
    return value == neutral


def find_personal_values(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a nested user_config fragment with every personal value found in a config mapping."""
    personal: dict[str, Any] = {}
    for key_path, neutral in NEUTRAL_VALUES:
        value = _get(raw, key_path)
        if not _is_neutral(value, neutral):
            _set(personal, key_path, value)

    neutral_song = dict(NEUTRAL_VALUES)[("song_stt_enabled",)]
    if not _is_neutral(_get(raw, ("song_stt_enabled",)), neutral_song):
        for key in SONG_STT_GROUP:
            value = _get(raw, (key,))
            if value is not _MISSING:
                personal[key] = value
    return personal


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict) and not value:
        return "{}"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return yaml.safe_dump(value, default_flow_style=True).strip()


def _split_comment(rest: str) -> tuple[str, str]:
    """Split ' value   # comment' into (value, '   # comment') ignoring '#' inside quotes."""
    in_single = in_double = False
    for idx, ch in enumerate(rest):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (idx == 0 or rest[idx - 1] in " \t"):
            value = rest[:idx].rstrip()
            return value, rest[len(value):]
    return rest.rstrip(), ""


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _block_end(lines: list[str], start: int, parent_indent: int) -> int:
    """Index after the block belonging to the key on line `start` (more-indented or '- ' lines)."""
    end = start + 1
    last_content = start
    while end < len(lines):
        line = lines[end]
        stripped = line.strip()
        if not stripped:
            end += 1
            continue
        if _indent_of(line) > parent_indent or (
            _indent_of(line) == parent_indent and stripped.startswith("- ")
        ):
            last_content = end
            end += 1
            continue
        break
    return last_content + 1


def _render_value_lines(key: str, indent: int, value: Any, comment: str) -> list[str]:
    pad = " " * indent
    if isinstance(value, list):
        out = [f"{pad}{key}:{comment}"]
        out.extend(f"{pad}  - {_format_scalar(item)}" for item in value)
        return out
    return [f"{pad}{key}: {_format_scalar(value)}{comment}"]


def _find_key_line(lines: list[str], key: str, indent: int, start: int = 0, stop: int | None = None) -> int | None:
    stop = len(lines) if stop is None else stop
    prefix = " " * indent + key + ":"
    for idx in range(start, stop):
        line = lines[idx]
        if line.startswith(prefix) and _indent_of(line) == indent:
            after = line[len(prefix):]
            if after == "" or after[0] in " \t#":
                return idx
    return None


def set_yaml_value_in_text(text: str, key_path: tuple[str, ...], value: Any) -> str:
    """Rewrite one (up to 2-level) key's value in YAML text, preserving other lines and comments."""
    lines = text.splitlines()
    if len(key_path) == 1:
        key = key_path[0]
        idx = _find_key_line(lines, key, 0)
        if idx is None:
            if lines and lines[-1].strip():
                lines.append("")
            lines.extend(_render_value_lines(key, 0, value, ""))
            return "\n".join(lines) + "\n"
        _, comment = _split_comment(lines[idx][len(key) + 1:])
        end = _block_end(lines, idx, 0)
        lines[idx:end] = _render_value_lines(key, 0, value, comment)
        return "\n".join(lines) + "\n"

    section, key = key_path[0], key_path[1]
    sec_idx = _find_key_line(lines, section, 0)
    if sec_idx is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(f"{section}:")
        lines.extend(_render_value_lines(key, 2, value, ""))
        return "\n".join(lines) + "\n"
    sec_end = _block_end(lines, sec_idx, 0)
    child_indent = 2
    for j in range(sec_idx + 1, sec_end):
        if lines[j].strip() and not lines[j].strip().startswith("#"):
            child_indent = _indent_of(lines[j])
            break
    idx = _find_key_line(lines, key, child_indent, sec_idx + 1, sec_end)
    if idx is None:
        lines[sec_end:sec_end] = _render_value_lines(key, child_indent, value, "")
        return "\n".join(lines) + "\n"
    _, comment = _split_comment(lines[idx][child_indent + len(key) + 1:])
    end = _block_end(lines, idx, child_indent)
    lines[idx:end] = _render_value_lines(key, child_indent, value, comment)
    return "\n".join(lines) + "\n"


def neutralize_config_text(text: str) -> str:
    """Return config.yaml text with every personal value reset to its neutral default."""
    raw = yaml.safe_load(text) or {}
    out = text
    for key_path, neutral in NEUTRAL_VALUES:
        value = _get(raw, key_path)
        if value is _MISSING or not _is_neutral(value, neutral):
            out = set_yaml_value_in_text(out, key_path, neutral)
    return out


def _detect_newline(path: Path) -> str:
    """Keep an existing file's line endings (LF unless the file already uses CRLF)."""
    try:
        return "\r\n" if b"\r\n" in path.read_bytes() else "\n"
    except OSError:
        return "\n"


def _atomic_write(path: Path, text: str, newline: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline=newline) as handle:
        handle.write(text)
    os.replace(tmp, path)


def migrate_personal_config(config_path: Path, user_config_path: Path) -> MigrationResult:
    """Move personal values from config.yaml into user_config.yaml, then neutralize config.yaml.

    - Backs up config.yaml to config.yaml.bak once (an existing .bak is never overwritten).
    - Values coming from config.yaml win over the same keys already in user_config.yaml.
    - Writes user_config.yaml first, so an interrupted run can simply be repeated.
    """
    config_path = Path(config_path)
    user_config_path = Path(user_config_path)
    if not config_path.exists():
        return MigrationResult(False, message=f"No config.yaml at {config_path}; nothing to migrate.")

    text = config_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        return MigrationResult(False, message=f"{config_path} is not a YAML mapping; nothing migrated.")

    personal = find_personal_values(raw)
    if not personal:
        return MigrationResult(
            False,
            user_config_path=user_config_path,
            message="config.yaml already holds only neutral defaults; nothing to migrate.",
        )

    new_text = neutralize_config_text(text)
    check = yaml.safe_load(new_text) or {}
    if find_personal_values(check):
        raise RuntimeError("Neutralizing config.yaml left personal values behind; aborting without changes.")

    backup = config_path.with_name(config_path.name + ".bak")
    if not backup.exists():
        shutil.copy2(config_path, backup)

    existing_user = read_yaml_mapping(user_config_path, label="user config")
    merged_user = deep_merge(existing_user, personal)
    user_text = USER_CONFIG_HEADER + yaml.safe_dump(merged_user, sort_keys=False, allow_unicode=True)
    _atomic_write(user_config_path, user_text, _detect_newline(user_config_path))
    _atomic_write(config_path, new_text, _detect_newline(config_path))

    return MigrationResult(
        True,
        moved=personal,
        backup_path=backup,
        user_config_path=user_config_path,
        message=f"Moved {len(personal)} personal setting(s) to {user_config_path}; backup at {backup}.",
    )
