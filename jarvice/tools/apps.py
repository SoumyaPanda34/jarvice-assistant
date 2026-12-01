"""App indexing, normal-shell launching, graceful psutil closing, and app-choice memory."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import logging
import os
import platform
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil
from rapidfuzz import fuzz

from jarvice.brain.context import PendingInteraction
from jarvice.brain.registry import ToolRegistry, ToolResult, ToolSpec
from jarvice.config import AppsConfig
from jarvice.logger import log_unmatched

logger = logging.getLogger("jarvice.apps")

_VAGUE_APP_NAMES = {
    "",
    "app",
    "an app",
    "any app",
    "some app",
    "application",
    "an application",
    "any application",
    "something",
    "anything",
    "it",
    "that",
    "this",
    "one",
    "program",
    "software",
}

_BUILTIN_PROTECTED_STEMS = {
    "explorer",
    "winlogon",
    "csrss",
    "lsass",
    "services",
    "smss",
    "wininit",
    "dwm",
    "svchost",
    "system",
    "idle",
    "msmpeng",
    "nissrv",
    "securityhealthservice",
    "avguard",
    "avgui",
    "avastui",
    "bdagent",
    "ekrn",
    "mcshield",
    "mbam",
    "python",
    "pythonw",
    "jarvice",
}

_PROCESS_ALIASES: dict[str, tuple[str, ...]] = {
    "calculator": ("calculatorapp", "calculator", "win32calc"),
    "chrome": ("chrome",),
    "google chrome": ("chrome",),
    "edge": ("msedge",),
    "microsoft edge": ("msedge",),
    "word": ("winword",),
    "excel": ("excel",),
    "powerpoint": ("powerpnt",),
    "vs code": ("code",),
    "vscode": ("code",),
    "visual studio code": ("code",),
    "spotify": ("spotify",),
    "whatsapp": ("whatsapp",),
    "notepad": ("notepad",),
}

_SKIP_SHORTCUT_KEYWORDS = (
    "reset preferences",
    "uninstall",
    "readme",
    "release notes",
    "documentation",
    "website",
    "help",
    "license",
    "cache files",
    "manual",
)
_WM_CLOSE = 0x0010


_GENERIC_APP_FILLERS = {
    "chat",
    "message",
    "messages",
    "dm",
    "the",
    "of",
    "a",
    "an",
    "my",
    "app",
    "application",
    "to",
    "for",
    "from",
    "with",
}


def extract_app_after_preposition(query: str, entries: list[AppEntry]) -> AppEntry | None:
    """If query names an installed app after on/in/with/using ('open the chat on WhatsApp of Kaku'), return it."""
    norm_q = _norm_app_key(query)
    matches = list(re.finditer(r"\b(?:on|in|with|using)\s+([a-z0-9\s]+)$", norm_q))
    if not matches:
        return None
    tail = matches[-1].group(1).strip()
    # Strip trailing qualifier like "of kaku" / "to mom" / "for work"
    tail = re.split(r"\s+(?:of|to|for|with|about|from)\b", tail, maxsplit=1)[0].strip()
    words = [w for w in tail.split() if w not in _GENERIC_APP_FILLERS]
    candidate = " ".join(words).strip()
    if not candidate:
        return None
    best_score = 0.0
    best_entry: AppEntry | None = None
    for entry in entries:
        if is_junk_shortcut_name(entry.name):
            continue
        e_norm = _norm_app_key(entry.name)
        if not e_norm:
            continue
        if candidate == e_norm or candidate in e_norm.split():
            return entry
        sim = float(fuzz.ratio(candidate, e_norm))
        if sim >= 82.0 and sim > best_score:
            best_score = sim
            best_entry = entry
    return best_entry


def is_junk_shortcut_name(name: str) -> bool:
    """Return True if a Start menu entry is documentation, uninstaller, or reset junk."""
    low = name.lower()
    return any(skip in low for skip in _SKIP_SHORTCUT_KEYWORDS)


@dataclass(slots=True)
class AppEntry:
    """Represents one indexed Windows application (.lnk shortcut or UWP AppID)."""

    name: str
    kind: str  # "lnk" | "uwp"
    target: str
    exe_hint: str = ""


def _norm_app_key(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())


def _resolve_lnk_exe_hint(lnk_path: Path) -> str:
    """Best-effort lookup of target executable stem for a Start Menu .lnk shortcut."""
    try:
        import win32com.client

        shell = win32com.client.Dispatch("WScript.Shell")
        shortcut = shell.CreateShortcut(str(lnk_path))
        target_path = str(getattr(shortcut, "Targetpath", "") or "").strip()
        if target_path:
            return Path(target_path).stem.lower()
    except Exception:
        pass
    return lnk_path.stem.lower()


def scan_start_menu_shortcuts() -> list[AppEntry]:
    """Scan common and user Start Menu folders for application .lnk shortcuts."""
    roots = [
        Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    entries: list[AppEntry] = []
    for root in roots:
        if not root.exists():
            continue
        for lnk in root.rglob("*.lnk"):
            stem = lnk.stem.strip()
            if not stem or is_junk_shortcut_name(stem):
                continue
            entries.append(
                AppEntry(
                    name=stem,
                    kind="lnk",
                    target=str(lnk),
                    exe_hint=_resolve_lnk_exe_hint(lnk),
                )
            )
    return entries


def scan_uwp_start_apps() -> list[AppEntry]:
    """Query Microsoft Store / Start apps via PowerShell Get-StartApps with UTF-8 output."""
    entries, _error = scan_uwp_start_apps_checked()
    return entries


def scan_uwp_start_apps_checked(run_fn=subprocess.run) -> tuple[list[AppEntry], str | None]:
    """Like scan_uwp_start_apps but also returns why Get-StartApps failed/was blocked (None on success)."""
    ps_cmd = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-StartApps | ConvertTo-Json -Compress"
    try:
        res = run_fn(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
        )
    except Exception as exc:
        logger.warning("Get-StartApps failed: %s", exc)
        return [], f"{type(exc).__name__}: {exc}"

    if res.returncode != 0:
        err = (getattr(res, "stderr", "") or "").strip().splitlines()
        return [], f"exit code {res.returncode}" + (f" ({err[0][:120]})" if err else "")
    if not res.stdout or not res.stdout.strip():
        return [], "no output"

    try:
        raw = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        logger.warning("Get-StartApps JSON parse failed: %s", exc)
        return [], f"unreadable output ({exc})"

    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return [], "unexpected output"

    entries: list[AppEntry] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        app_id = str(item.get("AppID") or "").strip()
        if not name or not app_id:
            continue
        if is_junk_shortcut_name(name):
            continue
        # Infer simple exe hint from alias or last token before AppID suffix
        hint = _norm_app_key(name).replace(" ", "")
        if app_id.lower().endswith(".exe"):
            hint = Path(app_id).stem.lower()
        entries.append(AppEntry(name=name, kind="uwp", target=app_id, exe_hint=hint))
    return entries, None


INDEX_FORMAT_VERSION = 2
INDEX_MAX_MISSING_RATIO = 0.30


def current_machine_name() -> str:
    """Windows computer name, used to detect an app_index.json copied from another PC."""
    return (os.environ.get("COMPUTERNAME") or platform.node() or "").strip().upper()


def launch_via_user_shell(entry: AppEntry) -> None:
    """Launch an app through explorer.exe so it never inherits elevated admin privileges."""
    if entry.kind == "uwp":
        target = f"shell:AppsFolder\\{entry.target}"
    else:
        target = str(Path(entry.target))
    subprocess.Popen(["explorer.exe", target], shell=False)


def _send_wm_close_to_pids(pids: set[int]) -> int:
    """Post WM_CLOSE to all visible top-level windows belonging to pids. Returns count sent."""
    if not pids:
        return 0
    user32 = ctypes.windll.user32
    sent = 0

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        nonlocal sent
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) in pids:
            user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0)
            sent += 1
        return True

    cb = enum_proc_type(_callback)
    user32.EnumWindows(cb, 0)
    return sent


class AppManager:
    """Manages installed app indexing, safe launching, graceful closing, and app-choice memory."""

    def __init__(
        self,
        data_dir: Path,
        logs_dir: Path | None = None,
        apps_cfg: AppsConfig | None = None,
        launch_fn=launch_via_user_shell,
        close_windows_fn=_send_wm_close_to_pids,
        lnk_scan_fn=None,
        uwp_scan_fn=None,
        machine_name_fn=None,
        print_fn=print,
    ) -> None:
        self._lnk_scan_fn = lnk_scan_fn or scan_start_menu_shortcuts
        self._uwp_scan_fn = uwp_scan_fn or scan_uwp_start_apps_checked
        self._machine_name_fn = machine_name_fn or current_machine_name
        self._print_fn = print_fn
        self._uwp_fallback_reported = False
        self.last_index_rejection = ""
        self.data_dir = Path(data_dir)
        self.logs_dir = Path(logs_dir) if logs_dir is not None else self.data_dir.parent / "logs"
        self.apps_cfg = apps_cfg or AppsConfig()
        self.index_path = self.data_dir / "app_index.json"
        self.choices_path = self.data_dir / "app_choices.json"
        self._launch_fn = launch_fn
        self._close_windows_fn = close_windows_fn
        self._lock = threading.Lock()
        self._apps: list[AppEntry] = []

    @property
    def apps(self) -> list[AppEntry]:
        with self._lock:
            return list(self._apps)

    def set_apps(self, entries: list[AppEntry]) -> None:
        """Replace in-memory app list (useful for tests or manual seeding)."""
        with self._lock:
            self._apps = list(entries)

    def _protected_stems(self) -> set[str]:
        stems = set(_BUILTIN_PROTECTED_STEMS)
        for item in self.apps_cfg.protected_processes:
            clean = Path(item).stem.lower().strip()
            if clean:
                stems.add(clean)
        return stems

    def _protected_pids(self) -> set[int]:
        pids = {os.getpid()}
        try:
            cur = psutil.Process(os.getpid())
            for parent in cur.parents():
                pids.add(parent.pid)
        except Exception:
            pass
        return pids

    def is_protected_name(self, name_or_proc: str) -> bool:
        """Return True if target matches any protected OS, antivirus, or Python/Jarvice process."""
        stem = Path(name_or_proc).stem.lower().strip()
        norm = _norm_app_key(stem)
        protected = self._protected_stems()
        if stem in protected or norm in protected:
            return True
        if any(norm == p or stem.startswith(p) and len(stem) <= len(p) + 4 for p in ("explorer", "winlogon", "csrss")):
            return True
        return False

    def _validate_cached(self, raw: Any, entries: list[AppEntry]) -> str:
        """Return a rejection reason ('' when valid) for an index copied/aged from another setup."""
        if isinstance(raw, dict):
            saved_machine = str(raw.get("machine") or "").strip().upper()
            current = self._machine_name_fn()
            if saved_machine and current and saved_machine != current:
                return f"machine name changed ({saved_machine} -> {current})"
        lnk_entries = [e for e in entries if e.kind == "lnk"]
        if lnk_entries:
            missing = sum(1 for e in lnk_entries if not Path(e.target).exists())
            ratio = missing / len(lnk_entries)
            if ratio > INDEX_MAX_MISSING_RATIO:
                return f"{missing}/{len(lnk_entries)} shortcut targets missing ({ratio:.0%} > 30%)"
        return ""

    def load_cached_index(self) -> list[AppEntry]:
        """Load cached app entries from data/app_index.json; reject stale/foreign indexes (rebuilt later)."""
        self.last_index_rejection = ""
        if not self.index_path.exists():
            return []
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            items = raw.get("entries", []) if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                items = []
            entries = [
                AppEntry(**{k: item[k] for k in ("name", "kind", "target", "exe_hint") if k in item})
                for item in items
                if isinstance(item, dict) and "name" in item and not is_junk_shortcut_name(str(item["name"]))
            ]
        except Exception as exc:
            logger.warning("Failed to read cached app index: %s", exc)
            self.last_index_rejection = f"unreadable ({type(exc).__name__})"
            return []

        reason = self._validate_cached(raw, entries)
        if reason:
            self.last_index_rejection = reason
            logger.info("Ignoring cached app index (%s); rebuilding.", reason)
            return []
        with self._lock:
            self._apps = entries
        return entries

    def refresh_index(self) -> list[AppEntry]:
        """Rebuild the Start Menu + Get-StartApps index and persist to data/app_index.json."""
        lnk_entries = self._lnk_scan_fn()
        uwp_result = self._uwp_scan_fn()
        if isinstance(uwp_result, tuple):
            uwp_entries, uwp_error = uwp_result
        else:
            uwp_entries, uwp_error = list(uwp_result or []), None
        if uwp_error and not self._uwp_fallback_reported:
            self._uwp_fallback_reported = True
            msg = (
                f"[apps] PowerShell Get-StartApps is unavailable ({uwp_error}); "
                "using Start Menu shortcuts only (Store apps may be missing)."
            )
            logger.warning(msg)
            try:
                self._print_fn(msg)
            except Exception:
                pass

        by_key: dict[str, AppEntry] = {}
        # Prefer .lnk shortcuts when both .lnk and Get-StartApps have the same display name.
        for entry in lnk_entries + uwp_entries:
            key = _norm_app_key(entry.name)
            if not key:
                continue
            if key not in by_key:
                by_key[key] = entry

        merged = sorted(by_key.values(), key=lambda e: e.name.lower())
        with self._lock:
            self._apps = merged

        payload = {
            "version": INDEX_FORMAT_VERSION,
            "machine": self._machine_name_fn(),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "entries": [asdict(e) for e in merged],
        }
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not save app index to %s: %s", self.index_path, exc)
        return merged

    def refresh_index_async(self) -> None:
        """Load cached index immediately and refresh full index in a background daemon thread."""
        self.load_cached_index()
        threading.Thread(target=self.refresh_index, name="JarviceAppIndexThread", daemon=True).start()

    def _ensure_index(self) -> list[AppEntry]:
        with self._lock:
            if self._apps:
                return list(self._apps)
        cached = self.load_cached_index()
        if cached:
            return cached
        return self.refresh_index()

    def _load_choices(self) -> dict[str, dict[str, int]]:
        if not self.choices_path.exists():
            return {}
        try:
            raw = json.loads(self.choices_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save_choices(self, data: dict[str, dict[str, int]]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.choices_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _record_choice(self, query_key: str, app_name: str) -> None:
        data = self._load_choices()
        bucket = data.setdefault(query_key, {})
        bucket[app_name] = int(bucket.get(app_name, 0)) + 1
        self._save_choices(data)

    def _lookup_preferred_choice(self, query_key: str, candidate_names: list[str]) -> str | None:
        """Return remembered app if user picked among these candidates >=3 times with >=80% share."""
        data = self._load_choices()
        bucket = data.get(query_key)
        if not isinstance(bucket, dict) or not bucket:
            return None
        total = sum(int(v) for v in bucket.values() if isinstance(v, (int, float)))
        if total < 3:
            return None
        best_app, best_count = max(bucket.items(), key=lambda kv: kv[1])
        if (best_count / total) >= 0.80 and best_app in candidate_names:
            return best_app
        return None

    def forget_app_choices(self) -> ToolResult:
        """Clear remembered disambiguation choices in data/app_choices.json."""
        if self.choices_path.exists():
            self.choices_path.unlink()
        return ToolResult(reply="App choice memory cleared, boss!")

    def _score_candidates(self, query: str, entries: list[AppEntry]) -> list[tuple[float, AppEntry]]:
        prep_hit = extract_app_after_preposition(query, entries)
        if prep_hit is not None:
            return [(100.0, prep_hit)]

        q_norm = _norm_app_key(query)
        q_tokens = [w for w in q_norm.split() if w not in _GENERIC_APP_FILLERS]
        q_clean = " ".join(q_tokens) if q_tokens else q_norm
        scored: list[tuple[float, AppEntry]] = []
        for entry in entries:
            if is_junk_shortcut_name(entry.name):
                continue
            e_norm = _norm_app_key(entry.name)
            if not e_norm:
                continue
            if q_clean == e_norm or q_norm == e_norm:
                scored.append((100.0, entry))
                continue
            ratio = float(fuzz.WRatio(q_clean, e_norm))
            tokens = e_norm.split()
            if q_clean in tokens:
                ratio = max(ratio, 90.0)
            elif e_norm.startswith(q_clean + " ") or (" " + q_clean) in e_norm:
                ratio = max(ratio, 86.0)
            if ratio >= 68.0:
                scored.append((ratio, entry))
        scored.sort(key=lambda item: (-item[0], len(item[1].name), item[1].name.lower()))
        return scored

    def has_app_match(self, query: str) -> bool:
        """Return True when query non-blockingly matches a known app in loaded/cached index."""
        clean = (query or "").strip()
        if not clean or _norm_app_key(clean) in _VAGUE_APP_NAMES:
            return False
        entries = list(self.apps)
        if not entries:
            entries = self.load_cached_index()
        if not entries:
            return False
        scored = self._score_candidates(clean, entries)
        return bool(scored and scored[0][0] >= 75.0)

    def open_app(self, name: str | None = None, query_key: str | None = None) -> ToolResult:
        """Open an installed Windows app by fuzzy name, asking when vague or ambiguous."""
        clean = (name or "").strip()
        q_norm = _norm_app_key(clean)
        if q_norm in _VAGUE_APP_NAMES:
            return ToolResult(
                reply="Which app, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="open_app",
                    missing_param="name",
                    partial_args={},
                ),
            )

        entries = self._ensure_index()
        scored = self._score_candidates(clean, entries)
        if not scored:
            log_unmatched(f"open_app:{clean}", logs_dir=self.logs_dir)
            return ToolResult(reply=f"I couldn't find an app called {clean}, boss!", success=False)

        top_score, top_entry = scored[0]
        if (
            _norm_app_key(top_entry.name) == "whatsapp"
            and (
                re.search(r"\b(?:chat|message|messages|dm|text|call)\b", q_norm)
                or re.search(r"\bwhatsapp\s+(?:of|to|for|with)\s+\S+", q_norm)
            )
        ):
            log_unmatched(f"whatsapp_chat:{clean}", logs_dir=self.logs_dir)
            return ToolResult(
                reply="I can open WhatsApp, but I can't open a specific chat yet, boss.",
                success=False,
                keep_boss=True,
                is_unsupported=True,
            )
        # Exact match wins outright
        if top_score >= 99.5:
            if query_key:
                self._record_choice(query_key, top_entry.name)
            self._launch_fn(top_entry)
            return ToolResult(reply=f"Opening {top_entry.name}, boss!", data={"app": top_entry.name})

        # Check for close competing candidates -> disambiguate (unless app_choices.json has >=3 & >=80%)
        close = [entry for score, entry in scored[:4] if (top_score - score) <= 10.0 and score >= 72.0]
        if len(close) >= 2:
            option_names = [e.name for e in close]
            mem_key = query_key or q_norm
            if not query_key:
                remembered = self._lookup_preferred_choice(mem_key, option_names)
                if remembered is not None:
                    chosen = next(e for e in close if e.name == remembered)
                    self._launch_fn(chosen)
                    return ToolResult(reply=f"Opening {chosen.name}, boss!", data={"app": chosen.name})

            listed = ", ".join(option_names[:-1]) + f", or {option_names[-1]}"
            return ToolResult(
                reply=f"I found {listed}. Which one, boss?",
                followup=PendingInteraction(
                    kind="disambiguate",
                    tool_name="open_app",
                    missing_param="name",
                    partial_args={},
                    metadata={"options": option_names, "query_key": mem_key},
                ),
            )

        if query_key:
            self._record_choice(query_key, top_entry.name)
        self._launch_fn(top_entry)
        return ToolResult(reply=f"Opening {top_entry.name}, boss!", data={"app": top_entry.name})

    def _find_running_process_groups(self, query: str) -> dict[str, list[psutil.Process]]:
        """Group running processes by executable stem matching query or alias."""
        q_norm = _norm_app_key(query)
        alias_stems = set(_PROCESS_ALIASES.get(q_norm, ()))
        for entry in self.apps:
            if fuzz.WRatio(q_norm, _norm_app_key(entry.name)) >= 82.0 and entry.exe_hint:
                alias_stems.add(entry.exe_hint.lower())

        groups: dict[str, list[psutil.Process]] = {}
        protected_pids = self._protected_pids()

        for proc in psutil.process_iter(["pid", "name"]):
            try:
                pid = int(proc.info["pid"])
                pname = str(proc.info.get("name") or "")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if not pname or pid in protected_pids:
                continue

            stem = Path(pname).stem.lower()
            stem_norm = _norm_app_key(stem)
            matched = False
            if stem == q_norm or stem_norm == q_norm or stem in alias_stems:
                matched = True
            elif len(q_norm) >= 3 and (q_norm in stem_norm or fuzz.WRatio(q_norm, stem_norm) >= 82.0):
                matched = True

            if matched:
                groups.setdefault(stem, []).append(proc)

        return groups

    def close_app(
        self,
        name: str | None = None,
        force: bool = False,
        confirmed: bool = False,
    ) -> ToolResult:
        """Close a running app gracefully via WM_CLOSE first; force-kill only when explicitly confirmed."""
        clean = (name or "").strip()
        q_norm = _norm_app_key(clean)
        if q_norm in _VAGUE_APP_NAMES:
            return ToolResult(
                reply="Which app, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="close_app",
                    missing_param="name",
                    partial_args={"force": force},
                ),
            )

        if self.is_protected_name(clean):
            return ToolResult(
                reply=f"I can't close {clean} because it's a protected system process, boss.",
                success=False,
            )

        groups = self._find_running_process_groups(clean)
        if not groups:
            return ToolResult(reply=f"I couldn't find {clean} running, boss.", success=False)

        # Remove any protected groups before acting
        safe_groups = {k: v for k, v in groups.items() if not self.is_protected_name(k)}
        if not safe_groups:
            return ToolResult(
                reply=f"I can't close {clean} because it's a protected system process, boss.",
                success=False,
            )

        if len(safe_groups) >= 2:
            # Prefer exact stem match if one matches exactly
            exact = [k for k in safe_groups if k == q_norm or _norm_app_key(k) == q_norm]
            if len(exact) == 1:
                chosen_key = exact[0]
            else:
                options = sorted(safe_groups.keys())[:4]
                listed = ", ".join(options[:-1]) + f", or {options[-1]}"
                return ToolResult(
                    reply=f"I found {listed} running. Which one, boss?",
                    followup=PendingInteraction(
                        kind="disambiguate",
                        tool_name="close_app",
                        missing_param="name",
                        partial_args={"force": force},
                        metadata={"options": options},
                    ),
                )
        else:
            chosen_key = next(iter(safe_groups))

        procs = safe_groups[chosen_key]
        display_name = clean if _norm_app_key(clean) == chosen_key else chosen_key.title()

        if force and not confirmed:
            return ToolResult(
                reply=f"Force close {display_name}, boss? Unsaved work may be lost. Say yes to confirm",
                followup=PendingInteraction(
                    kind="confirm",
                    tool_name="close_app",
                    partial_args={"name": display_name, "force": True},
                    expires_at=time.monotonic() + 10.0,
                ),
                keep_boss=True,
            )

        pids = {p.pid for p in procs}
        if not force:
            self._close_windows_fn(pids)
            _, alive = psutil.wait_procs(procs, timeout=1.5)
            if not alive:
                return ToolResult(reply=f"Closed {display_name}, boss!", data={"app": display_name, "forced": False})
            return ToolResult(
                reply=f"I asked {display_name} to close, boss. Check if it's prompting you to save.",
                data={"app": display_name, "forced": False, "still_running": len(alive)},
            )

        # Confirmed explicit force-close
        for proc in procs:
            try:
                proc.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        psutil.wait_procs(procs, timeout=1.5)
        return ToolResult(reply=f"Force closed {display_name}, boss!", data={"app": display_name, "forced": True})


def register_app_tools(registry: ToolRegistry, manager: AppManager) -> None:
    """Register Phase 3 app management tools onto the whitelisted registry."""
    registry.register(
        ToolSpec(
            name="open_app",
            description="Launch an installed Windows application via normal user shell.",
            handler=manager.open_app,
            param_types={"name": str, "query_key": str},
        )
    )
    registry.register(
        ToolSpec(
            name="close_app",
            description="Close a running application gracefully (or force close when explicitly confirmed).",
            handler=manager.close_app,
            param_types={"name": str, "force": bool, "confirmed": bool},
        )
    )
    registry.register(
        ToolSpec(
            name="forget_app_choices",
            description="Clear remembered app disambiguation preferences.",
            handler=manager.forget_app_choices,
        )
    )
