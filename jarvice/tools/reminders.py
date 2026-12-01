"""Phase 4 persistent alarms, timers, and reminders using SQLite (data_dir) and APScheduler."""

from __future__ import annotations

import logging
import re
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sounddevice as sd
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.date import DateTrigger

from jarvice.brain.context import PendingInteraction
from jarvice.brain.registry import ToolRegistry, ToolResult, ToolSpec

logger = logging.getLogger("jarvice.tools.reminders")

_RING_MAX_SECONDS = 60.0
_CONFIRM_TIMEOUT_S = 10.0

_NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "forty five": 45,
    "fifty": 50,
    "sixty": 60,
}


@dataclass(slots=True)
class ReminderEntry:
    id: int
    kind: str  # "alarm" | "timer" | "reminder"
    label: str
    trigger_ts: float
    status: str  # "pending" | "fired" | "missed" | "cancelled" | "dismissed"
    created_ts: float


def format_clock_time(dt: datetime) -> str:
    """Format local time cleanly for speech (e.g. '6:00 AM')."""
    return dt.strftime("%I:%M %p").lstrip("0")


def _parse_int_or_word(token: str) -> int | None:
    clean = token.strip().lower().replace("-", " ")
    if clean.isdigit():
        return int(clean)
    return _NUMBER_WORDS.get(clean)


def parse_reminder_time(raw: str, *, now: datetime | None = None) -> tuple[datetime | None, str]:
    """Parse '6 AM', '6:30', 'in 10 minutes', 'in an hour', 'tomorrow at 7', 'at 5 pm'."""
    ref = now or datetime.now()
    txt = " ".join((raw or "").strip(" .,!?").lower().split())
    if not txt:
        return None, ""

    # 1. Relative duration ("in 10 minutes", "for an hour", "5 minutes")
    rel_m = re.match(
        r"^(?:in|for|after)?\s*"
        r"(?:(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty(?:\s+five)?|fifty|sixty)\s*"
        r"(hours?|hrs?|hr|minutes?|mins?|min|seconds?|secs?|sec))\b"
        r"(?:\s*(?:and)?\s*(\d+|a|an|one|two|three|four|five|ten|fifteen|twenty|thirty|forty|fifty)\s*"
        r"(minutes?|mins?|min|seconds?|secs?|sec))?$",
        txt,
    )
    if rel_m:
        val1 = _parse_int_or_word(rel_m.group(1) or "")
        unit1 = (rel_m.group(2) or "").lower()
        if val1 is not None and val1 > 0:
            delta_s = 0
            if unit1.startswith(("hour", "hr")):
                delta_s += val1 * 3600
            elif unit1.startswith("min"):
                delta_s += val1 * 60
            else:
                delta_s += val1
            if rel_m.group(3) and rel_m.group(4):
                val2 = _parse_int_or_word(rel_m.group(3)) or 0
                unit2 = rel_m.group(4).lower()
                delta_s += val2 * 60 if unit2.startswith("min") else val2
            target = ref + timedelta(seconds=delta_s)
            return target, format_clock_time(target)

    # 2. Clock time ("6 AM", "6:30", "tomorrow at 7", "at 5 pm", "18:30")
    tomorrow = "tomorrow" in txt
    cleaned = re.sub(r"\b(?:today|tomorrow|at|for)\b", " ", txt)
    cleaned = " ".join(cleaned.split())
    clk_m = re.match(r"^(\d{1,2})(?::(\d{2}))?(?:\s*(am|pm|a\.m\.|p\.m\.))?$", cleaned)
    if not clk_m:
        return None, ""

    hour = int(clk_m.group(1))
    minute = int(clk_m.group(2) or 0)
    ampm = (clk_m.group(3) or "").replace(".", "").lower()
    if minute < 0 or minute > 59:
        return None, ""

    if ampm:
        if hour < 1 or hour > 12:
            return None, ""
        if ampm == "am":
            hour24 = 0 if hour == 12 else hour
        else:
            hour24 = 12 if hour == 12 else hour + 12
        cand = ref.replace(hour=hour24, minute=minute, second=0, microsecond=0)
        if tomorrow:
            cand += timedelta(days=1)
        elif cand <= ref:
            cand += timedelta(days=1)
        return cand, format_clock_time(cand)

    # No explicit AM/PM
    if hour > 23:
        return None, ""
    if hour > 12 or hour == 0:
        cand = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if tomorrow or cand <= ref:
            cand += timedelta(days=1)
        return cand, format_clock_time(cand)

    # 1..12 without am/pm: pick next future occurrence (AM vs PM) unless tomorrow specified
    c_am = ref.replace(hour=(0 if hour == 12 else hour), minute=minute, second=0, microsecond=0)
    c_pm = ref.replace(hour=(12 if hour == 12 else hour + 12), minute=minute, second=0, microsecond=0)
    if tomorrow:
        cand = c_am + timedelta(days=1)
    else:
        upcoming = [c for c in (c_am, c_pm, c_am + timedelta(days=1)) if c > ref]
        cand = min(upcoming)
    return cand, format_clock_time(cand)


def show_windows_toast(title: str, body: str) -> None:
    """Display a Windows Toast notification using built-in WinRT PowerShell (no extra package)."""
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "''")
    safe_body = body.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "''")
    ps = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime] | Out-Null; "
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType=WindowsRuntime] | Out-Null; "
        "$xml = New-Object Windows.Data.Xml.Dom.XmlDocument; "
        f"$xml.LoadXml(\"<toast><visual><binding template='ToastGeneric'><text>{safe_title}</text><text>{safe_body}</text></binding></visual></toast>\"); "
        "$toast = [Windows.UI.Notifications.ToastNotification]::new($xml); "
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Jarvice').Show($toast)"
    )
    try:
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
        )
    except Exception as exc:
        logger.debug("Toast display failed (non-fatal): %s", exc)


def play_alarm_tone_pulse(output_device: int | str | None = None) -> None:
    """Play a gentle 0.35s dual-tone chime pulse used while an alarm/timer rings."""
    sr = 24000
    dur = 0.16
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    env = np.sin(np.pi * np.linspace(0.0, 1.0, t.size, dtype=np.float32))
    c1 = 0.18 * np.sin(2.0 * np.pi * 784.0 * t) * env
    c2 = 0.20 * np.sin(2.0 * np.pi * 1046.5 * t) * env
    gap = np.zeros(int(sr * 0.04), dtype=np.float32)
    wave = np.concatenate((c1, gap, c2)).astype(np.float32)
    try:
        sd.play(wave, samplerate=sr, device=output_device, blocking=True)
    except Exception:
        pass


class ReminderManager:
    """Persistent SQLite + APScheduler alarms, timers, and reminders."""

    def __init__(
        self,
        data_dir: Path,
        *,
        notify_fn: Callable[[str, str], None] = show_windows_toast,
        speak_fn: Callable[[str], Any] | None = None,
        tone_fn: Callable[[], None] | None = None,
        now_fn: Callable[[], datetime] = datetime.now,
        ring_max_s: float = _RING_MAX_SECONDS,
        output_device: int | str | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "reminders.db"
        self._notify_fn = notify_fn
        self._speak_fn = speak_fn
        self._tone_fn = tone_fn or (lambda: play_alarm_tone_pulse(output_device=output_device))
        self._now_fn = now_fn
        self.ring_max_s = float(ring_max_s)

        self._lock = threading.RLock()
        self._scheduler: BackgroundScheduler | None = None
        self._missed_cache: list[ReminderEntry] = []

        self._ringing = threading.Event()
        self._stop_ring_event = threading.Event()
        self._ring_thread: threading.Thread | None = None
        self._ringing_entry: ReminderEntry | None = None

        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    trigger_ts REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_ts REAL NOT NULL
                )
                """
            )
            conn.commit()

    def set_speak_callback(self, speak_fn: Callable[[str], Any]) -> None:
        """Bind runtime TTS callback after engine initialization."""
        self._speak_fn = speak_fn

    def start(self) -> list[ReminderEntry]:
        """Start APScheduler, reload future pending items, and collect any missed while closed."""
        with self._lock:
            if self._scheduler is None:
                self._scheduler = BackgroundScheduler(daemon=True)
                self._scheduler.start()

            now_ts = self._now_fn().timestamp()
            missed: list[ReminderEntry] = []
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT id, kind, label, trigger_ts, status, created_ts FROM reminders WHERE status = 'pending' ORDER BY trigger_ts ASC"
                ).fetchall()
                for rid, kind, label, trig_ts, status, created_ts in rows:
                    entry = ReminderEntry(rid, kind, label, float(trig_ts), status, float(created_ts))
                    if float(trig_ts) <= now_ts:
                        conn.execute("UPDATE reminders SET status = 'missed' WHERE id = ?", (rid,))
                        entry.status = "missed"
                        missed.append(entry)
                    else:
                        self._schedule_entry(entry)
                conn.commit()
            self._missed_cache = missed
            return list(missed)

    def stop(self) -> None:
        """Stop ringing and shut down APScheduler cleanly without losing SQLite rows."""
        self.stop_ringing()
        with self._lock:
            if self._scheduler is not None:
                try:
                    self._scheduler.shutdown(wait=False)
                except Exception:
                    pass
                self._scheduler = None

    def consume_missed_announcement(self) -> str | None:
        """Return spoken summary of any alarms/reminders missed while Jarvice was closed."""
        with self._lock:
            missed = list(self._missed_cache)
            self._missed_cache.clear()
        if not missed:
            return None
        parts: list[str] = []
        for item in missed[:5]:
            due = format_clock_time(datetime.fromtimestamp(item.trigger_ts))
            if item.kind == "alarm":
                parts.append(f"alarm for {due}")
            elif item.kind == "timer":
                parts.append(f"timer ({item.label}) due at {due}")
            else:
                parts.append(f"reminder to {item.label} at {due}")
        return f"While Jarvice was closed, you missed: {', '.join(parts)}."

    def is_ringing(self) -> bool:
        return self._ringing.is_set()

    def _schedule_entry(self, entry: ReminderEntry) -> None:
        if self._scheduler is None:
            return
        run_dt = datetime.fromtimestamp(entry.trigger_ts)
        job_id = f"reminder_{entry.id}"
        self._scheduler.add_job(
            self._fire_reminder,
            trigger=DateTrigger(run_date=run_dt),
            args=[entry.id],
            id=job_id,
            replace_existing=True,
            misfire_grace_time=300,
        )

    def _fire_reminder(self, reminder_id: int) -> None:
        entry: ReminderEntry | None = None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, kind, label, trigger_ts, status, created_ts FROM reminders WHERE id = ?",
                (reminder_id,),
            ).fetchone()
            if not row or row[4] != "pending":
                return
            conn.execute("UPDATE reminders SET status = 'fired' WHERE id = ?", (reminder_id,))
            conn.commit()
            entry = ReminderEntry(row[0], row[1], row[2], float(row[3]), "fired", float(row[5]))

        assert entry is not None
        if entry.kind == "alarm":
            due = format_clock_time(datetime.fromtimestamp(entry.trigger_ts))
            msg = f"Alarm ringing for {due}, boss."
            title = "Jarvice Alarm"
        elif entry.kind == "timer":
            msg = f"Your {entry.label} timer is up, boss."
            title = "Jarvice Timer"
        else:
            msg = f"Reminder: {entry.label}, boss."
            title = "Jarvice Reminder"

        try:
            self._notify_fn(title, msg)
        except Exception as exc:
            logger.debug("Reminder notify failed: %s", exc)

        if self._speak_fn is not None:
            try:
                self._speak_fn(msg)
            except Exception as exc:
                logger.debug("Reminder speak failed: %s", exc)

        self._start_ring_loop(entry)

    def _start_ring_loop(self, entry: ReminderEntry) -> None:
        self.stop_ringing()
        self._stop_ring_event.clear()
        self._ringing_entry = entry
        self._ringing.set()

        def _loop() -> None:
            deadline = time.monotonic() + max(0.2, self.ring_max_s)
            try:
                while not self._stop_ring_event.is_set() and time.monotonic() < deadline:
                    try:
                        self._tone_fn()
                    except Exception:
                        pass
                    if self._stop_ring_event.wait(timeout=0.9):
                        break
            finally:
                self._ringing.clear()

        t = threading.Thread(target=_loop, name=f"JarviceAlarmRing-{entry.id}", daemon=True)
        self._ring_thread = t
        t.start()

    def stop_ringing(self) -> ToolResult:
        """Stop any currently ringing alarm/timer tone immediately."""
        was_ringing = self._ringing.is_set()
        self._stop_ring_event.set()
        if self._ring_thread is not None and self._ring_thread.is_alive():
            self._ring_thread.join(timeout=0.5)
        self._ringing.clear()
        self._ringing_entry = None
        if was_ringing:
            return ToolResult(reply="Alarm stopped.", end_conversation=True)
        return ToolResult(reply="No alarm is ringing right now, boss.", success=False)

    def snooze_ringing(self, minutes: int = 5) -> ToolResult:
        """Stop current alarm/timer and reschedule it +N minutes ahead."""
        mins = max(1, min(120, int(minutes or 5)))
        prev = self._ringing_entry
        self.stop_ringing()
        if prev is None:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT id, kind, label, trigger_ts, status, created_ts FROM reminders "
                    "WHERE status = 'fired' ORDER BY trigger_ts DESC LIMIT 1"
                ).fetchone()
                if row:
                    prev = ReminderEntry(row[0], row[1], row[2], float(row[3]), row[4], float(row[5]))
        if prev is None:
            return ToolResult(reply="There's no recent alarm to snooze, boss.", success=False)

        now = self._now_fn()
        new_dt = now + timedelta(minutes=mins)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (kind, label, trigger_ts, status, created_ts) VALUES (?, ?, ?, 'pending', ?)",
                (prev.kind, prev.label, new_dt.timestamp(), now.timestamp()),
            )
            new_id = int(cur.lastrowid)
            conn.commit()
        self._schedule_entry(ReminderEntry(new_id, prev.kind, prev.label, new_dt.timestamp(), "pending", now.timestamp()))
        return ToolResult(
            reply=f"Snoozed for {mins} minute{'s' if mins != 1 else ''}, until {format_clock_time(new_dt)}.",
            data={"minutes": mins, "trigger_ts": new_dt.timestamp()},
            end_conversation=True,
        )

    def set_alarm(self, when: str | None = None) -> ToolResult:
        clean_when = (when or "").strip()
        if not clean_when:
            return ToolResult(
                reply="In what time, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_alarm",
                    missing_param="when",
                    partial_args={},
                ),
            )
        dt, clock_str = parse_reminder_time(clean_when, now=self._now_fn())
        if dt is None:
            return ToolResult(
                reply="Sorry boss, what time should I set that alarm for?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_alarm",
                    missing_param="when",
                    partial_args={},
                ),
                is_reask=True,
            )
        now_ts = self._now_fn().timestamp()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (kind, label, trigger_ts, status, created_ts) VALUES ('alarm', ?, ?, 'pending', ?)",
                (clock_str, dt.timestamp(), now_ts),
            )
            rid = int(cur.lastrowid)
            conn.commit()
        self._schedule_entry(ReminderEntry(rid, "alarm", clock_str, dt.timestamp(), "pending", now_ts))
        return ToolResult(
            reply=f"Alarm set for {clock_str}.",
            data={"id": rid, "kind": "alarm", "time": clock_str, "trigger_ts": dt.timestamp()},
        )

    def set_timer(self, duration: str | None = None, label: str = "") -> ToolResult:
        clean_dur = (duration or "").strip()
        if not clean_dur:
            return ToolResult(
                reply="For how long should I set the timer, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_timer",
                    missing_param="duration",
                    partial_args={"label": label},
                ),
            )
        now = self._now_fn()
        dt, clock_str = parse_reminder_time(clean_dur, now=now)
        if dt is None:
            return ToolResult(
                reply="How many minutes or seconds for the timer, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_timer",
                    missing_param="duration",
                    partial_args={"label": label},
                ),
                is_reask=True,
            )
        lbl = label.strip() or clean_dur.removeprefix("for ").removeprefix("in ").strip()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (kind, label, trigger_ts, status, created_ts) VALUES ('timer', ?, ?, 'pending', ?)",
                (lbl, dt.timestamp(), now.timestamp()),
            )
            rid = int(cur.lastrowid)
            conn.commit()
        self._schedule_entry(ReminderEntry(rid, "timer", lbl, dt.timestamp(), "pending", now.timestamp()))
        return ToolResult(
            reply=f"Timer set for {lbl}, finishing at {clock_str}.",
            data={"id": rid, "kind": "timer", "label": lbl, "trigger_ts": dt.timestamp()},
        )

    def set_reminder(self, text: str | None = None, when: str | None = None) -> ToolResult:
        clean_text = (text or "").strip()
        clean_when = (when or "").strip()
        if not clean_text:
            return ToolResult(
                reply="What should I remind you about, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_reminder",
                    missing_param="text",
                    partial_args={"when": clean_when} if clean_when else {},
                ),
            )
        if not clean_when:
            return ToolResult(
                reply="When should I remind you, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_reminder",
                    missing_param="when",
                    partial_args={"text": clean_text},
                ),
            )
        now = self._now_fn()
        dt, clock_str = parse_reminder_time(clean_when, now=now)
        if dt is None:
            return ToolResult(
                reply="What time should I set that reminder for, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_reminder",
                    missing_param="when",
                    partial_args={"text": clean_text},
                ),
                is_reask=True,
            )
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (kind, label, trigger_ts, status, created_ts) VALUES ('reminder', ?, ?, 'pending', ?)",
                (clean_text, dt.timestamp(), now.timestamp()),
            )
            rid = int(cur.lastrowid)
            conn.commit()
        self._schedule_entry(ReminderEntry(rid, "reminder", clean_text, dt.timestamp(), "pending", now.timestamp()))
        return ToolResult(
            reply=f"Reminder set to {clean_text} at {clock_str}.",
            data={"id": rid, "kind": "reminder", "label": clean_text, "trigger_ts": dt.timestamp()},
        )

    def list_reminders(self, kind_filter: str = "") -> ToolResult:
        with self._connect() as conn:
            if kind_filter in {"alarm", "timer", "reminder"}:
                rows = conn.execute(
                    "SELECT id, kind, label, trigger_ts FROM reminders WHERE status = 'pending' AND kind = ? ORDER BY trigger_ts ASC",
                    (kind_filter,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, kind, label, trigger_ts FROM reminders WHERE status = 'pending' ORDER BY trigger_ts ASC"
                ).fetchall()
        if not rows:
            noun = f"{kind_filter}s" if kind_filter else "alarms or reminders"
            return ToolResult(reply=f"You have no active {noun}, boss.", data={"count": 0})
        descs: list[str] = []
        for _rid, kind, label, trig_ts in rows[:8]:
            due = format_clock_time(datetime.fromtimestamp(float(trig_ts)))
            if kind == "alarm":
                descs.append(f"alarm for {due}")
            elif kind == "timer":
                descs.append(f"{label} timer at {due}")
            else:
                descs.append(f"reminder to {label} at {due}")
        return ToolResult(reply=f"You have {', '.join(descs)}.", data={"count": len(rows)})

    def cancel_reminder(self, query: str = "", kind_filter: str = "") -> ToolResult:
        q = " ".join((query or "").strip().lower().split())
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, kind, label, trigger_ts FROM reminders WHERE status = 'pending' ORDER BY trigger_ts ASC"
            ).fetchall()
            if not rows:
                return ToolResult(reply="You have no active alarms or reminders to cancel, boss.", success=False)

            target_row = None
            target_dt, _ = parse_reminder_time(q, now=self._now_fn()) if q else (None, "")
            for row in rows:
                rid, kind, label, trig_ts = row
                if kind_filter and kind != kind_filter:
                    continue
                due = format_clock_time(datetime.fromtimestamp(float(trig_ts))).lower()
                if q and (q in label.lower() or q in due or (target_dt and abs(float(trig_ts) - target_dt.timestamp()) < 120)):
                    target_row = row
                    break
            if target_row is None and not q and kind_filter:
                filtered = [r for r in rows if r[1] == kind_filter]
                if len(filtered) == 1:
                    target_row = filtered[0]
            if target_row is None:
                return ToolResult(
                    reply=f"I couldn't find a matching {kind_filter or 'alarm or reminder'}, boss.",
                    success=False,
                )
            rid, kind, label, trig_ts = target_row
            conn.execute("UPDATE reminders SET status = 'cancelled' WHERE id = ?", (rid,))
            conn.commit()
        if self._scheduler is not None:
            try:
                self._scheduler.remove_job(f"reminder_{rid}")
            except Exception:
                pass
        due = format_clock_time(datetime.fromtimestamp(float(trig_ts)))
        if kind == "alarm":
            return ToolResult(reply=f"Cancelled the {due} alarm.")
        return ToolResult(reply=f"Cancelled the {kind} for {label} at {due}.")

    def cancel_all_reminders(self, kind_filter: str = "", confirmed: bool = False) -> ToolResult:
        noun = f"{kind_filter}s" if kind_filter else "alarms and reminders"
        if not confirmed:
            return ToolResult(
                reply=f"Cancel all {noun}, boss? Say yes to confirm",
                followup=PendingInteraction(
                    kind="confirm",
                    tool_name="cancel_all_reminders",
                    partial_args={"kind_filter": kind_filter},
                    expires_at=time.monotonic() + _CONFIRM_TIMEOUT_S,
                    max_reasks=0,
                ),
                keep_boss=True,
            )
        with self._connect() as conn:
            if kind_filter in {"alarm", "timer", "reminder"}:
                rows = conn.execute("SELECT id FROM reminders WHERE status = 'pending' AND kind = ?", (kind_filter,)).fetchall()
                conn.execute("UPDATE reminders SET status = 'cancelled' WHERE status = 'pending' AND kind = ?", (kind_filter,))
            else:
                rows = conn.execute("SELECT id FROM reminders WHERE status = 'pending'").fetchall()
                conn.execute("UPDATE reminders SET status = 'cancelled' WHERE status = 'pending'")
            conn.commit()
        if self._scheduler is not None:
            for (rid,) in rows:
                try:
                    self._scheduler.remove_job(f"reminder_{rid}")
                except Exception:
                    pass
        return ToolResult(reply=f"Cancelled all {noun} ({len(rows)} total).")


def register_reminder_tools(registry: ToolRegistry, manager: ReminderManager) -> None:
    """Register Phase 4 alarm/timer/reminder tools onto the whitelisted registry."""
    registry.register(
        ToolSpec(
            name="set_alarm",
            description="Set a persistent clock alarm.",
            handler=manager.set_alarm,
            param_types={"when": str},
        )
    )
    registry.register(
        ToolSpec(
            name="set_timer",
            description="Set a countdown timer.",
            handler=manager.set_timer,
            param_types={"duration": str, "label": str},
        )
    )
    registry.register(
        ToolSpec(
            name="set_reminder",
            description="Set a persistent reminder at a time or duration.",
            handler=manager.set_reminder,
            param_types={"text": str, "when": str},
        )
    )
    registry.register(
        ToolSpec(
            name="list_reminders",
            description="List pending alarms, timers, and reminders.",
            handler=manager.list_reminders,
            param_types={"kind_filter": str},
        )
    )
    registry.register(
        ToolSpec(
            name="cancel_reminder",
            description="Cancel a specific alarm, timer, or reminder.",
            handler=manager.cancel_reminder,
            param_types={"query": str, "kind_filter": str},
        )
    )
    registry.register(
        ToolSpec(
            name="cancel_all_reminders",
            description="Cancel all pending alarms/reminders after explicit confirmation.",
            handler=manager.cancel_all_reminders,
            param_types={"kind_filter": str, "confirmed": bool},
            destructive=True,
        )
    )
    registry.register(
        ToolSpec(
            name="stop_alarm",
            description="Silence a ringing alarm or timer.",
            handler=manager.stop_ringing,
        )
    )
    registry.register(
        ToolSpec(
            name="snooze_alarm",
            description="Snooze a ringing alarm/timer by N minutes.",
            handler=manager.snooze_ringing,
            param_types={"minutes": int},
        )
    )
