"""Phase 8 personal learning: facts about the user, custom routines, misheard-word corrections, habits.

Everything is stored locally in ``<data_dir>\\learning.db`` (SQLite) and wiped by ``--reset-user-data``.
The router calls ``rewrite()`` (corrections) and ``pre_route()`` (strict learning phrases, routine triggers and
learning follow-ups) before its normal matching, and ``record_usage()`` after successful commands.

Safety:
- facts that look like secrets (passwords, PINs, OTPs, card/bank/ID numbers, long digit runs) are refused;
- routines may only contain commands that are safe inside a chain: never power off/restart/sleep, closing or
  installing apps, cancelling reminders or anything the LLM path is forbidden to run; they are re-checked at run
  time and executed through the router's chain runner (same safety wall and partial-failure handling);
- habits only *offer* things (a daily spoken nudge or a shortcut routine); nothing runs on its own;
- none of these commands are reachable from the LLM path (the LLM command path only uses ``match()``).
"""

from __future__ import annotations

import logging
import re
import sqlite3
import statistics
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from rapidfuzz import fuzz

from jarvice.brain.registry import ToolResult

if TYPE_CHECKING:  # pragma: no cover
    from jarvice.brain.intents import IntentRouter

logger = logging.getLogger(__name__)

MAX_ROUTINE_STEPS = 6
MAX_FACTS_SPOKEN = 5

# Commands never allowed inside a routine (on top of the chain runner's own destructive checks).
_ROUTINE_FORBIDDEN_INTENTS = frozenset({
    "power_action", "close_app", "install_app", "cancel_all_reminders", "cancel_reminder",
    "forget_app_choices", "forget_song_memory", "stop_alarm", "snooze_alarm", "confirm_setting_fuzzy",
    "pause_listening", "resume_listening", "exit", "end_conversation", "unknown", "greeting", "smalltalk",
    "identity",
})
_ROUTINE_FORBIDDEN_SETTINGS = frozenset({"wifi", "bluetooth", "airplane", "airplane_mode"})

# Habits are only learned for these everyday intents.
_HABIT_INTENTS = frozenset({"open_app", "play_music", "open_website", "set_setting", "get_weather", "web_search"})

_SECRET_RE = re.compile(
    r"\b(?:pass\s*word|passcode|pin|otp|one\s*time\s*code|cvv|cvc|card\s*number|credit\s*card|debit\s*card|"
    r"bank\s*account|account\s*number|routing|iban|ifsc|aadhaa?r|pan\s*card|ssn|social\s*security|passport\s*number|"
    r"api\s*key|secret|token|login|username|user\s*name)\b",
    re.IGNORECASE,
)
_LONG_DIGITS_RE = re.compile(r"(?:\d[\s-]?){8,}")

_STOPWORDS = frozenset(
    "a an the my your me i you is are was were be to of in on at for and or what when where who which how "
    "do does did that this it its please jarvis jarvice hey about with from".split()
)
_GENERIC_QUESTION_WORDS = frozenset({"name", "favorite", "favourite", "number", "time", "day", "date", "battery"})

_YES = {"yes", "yes please", "yeah", "yep", "sure", "ok", "okay", "do it", "save it", "yes save it", "please do"}
_NO = {"no", "no thanks", "nope", "cancel", "never mind", "nevermind", "don't", "dont", "not now", "no thank you"}


def _norm(text: str) -> str:
    t = (text or "").lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9'\s]", " ", t)
    return " ".join(t.split())


def _strip_wake(text: str) -> str:
    return re.sub(r"^(?:(?:hey|ok|okay)\s+)?(?:jarvis|jarvice)[\s,.!]*", "", (text or "").strip(), flags=re.IGNORECASE).strip()


def _content_words(text: str) -> set[str]:
    words = set()
    for w in _norm(text).split():
        w = re.sub(r"'s$", "", w)
        if w and w not in _STOPWORDS:
            words.add(w)
    return words


def to_second_person(text: str) -> str:
    """'my sister's birthday is 12 March' -> 'your sister's birthday is 12 March' (for spoken replies)."""
    swaps = [
        (r"\bI am\b", "you are"), (r"\bI'm\b", "you're"), (r"\bI was\b", "you were"), (r"\bI've\b", "you've"),
        (r"\bI\b", "you"), (r"\bmy\b", "your"), (r"\bMy\b", "Your"), (r"\bmine\b", "yours"), (r"\bme\b", "you"),
        (r"\bmyself\b", "yourself"),
    ]
    out = text
    for pat, rep in swaps:
        out = re.sub(pat, rep, out)
    return out


def looks_secret(text: str) -> bool:
    return bool(_SECRET_RE.search(text or "") or _LONG_DIGITS_RE.search(text or ""))


@dataclass(slots=True)
class Suggestion:
    sid: int
    kind: str  # "nudge" | "shortcut"
    text: str  # the command
    minute: int  # minute of day for nudges
    weekdays_only: bool
    state: str  # new | offered | accepted | dismissed

    def describe(self) -> str:
        cmd = to_second_person(self.text)
        if self.kind == "nudge":
            when = f"{self.minute // 60:02d}:{self.minute % 60:02d}"
            days = "on weekdays" if self.weekdays_only else "most days"
            return (f"You often say \"{cmd}\" around {when} {days}. Want me to give you a short spoken nudge at "
                    f"{when}? Say yes or no.")
        return f"You use \"{cmd}\" a lot. Want a short name for it? Say yes, then tell me the name."


class LearningStore:
    """Thread-safe SQLite store (learning.db)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, text TEXT NOT NULL, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS routines (name TEXT PRIMARY KEY, steps TEXT NOT NULL, created REAL NOT NULL,
                                                 runs INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS corrections (heard TEXT PRIMARY KEY, correct TEXT NOT NULL, created REAL NOT NULL,
                                                    uses INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS usage (id INTEGER PRIMARY KEY, ts REAL NOT NULL, intent TEXT NOT NULL,
                                              text TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS suggestions (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL,
                                                    minute INTEGER NOT NULL DEFAULT 0, weekdays_only INTEGER NOT NULL DEFAULT 0,
                                                    state TEXT NOT NULL DEFAULT 'new', last_fired TEXT NOT NULL DEFAULT '',
                                                    UNIQUE(kind, text));
            """
        )
        self._db.commit()

    def q(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock:
            cur = self._db.execute(sql, args)
            rows = cur.fetchall()
            self._db.commit()
            return rows

    def close(self) -> None:
        with self._lock:
            self._db.close()


class LearningManager:
    def __init__(
        self,
        store: LearningStore,
        *,
        facts: bool = True,
        routines: bool = True,
        corrections: bool = True,
        habits: bool = True,
        habit_min_days: int = 3,
        shortcut_min_uses: int = 5,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.facts_on = facts
        self.routines_on = routines
        self.corrections_on = corrections
        self.habits_on = habits
        self.habit_min_days = max(2, int(habit_min_days))
        self.shortcut_min_uses = max(3, int(shortcut_min_uses))
        self._clock = clock_fn
        self._awaiting: dict[str, Any] | None = None
        self._last_text = ""  # last user utterance routed (after corrections), for "no, I said ..."
        self._last_fact_id: int | None = None
        self._last_offer_day = ""
        self._nudge_thread: threading.Thread | None = None
        self._nudge_stop = threading.Event()
        self.on_corrections_changed: Callable[[list[str]], None] | None = None
        self.notify_fn: Callable[[str], None] | None = None  # e.g. tray balloon

    # ------------------------------------------------------------------ corrections
    def corrections(self) -> list[tuple[str, str]]:
        return [(h, c) for h, c in self.store.q("SELECT heard, correct FROM corrections ORDER BY length(heard) DESC")]

    def rewrite(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        """Apply learned corrections (whole words/phrases, case-insensitive)."""
        if not self.corrections_on or not text:
            return text, []
        applied: list[tuple[str, str]] = []
        out = text
        for heard, correct in self.corrections():
            pat = re.compile(rf"(?<![\w']){re.escape(heard)}(?![\w'])", re.IGNORECASE)
            if pat.search(out):
                out = pat.sub(correct, out)
                applied.append((heard, correct))
        for heard, _ in applied:
            self.store.q("UPDATE corrections SET uses = uses + 1 WHERE heard = ?", (heard,))
        return out, applied

    def learn_correction(self, previous: str, said: str, heard_hint: str | None = None) -> tuple[str, str, str] | None:
        """Find the misheard span in ``previous`` for the corrected phrase ``said``.

        Returns (heard, correct, corrected_previous) or None when no confident span exists.
        """
        prev_tokens = previous.split()
        said_clean = said.strip(" .,!?\"'")
        if not prev_tokens or not said_clean:
            return None
        if heard_hint:
            hint = heard_hint.strip(" .,!?\"'")
            pat = re.compile(rf"(?<![\w']){re.escape(hint)}(?![\w'])", re.IGNORECASE)
            if not pat.search(previous) or _norm(hint) == _norm(said_clean):
                return None
            return hint.lower(), said_clean, pat.sub(said_clean, previous, count=1)
        if f" {_norm(said_clean)} " in f" {_norm(previous)} ":
            return None  # what the user says they said was heard correctly: nothing to learn
        n = len(said_clean.split())
        best: tuple[float, int, int] | None = None
        for size in {max(1, n - 1), n, n + 1}:
            for i in range(0, len(prev_tokens) - size + 1):
                window = " ".join(prev_tokens[i:i + size]).strip(" .,!?\"'")
                if not window or _norm(window) == _norm(said_clean):
                    continue
                if not _content_words(window):
                    continue
                score = fuzz.ratio(_norm(window), _norm(said_clean))
                if best is None or score > best[0]:
                    best = (score, i, size)
        if best is None or best[0] < 55:
            return None
        _, i, size = best
        heard = " ".join(prev_tokens[i:i + size]).strip(" .,!?\"'")
        if len(_norm(heard)) < 3:
            return None
        corrected = " ".join(prev_tokens[:i] + [said_clean] + prev_tokens[i + size:])
        return heard.lower(), said_clean, corrected

    def save_correction(self, heard: str, correct: str) -> None:
        self.store.q(
            "INSERT INTO corrections(heard, correct, created) VALUES(?,?,?) "
            "ON CONFLICT(heard) DO UPDATE SET correct = excluded.correct",
            (_norm(heard), correct, self._clock()),
        )
        if self.on_corrections_changed is not None:
            try:
                self.on_corrections_changed(self.hint_words())
            except Exception:
                logger.exception("learning | corrections callback failed")

    def hint_words(self) -> list[str]:
        """Corrected words (for optional Whisper hotwords)."""
        return list(dict.fromkeys(c for _, c in self.corrections()))

    # ------------------------------------------------------------------ facts
    def facts(self) -> list[tuple[int, str]]:
        return [(i, t) for i, t in self.store.q("SELECT id, text FROM facts ORDER BY created DESC, id DESC")]

    def add_fact(self, text: str) -> int:
        clean = text.strip(" .!?\"'")
        existing = [i for i, t in self.facts() if _norm(t) == _norm(clean)]
        if existing:
            return existing[0]
        self.store.q("INSERT INTO facts(text, created) VALUES(?, ?)", (clean, self._clock()))
        return int(self.store.q("SELECT max(id) FROM facts")[0][0])

    def find_fact(self, query: str, min_score: float = 0.5) -> tuple[int, str, float] | None:
        q_words = _content_words(query) - _GENERIC_QUESTION_WORDS
        if not q_words:
            return None
        best: tuple[int, str, float] | None = None
        for fid, text in self.facts():
            f_words = _content_words(text)
            if not f_words:
                continue
            hits = sum(1 for w in q_words if w in f_words or any(fuzz.ratio(w, fw) >= 88 for fw in f_words))
            score = hits / len(q_words)
            if hits and (best is None or score > best[2]):
                best = (fid, text, score)
        if best is None or best[2] < min_score:
            return None
        return best

    def facts_context(self, limit: int = 20) -> str:
        """Text block for the optional LLM context (only when learning.share_facts_with_llm is on)."""
        rows = self.facts()[:limit]
        return "\n".join(f"- {t}" for _, t in rows)

    # ------------------------------------------------------------------ routines
    def routines(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for name, steps in self.store.q("SELECT name, steps FROM routines ORDER BY name"):
            out[name] = [s for s in steps.split("\n") if s.strip()]
        return out

    def save_routine(self, name: str, steps: list[str]) -> None:
        self.store.q(
            "INSERT INTO routines(name, steps, created) VALUES(?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET steps = excluded.steps",
            (_norm(name), "\n".join(steps), self._clock()),
        )

    def delete_routine(self, name: str) -> bool:
        n = _norm(name)
        if not self.store.q("SELECT name FROM routines WHERE name = ?", (n,)):
            return False
        self.store.q("DELETE FROM routines WHERE name = ?", (n,))
        return True

    def find_routine(self, text: str) -> tuple[str, list[str]] | None:
        n = _norm(_strip_wake(text))
        n = re.sub(r"^(?:run|start|do|activate|begin)\s+(?:the\s+|my\s+)?", "", n)
        n = re.sub(r"\s+(?:routine|please)$", "", n)
        rts = self.routines()
        if n in rts:
            return n, rts[n]
        return None

    def validate_steps(self, router: "IntentRouter", steps_text: str) -> tuple[list[str], str]:
        """Split and check routine steps. Returns (steps, error_reply)."""
        from jarvice.brain.chaining import destructive_label  # noqa: PLC0415
        from jarvice.brain.intents import _LLM_FORBIDDEN_INTENTS  # noqa: PLC0415

        plan = router.plan_chain(steps_text)
        if plan is not None:
            pairs = [(s.text, s.match) for s in plan.steps]
        else:
            m = router.match(steps_text, allow_fuzzy=False)
            pairs = [(steps_text.strip(" .,!?"), m)]
        if not pairs:
            return [], "I couldn't understand the steps of that routine."
        if len(pairs) > MAX_ROUTINE_STEPS:
            return [], f"A routine can have up to {MAX_ROUTINE_STEPS} steps."
        for text, m in pairs:
            label = destructive_label(m)
            bad_setting = m.intent == "set_setting" and str(m.args.get("setting", "")).lower() in _ROUTINE_FORBIDDEN_SETTINGS
            if (
                label is not None
                or bad_setting
                or m.intent in _ROUTINE_FORBIDDEN_INTENTS
                or m.intent in _LLM_FORBIDDEN_INTENTS
                or m.intent.startswith("unsupported")
                or m.direct_reply is not None
                or not router.registry.is_registered(m.intent)
            ):
                what = label or ("that command" if m.intent in {"unknown"} else f"'{text}'")
                return [], f"For safety, a routine can't include {what}. Say it directly instead."
        return [t for t, _ in pairs], ""

    def run_routine(self, router: "IntentRouter", name: str, steps: list[str]) -> ToolResult:
        from jarvice.brain.chaining import ChainPlan, ChainStep  # noqa: PLC0415

        checked: list[str] = []
        for s in steps:  # re-validate every saved step at run time
            one, err1 = self.validate_steps(router, s)
            if err1:
                return ToolResult(reply=err1, success=False)
            checked.extend(one)
        matches = [ChainStep(text=s, match=router.match(s, allow_fuzzy=False)) for s in checked]
        self.store.q("UPDATE routines SET runs = runs + 1 WHERE name = ?", (name,))
        logger.info("learning | routine '%s' steps=%d", name, len(matches))
        if len(matches) == 1:
            return router._run_matched_intent(matches[0].text, matches[0].match)
        return router.handle_chain(f"routine {name}", ChainPlan(steps=matches))

    # ------------------------------------------------------------------ habits
    def record_usage(self, text: str, intent: str, now: float | None = None) -> None:
        if not self.habits_on or intent not in _HABIT_INTENTS:
            return
        clean = _norm(_strip_wake(text))
        if not clean:
            return
        self.store.q("INSERT INTO usage(ts, intent, text) VALUES(?,?,?)", (now if now is not None else self._clock(), intent, clean))

    def analyze_habits(self, now: float | None = None) -> list[Suggestion]:
        """Create new suggestions from usage. Returns newly created ones."""
        if not self.habits_on:
            return []
        t_now = now if now is not None else self._clock()
        rows = self.store.q("SELECT ts, text FROM usage WHERE ts >= ?", (t_now - 21 * 86400,))
        by_text: dict[str, list[float]] = {}
        for ts, text in rows:
            by_text.setdefault(text, []).append(float(ts))
        created: list[Suggestion] = []
        for text, stamps in by_text.items():
            dts = [datetime.fromtimestamp(s) for s in stamps]
            minutes = [d.hour * 60 + d.minute for d in dts]
            med = int(statistics.median(minutes))
            near = [d for d, m in zip(dts, minutes) if abs(m - med) <= 30]
            days = {d.date() for d in near}
            if len(days) >= self.habit_min_days:
                weekdays_only = all(d.weekday() < 5 for d in near)
                minute = max(0, (med // 5) * 5)
                s = self._add_suggestion("nudge", text, minute, weekdays_only)
                if s is not None:
                    created.append(s)
            recent = [s for s in stamps if s >= t_now - 14 * 86400]
            if len(recent) >= self.shortcut_min_uses and len(text.split()) >= 3 and not self._is_routine_step(text):
                s = self._add_suggestion("shortcut", text, 0, False)
                if s is not None:
                    created.append(s)
        return created

    def _is_routine_step(self, text: str) -> bool:
        return any(_norm(text) in [_norm(x) for x in steps] for steps in self.routines().values())

    def _add_suggestion(self, kind: str, text: str, minute: int, weekdays_only: bool) -> Suggestion | None:
        if self.store.q("SELECT id FROM suggestions WHERE kind = ? AND text = ?", (kind, text)):
            return None
        self.store.q(
            "INSERT INTO suggestions(kind, text, minute, weekdays_only) VALUES(?,?,?,?)",
            (kind, text, int(minute), 1 if weekdays_only else 0),
        )
        return self._suggestion_rows("kind = ? AND text = ?", (kind, text))[0]

    def _suggestion_rows(self, where: str, args: tuple = ()) -> list[Suggestion]:
        rows = self.store.q(f"SELECT id, kind, text, minute, weekdays_only, state FROM suggestions WHERE {where} ORDER BY id", args)
        return [Suggestion(int(i), k, t, int(m), bool(w), s) for i, k, t, m, w, s in rows]

    def pending_suggestions(self) -> list[Suggestion]:
        return self._suggestion_rows("state IN ('new', 'offered')")

    def set_suggestion_state(self, sid: int, state: str) -> None:
        self.store.q("UPDATE suggestions SET state = ? WHERE id = ?", (state, sid))

    def due_nudges(self, now: datetime) -> list[Suggestion]:
        out = []
        today = now.date().isoformat()
        minute_now = now.hour * 60 + now.minute
        for s in self._suggestion_rows("kind = 'nudge' AND state = 'accepted'"):
            fired = self.store.q("SELECT last_fired FROM suggestions WHERE id = ?", (s.sid,))[0][0]
            if fired == today or (s.weekdays_only and now.weekday() >= 5):
                continue
            if 0 <= minute_now - s.minute <= 10:  # fire within 10 minutes of the time; skip if Jarvice was off
                out.append(s)
        return out

    def mark_fired(self, sid: int, now: datetime) -> None:
        self.store.q("UPDATE suggestions SET last_fired = ? WHERE id = ?", (now.date().isoformat(), sid))

    def start_nudges(self, announce_fn: Callable[[str], None], can_speak_fn: Callable[[], bool] = lambda: True,
                     interval_s: float = 30.0, now_fn: Callable[[], datetime] = datetime.now) -> None:
        if self._nudge_thread is not None or not self.habits_on:
            return

        def _loop() -> None:
            while not self._nudge_stop.wait(interval_s):
                try:
                    now = now_fn()
                    for s in self.due_nudges(now):
                        self.mark_fired(s.sid, now)
                        if can_speak_fn():
                            announce_fn(f"It's {now:%H:%M}. You usually say \"{to_second_person(s.text)}\" around now. "
                                        f"Just say Hey Jarvis, {to_second_person(s.text)}.")
                except Exception:
                    logger.exception("learning | nudge loop failed")

        self._nudge_thread = threading.Thread(target=_loop, name="jarvice-nudges", daemon=True)
        self._nudge_thread.start()

    def stop(self) -> None:
        self._nudge_stop.set()

    # ------------------------------------------------------------------ routing
    def note_routed(self, text: str) -> None:
        self._last_text = text

    def maybe_offer(self, router: "IntentRouter", result: ToolResult) -> ToolResult:
        """After a successful everyday command, offer at most one new suggestion per day."""
        if not self.habits_on or not result.success or result.followup is not None or self._awaiting is not None:
            return result
        today = datetime.fromtimestamp(self._clock()).date().isoformat()
        if self._last_offer_day == today:
            return result
        self.analyze_habits()
        new = [s for s in self.pending_suggestions() if s.state == "new"]
        if not new:
            return result
        s = new[0]
        self.set_suggestion_state(s.sid, "offered")
        self._last_offer_day = today
        self._awaiting = {"kind": "suggestion", "sid": s.sid, "expires": self._clock() + 30}
        if self.notify_fn is not None:
            try:
                self.notify_fn(s.describe())
            except Exception:
                pass
        reply = f"{result.reply.rstrip()} By the way, {s.describe()[0].lower()}{s.describe()[1:]}"
        return ToolResult(reply=reply, success=True, data=result.data, keep_boss=result.keep_boss)

    def pre_route(self, raw_text: str, router: "IntentRouter") -> ToolResult | None:
        """Handle learning phrases first. Returns a result, or None to continue normal routing."""
        body = _strip_wake(raw_text)
        n = _norm(body)
        if not n:
            return None

        aw = self._awaiting
        if aw is not None:
            if self._clock() > float(aw.get("expires", 0)):
                self._awaiting = None
            else:
                res = self._handle_awaiting(aw, body, n, router)
                if res is not None:
                    return res

        has_pending = router.context.get_active_pending() is not None

        # --- corrections: "no, I said X" / "I meant X" / "I said X, not Y"
        if self.corrections_on:
            m = re.match(
                r"^(?:no|nope|wrong)?[\s,]*(?:i\s+said|i\s+meant|i\s+mean|it's|it\s+is|i\s+said\s+it's)\s+(.+?)"
                r"(?:[\s,]+not\s+(.+?))?[\s.!]*$",
                body, re.IGNORECASE,
            )
            if m and re.match(r"^(?:no|nope|wrong|i\s+(?:said|meant|mean))\b", n) and self._last_text:
                said, heard_hint = m.group(1).strip(), (m.group(2) or "").strip() or None
                found = self.learn_correction(self._last_text, said, heard_hint)
                if found is None:
                    return ToolResult(reply="Sorry, I couldn't tell which word I got wrong. Please say the whole command again.",
                                      success=False)
                heard, correct, corrected = found
                self.save_correction(heard, correct)
                logger.info("learning | correction '%s' -> '%s'", heard, correct)
                again = router.handle(corrected)
                return ToolResult(
                    reply=f"Got it, {correct}. I'll remember that. {again.reply}".strip(),
                    success=again.success, followup=again.followup, end_conversation=again.end_conversation,
                    keep_boss=True,
                )
            m = re.match(r"^forget (?:the |that )?correction(?: for (.+))?$", n)
            if m:
                return self._forget_correction(m.group(1))
            if n in {"what corrections have you learned", "what words have you learned", "list corrections"}:
                pairs = self.corrections()
                if not pairs:
                    return ToolResult(reply="I haven't learned any corrections yet.")
                spoken = "; ".join(f"{h} means {c}" for h, c in pairs[:5])
                return ToolResult(reply=f"I've learned {len(pairs)}: {spoken}.")

        if has_pending:
            return None

        # --- facts
        if self.facts_on:
            res = self._facts_route(body, n)
            if res is not None:
                return res

        # --- routines
        if self.routines_on:
            res = self._routines_route(body, n, router)
            if res is not None:
                return res

        # --- habits
        if self.habits_on:
            if n in {"any suggestions", "do you have any suggestions", "what do you suggest", "suggestions",
                     "any suggestion", "do you have a suggestion"}:
                self.analyze_habits()
                pend = self.pending_suggestions()
                if not pend:
                    return ToolResult(reply="No suggestions yet. I'll learn from how you use me.")
                s = pend[0]
                self.set_suggestion_state(s.sid, "offered")
                self._awaiting = {"kind": "suggestion", "sid": s.sid, "expires": self._clock() + 30}
                return ToolResult(reply=s.describe())
            if re.match(r"^(?:stop|turn off|cancel|disable)\s+(?:all\s+)?(?:the\s+)?(?:habit\s+)?nudges?$", n):
                rows = self._suggestion_rows("kind = 'nudge' AND state = 'accepted'")
                for s in rows:
                    self.set_suggestion_state(s.sid, "dismissed")
                return ToolResult(reply="Okay, no more nudges." if rows else "There are no nudges to stop.")
        return None

    # ---- helpers
    def _handle_awaiting(self, aw: dict[str, Any], body: str, n: str, router: "IntentRouter") -> ToolResult | None:
        kind = aw.get("kind")
        if kind == "routine_name":
            if n in _NO:
                self._awaiting = None
                return ToolResult(reply="Okay, no shortcut.", end_conversation=True)
            name = n.strip()
            err = self._name_problem(name, router)
            if err:
                return ToolResult(reply=f"{err} Try another name, or say cancel.")
            self.save_routine(name, aw["steps"])
            if aw.get("sid"):
                self.set_suggestion_state(int(aw["sid"]), "accepted")
            self._awaiting = None
            return ToolResult(reply=f"Saved. Just say \"{name}\" any time.")
        stripped = re.sub(r"\b(?:jarvis|jarvice)\b", "", n).strip()
        if stripped in _YES:
            self._awaiting = None
            if kind == "save_routine":
                self.save_routine(aw["name"], aw["steps"])
                return ToolResult(reply=f"Saved routine {aw['name']}. Just say \"{aw['name']}\" to run it.")
            if kind == "forget_all_facts":
                self.store.q("DELETE FROM facts")
                return ToolResult(reply="Done. I've forgotten everything you told me about yourself.")
            if kind == "suggestion":
                rows = self._suggestion_rows("id = ?", (int(aw["sid"]),))
                if not rows:
                    return ToolResult(reply="That suggestion is gone.")
                s = rows[0]
                if s.kind == "nudge":
                    self.set_suggestion_state(s.sid, "accepted")
                    return ToolResult(reply=f"Okay. I'll nudge you at {s.minute // 60:02d}:{s.minute % 60:02d}"
                                            f"{' on weekdays' if s.weekdays_only else ''}. Say stop nudges to turn it off.")
                self._awaiting = {"kind": "routine_name", "steps": [s.text], "sid": s.sid, "expires": self._clock() + 30}
                return ToolResult(reply="What should I call it?")
        if stripped in _NO:
            self._awaiting = None
            if kind == "suggestion":
                self.set_suggestion_state(int(aw["sid"]), "dismissed")
                return ToolResult(reply="Okay, I won't suggest that again.", end_conversation=True)
            return ToolResult(reply="Okay, cancelled.", end_conversation=True)
        if kind in {"save_routine", "forget_all_facts"}:
            # Strict confirmations: anything other than yes cancels, like the router's destructive confirms.
            self._awaiting = None
            return ToolResult(reply="Cancelled.", end_conversation=True)
        self._awaiting = None  # unrelated speech: drop the offer and route normally
        return None

    def _forget_correction(self, which: str | None) -> ToolResult:
        pairs = self.corrections()
        if not pairs:
            return ToolResult(reply="I haven't learned any corrections.")
        if which:
            w = _norm(which)
            hit = next(((h, c) for h, c in pairs if _norm(h) == w or _norm(c) == w), None)
        else:
            row = self.store.q("SELECT heard, correct FROM corrections ORDER BY created DESC LIMIT 1")
            hit = (row[0][0], row[0][1]) if row else None
        if hit is None:
            return ToolResult(reply="I don't have a correction for that.", success=False)
        self.store.q("DELETE FROM corrections WHERE heard = ?", (hit[0],))
        if self.on_corrections_changed is not None:
            self.on_corrections_changed(self.hint_words())
        return ToolResult(reply=f"Okay, I'll stop changing {hit[0]} to {hit[1]}.")

    def _facts_route(self, body: str, n: str) -> ToolResult | None:
        m = re.match(r"^(?:please\s+)?(?:remember|note|keep\s+in\s+mind)\s+(?:that\s+)?(.+)$", body, re.IGNORECASE)
        if m and not re.match(r"^(?:to|me\s+to)\b", m.group(1).strip(), re.IGNORECASE):
            fact = m.group(1).strip(" .!?\"'")
            if len(fact.split()) < 2:
                return None
            if looks_secret(fact):
                return ToolResult(reply="For your safety I don't store passwords, codes or account numbers. "
                                        "Please keep those in a password manager.", success=False)
            self._last_fact_id = self.add_fact(fact)
            return ToolResult(reply=f"Got it. I'll remember that {to_second_person(fact)}.")
        if n in {"what do you know about me", "what do you remember", "what have you remembered",
                 "what do you remember about me", "what have i told you", "what did i tell you"}:
            rows = self.facts()
            if not rows:
                return ToolResult(reply="Nothing yet. Tell me things like: remember that my sister's birthday is 12 March.")
            spoken = "; ".join(to_second_person(t) for _, t in rows[:MAX_FACTS_SPOKEN])
            more = f" And {len(rows) - MAX_FACTS_SPOKEN} more." if len(rows) > MAX_FACTS_SPOKEN else ""
            return ToolResult(reply=f"You told me: {spoken}.{more}")
        if re.match(r"^forget (?:everything|all)(?: (?:you know|that you know|i told you))?(?: about me)?$", n):
            if not self.facts():
                return ToolResult(reply="I don't have anything to forget.")
            self._awaiting = {"kind": "forget_all_facts", "expires": self._clock() + 20}
            return ToolResult(reply=f"Forget all {len(self.facts())} things you told me about yourself? Say yes to confirm.")
        if n in {"forget that", "forget it", "forget what i just said"} and self._last_fact_id is not None:
            self.store.q("DELETE FROM facts WHERE id = ?", (self._last_fact_id,))
            self._last_fact_id = None
            return ToolResult(reply="Okay, forgotten.")
        m = re.match(r"^forget (?:about |that )?(?!.*\b(?:routine|correction|song|songs|app|apps)\b)(.+)$", n)
        if m:
            hit = self.find_fact(m.group(1), min_score=0.6)
            if hit is not None:
                self.store.q("DELETE FROM facts WHERE id = ?", (hit[0],))
                return ToolResult(reply=f"Okay, I've forgotten that {to_second_person(hit[1])}.")
            return None
        if re.match(r"^(?:what|when|where|who|which|how)(?:'s|\s+is|\s+are|\s+was|\s+do)?\b.*\bmy\b", n) or \
                n.startswith(("do you remember", "tell me my", "remind me what my")):
            hit = self.find_fact(n)
            if hit is not None:
                return ToolResult(reply=f"You told me that {to_second_person(hit[1])}.")
        return None

    def _name_problem(self, name: str, router: "IntentRouter") -> str:
        words = name.split()
        if not (1 <= len(words) <= 5):
            return "Routine names should be one to five words."
        m = router.match(name, allow_fuzzy=False)
        if m.intent not in {"unknown", "greeting"} and m.direct_reply is None:
            return f"\"{name}\" is already a command."
        if router.plan_chain(name) is not None:
            return f"\"{name}\" is already a command."
        return ""

    def _routines_route(self, body: str, n: str, router: "IntentRouter") -> ToolResult | None:
        m = (
            re.match(r"^(?:when(?:ever)?|if)\s+i\s+say\s+[\"']?(.+?)[\"']?(?:\s*,\s*|\s+then\s+|\s+you\s+should\s+|\s+please\s+)(?:do\s+|you\s+)?(.+)$",
                     body, re.IGNORECASE)
            or re.match(r"^(?:create|make|add|save|set\s+up)\s+(?:a\s+|new\s+)?routine\s+(?:called|named)\s+[\"']?(.+?)[\"']?\s+"
                        r"(?:that|to|which|with|for)\s+(?:will\s+)?(.+)$", body, re.IGNORECASE)
        )
        if m:
            name = _norm(m.group(1))
            steps_text = m.group(2).strip(" .")
            err = self._name_problem(name, router)
            if err:
                return ToolResult(reply=err + " Pick another routine name.", success=False)
            steps, err = self.validate_steps(router, steps_text)
            if err:
                return ToolResult(reply=err, success=False)
            self._awaiting = {"kind": "save_routine", "name": name, "steps": steps, "expires": self._clock() + 30}
            listing = ", then ".join(to_second_person(s) for s in steps)
            return ToolResult(reply=f"Save routine {name}: {listing}? Say yes to save.")
        if n in {"what routines do i have", "list my routines", "list routines", "what are my routines", "my routines"}:
            rts = self.routines()
            if not rts:
                return ToolResult(reply="You don't have routines yet. Say: when I say study mode, turn on dark mode and play lo-fi.")
            return ToolResult(reply=f"You have {len(rts)}: {', '.join(rts)}.")
        m = re.match(r"^(?:delete|remove|forget)\s+(?:the\s+|my\s+)?(?:routine\s+(.+)|(.+?)\s+routine)$", n)
        if m:
            name = (m.group(1) or m.group(2) or "").strip()
            if self.delete_routine(name):
                return ToolResult(reply=f"Deleted routine {name}.")
            return ToolResult(reply=f"I don't have a routine called {name}.", success=False)
        found = self.find_routine(body)
        if found is not None:
            return self.run_routine(router, found[0], found[1])
        return None


def build_learning_manager(cfg: Any, data_dir: Path) -> LearningManager | None:
    lc = getattr(cfg, "learning", None)
    if lc is None or not bool(getattr(lc, "enabled", True)):
        return None
    store = LearningStore(Path(data_dir) / "learning.db")
    return LearningManager(
        store,
        facts=bool(lc.facts),
        routines=bool(lc.routines),
        corrections=bool(lc.corrections),
        habits=bool(lc.habits),
        habit_min_days=int(lc.habit_min_days),
        shortcut_min_uses=int(lc.shortcut_min_uses),
    )
