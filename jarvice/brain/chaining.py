"""Phase 4a: multi-command chaining ("turn on dark mode and set brightness to 60").

The planner only *parses*: it splits an utterance on "and then" / "then" / ";" / ". " / "," / "and",
dry-runs every candidate clause through the router's strict matcher (no tools run, no fuzzy fallback)
and accepts a split only when every clause is a real, known intent. Execution, safety and reply
joining live in IntentRouter.handle_chain().

Never split:
  - compound Spotify play commands ("open Spotify and play Starboy")
  - "play ..." / "songs by ..." queries ("play Rock and Roll")
  - reminder payloads ("remind me to buy milk and eggs in 10 minutes")
  - web/Spotify searches ("search for salt and pepper")
  - commands whose own grammar uses "and" ("what are my alarms and reminders", "cancel all alarms and timers",
    "take a screenshot and save it to desktop", "download and install VLC")
  - replies to an active PendingInteraction (the caller checks this before planning)
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any, Callable

MAX_CHAIN_STEPS = 4
MAX_SEPARATORS = 8  # 2^8 segmentations at most; clause matches are memoised

# ", and then" / ", then" / ", and" / "," / ";" / ". " / " and then " / " then " / " and "
_SEP_RE = re.compile(
    r"\s*(?:[,;]|\.(?=\s))\s*(?:and\s+then\s+|and\s+|then\s+)?|\s+and\s+then\s+|\s+then\s+|\s+and\s+",
    re.IGNORECASE,
)

# Utterances that must stay a single command (checked on the normalized whole utterance).
_PROTECTED_PREFIX_RE = re.compile(
    r"^(?:play\b|songs?\s+(?:by|from|of)\b|music\s+(?:by|from|of)\b|tracks?\s+(?:by|from|of)\b|"
    r"remind\s+me\b|(?:add|set|create)\s+(?:a\s+)?reminder\b|"
    r"search\b|web\s+search\b|google\b|look\s+up\b|do\s+a\s+(?:web\s+)?search\b|"
    r"download\s+and\s+install\b)"
)
_COMPOUND_SPOTIFY_PLAY_RE = re.compile(r"^(?:.+?\s+)?spotify\b(?:\s+(?:and(?:\s+then)?|then|to|please))*\s+play\b")
_SCREENSHOT_AND_SAVE_RE = re.compile(r"^(?:take|capture|grab|snap)\s+(?:a\s+)?(?:screen\s?shot|the\s+screen)\s+and\s+save\b")
_NATURAL_AND_INTENTS = {"list_reminders", "cancel_all_reminders", "end_conversation", "exit"}

# Clause intents that never count as a valid chain step.
_INVALID_INTENTS = {
    "unknown",
    "unsupported_verb",
    "unsupported_screenshot_share",
    "greeting",
    "smalltalk",
    "identity",
    "exit",
    "end_conversation",
}

# Safe verb carry-over: "set brightness to 60 and volume to 40", "turn on dark mode and bluetooth".
_LEAD_VERB_RE = re.compile(
    r"^(turn\s+on|turn\s+off|switch\s+on|switch\s+off|turn\s+up|turn\s+down|set|enable|disable|"
    r"open|launch|start|close|mute|unmute|increase|decrease|raise|lower|reduce|boost)\b"
)
_COMMAND_FIRST_WORDS = {
    "turn", "switch", "set", "change", "put", "make", "adjust", "enable", "disable", "activate", "deactivate",
    "open", "launch", "start", "close", "quit", "kill", "exit", "force", "play", "pause", "resume", "stop",
    "skip", "next", "previous", "mute", "unmute", "increase", "decrease", "raise", "lower", "reduce", "boost",
    "dim", "brighten", "what", "whats", "how", "tell", "check", "list", "show", "cancel", "clear", "delete",
    "remove", "remind", "add", "create", "install", "download", "search", "google", "look", "take", "capture",
    "grab", "snap", "copy", "save", "lock", "sleep", "suspend", "shut", "shutdown", "power", "restart", "reboot",
    "go", "visit", "forget", "snooze", "dismiss", "get", "is", "are", "do", "louder", "quieter", "softer",
    "brighter", "dimmer", "songs", "music", "hey", "winget", "web",
}

_TOGGLE_VERBS = {"turn on", "turn off", "switch on", "switch off", "enable", "disable"}
_APP_VERBS = {"open", "launch", "start", "close"}

DESTRUCTIVE_POWER_ACTIONS = {"shutdown": "shutdown", "restart": "a restart", "sleep": "sleep"}


@dataclass(slots=True)
class ChainStep:
    text: str  # clause as executed (raw casing, verb carried if needed)
    match: Any  # IntentMatch
    carried: bool = False


@dataclass(slots=True)
class ChainPlan:
    steps: list[ChainStep]
    too_many: bool = False
    destructive_label: str | None = None
    candidates_checked: int = 0
    notes: list[str] = field(default_factory=list)


def split_clauses(body: str) -> tuple[list[str], list[str]]:
    """Split raw text into pieces and the separator strings between them (len(seps) == len(pieces) - 1)."""
    pieces: list[str] = []
    seps: list[str] = []
    pos = 0
    for m in _SEP_RE.finditer(body):
        if m.start() == 0 or m.end() >= len(body):
            continue  # leading/trailing separators are punctuation, not boundaries
        pieces.append(body[pos:m.start()])
        seps.append(m.group(0))
        pos = m.end()
    pieces.append(body[pos:])
    return [p.strip(" .,;!?") for p in pieces], seps


def destructive_label(match: Any) -> str | None:
    """Label for chain steps that must never run inside a chain (power off/restart/sleep, force close)."""
    if match.intent == "power_action":
        return DESTRUCTIVE_POWER_ACTIONS.get(str(match.args.get("action", "")))
    if match.intent == "close_app" and bool(match.args.get("force")):
        return "force close"
    return None


def is_protected_utterance(normalized: str, whole_match: Any | None) -> bool:
    if not normalized:
        return True
    if _PROTECTED_PREFIX_RE.match(normalized) or _COMPOUND_SPOTIFY_PLAY_RE.match(normalized):
        return True
    if _SCREENSHOT_AND_SAVE_RE.match(normalized):
        return True
    if whole_match is not None and whole_match.intent in _NATURAL_AND_INTENTS:
        return True
    return False


def _clause_is_valid(match: Any, normalized: str) -> bool:
    if match.intent in _INVALID_INTENTS or match.direct_reply is not None:
        return False
    if match.intent == "play_music" and not re.search(r"\b(?:play|songs?|music|tracks?)\b", normalized):
        return False  # misheard-"please" fallback is not a confident clause
    if match.intent == "set_setting" and match.args.get("action") == "clarify":
        return False  # bare "bluetooth" needs a carried verb
    return True


def plan_chain(
    raw_text: str,
    match_fn: Callable[[str], Any],
    *,
    max_steps: int = MAX_CHAIN_STEPS,
    known_app_fn: Callable[[str], bool] | None = None,
) -> ChainPlan | None:
    """Return a ChainPlan when raw_text is 2+ valid commands, else None (normal single routing).

    match_fn must be side-effect free (IntentRouter.match with allow_fuzzy=False). known_app_fn (optional)
    confirms that a carried "open X" names an installed app, so "open Notepad and blah" never becomes a chain.
    """
    from jarvice.brain.intents import normalize_text, strip_wake_prefix

    body = strip_wake_prefix(raw_text).strip()
    pieces, seps = split_clauses(body)
    if len(pieces) < 2 or any(not p for p in pieces):
        return None  # cheap exit for the common single-command turn
    normalized = normalize_text(raw_text, strip_filler_words=True)
    if is_protected_utterance(normalized, match_fn(raw_text)):
        return None

    cache: dict[str, tuple[Any, bool, str]] = {}

    def _eval(text: str) -> tuple[Any, bool, str]:
        if text not in cache:
            norm = normalize_text(text, strip_filler_words=True)
            m = match_fn(text)
            cache[text] = (m, _clause_is_valid(m, norm), norm)
        return cache[text]

    def _carry_ok(verb: str, m: Any) -> bool:
        """A carried verb may only complete the same kind of command it came from."""
        verb = " ".join(verb.split())
        if verb in _TOGGLE_VERBS:
            return m.intent in {"set_setting", "confirm_setting_fuzzy"}
        if verb in _APP_VERBS:
            if m.intent not in {"open_app", "close_app"}:
                return False
            return known_app_fn is None or bool(known_app_fn(str(m.args.get("name", ""))))
        return m.intent == "set_setting"  # set / mute / increase ... -> settings only

    def _resolve(clauses: list[str]) -> list[ChainStep] | None:
        steps: list[ChainStep] = []
        last_verb = ""
        for i, clause in enumerate(clauses):
            m, ok, norm = _eval(clause)
            carried = False
            if not ok and i > 0 and last_verb:
                first = norm.split()[0] if norm else ""
                if first not in _COMMAND_FIRST_WORDS:
                    carried_text = f"{last_verb} {clause}"
                    m2, ok2, _ = _eval(carried_text)
                    if ok2 and _carry_ok(last_verb, m2):
                        clause, m, ok, carried = carried_text, m2, True, True
            if not ok:
                return None
            verb_m = _LEAD_VERB_RE.match(normalize_text(clause, strip_filler_words=True))
            last_verb = verb_m.group(1) if verb_m else ""
            steps.append(ChainStep(text=clause, match=m, carried=carried))
        return steps

    n_sep = len(seps)
    masks: list[tuple[bool, ...]]
    if n_sep > MAX_SEPARATORS:
        masks = [tuple([True] * n_sep)]
    else:
        masks = [mask for mask in itertools.product((True, False), repeat=n_sep) if any(mask)]
    best: list[ChainStep] | None = None
    checked = 0
    for mask in masks:
        clauses: list[str] = []
        current = pieces[0]
        for cut, sep, nxt in zip(mask, seps, pieces[1:]):
            if cut:
                clauses.append(current)
                current = nxt
            else:
                current = f"{current}{sep}{nxt}"
        clauses.append(current)
        checked += 1
        steps = _resolve(clauses)
        if steps is not None and (best is None or len(steps) > len(best)):
            best = steps
    if best is None or len(best) < 2:
        return None
    plan = ChainPlan(steps=best, candidates_checked=checked)
    plan.too_many = len(best) > max_steps
    for step in best:
        label = destructive_label(step.match)
        if label is not None:
            plan.destructive_label = label
            break
    return plan


# --------------------------------------------------------------------------- reply joining


def _soft_lower(text: str) -> str:
    """Lower-case the first letter of a joined clause unless it starts with 'I' / an acronym."""
    if not text:
        return text
    first = text.split()[0]
    if first in {"I", "I'm", "I'll", "I've", "I'd"} or (len(first) > 1 and first[:2].isupper()):
        return text
    return text[0].lower() + text[1:]


def join_step_replies(parts: list[str]) -> str:
    """'Switched to dark theme.' + 'Brightness is at 60 percent.' -> 'Switched to dark theme, and brightness is at 60 percent.'"""
    clean = [" ".join(p.split()) for p in parts if p and p.strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0]
    multi_sentence = any(re.search(r"[.!?]\s+\S", p) or p.rstrip().endswith("?") for p in clean)
    if multi_sentence:
        return " ".join(p if p[-1] in ".!?" else f"{p}." for p in clean)
    stems = [p.rstrip(" .!") for p in clean]
    stems = [stems[0]] + [_soft_lower(s) for s in stems[1:]]
    if len(stems) == 2:
        return f"{stems[0]}, and {stems[1]}."
    return f"{', '.join(stems[:-1])}, and {stems[-1]}."
