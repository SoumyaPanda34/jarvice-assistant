"""Fast-path regex + strict rapidfuzz intent router and multi-turn dispatcher."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz, process

from jarvice.brain.context import (
    ConversationContext,
    FAREWELL_BYE_POOL_BOSS,
    FAREWELL_BYE_POOL_NOBOSS,
    FAREWELL_GENERAL_POOL_BOSS,
    FAREWELL_GENERAL_POOL_NOBOSS,
    FAREWELL_SLEEP_POOL_BOSS,
    FAREWELL_SLEEP_POOL_NOBOSS,
    PendingInteraction,
    WAKE_ACK_POOL,
    _WINDOW_FILLER_JUNK,
    format_boss_reply,
    retitle_reply,
    strip_boss_address,
)
from jarvice.brain.chaining import MAX_CHAIN_STEPS, ChainPlan, ChainStep, join_step_replies, plan_chain
from jarvice.brain.llm import LLMBrain, clean_llm_reply_text
from jarvice.brain.registry import ToolRegistry, ToolResult
from jarvice.logger import log_action, log_unmatched

logger = logging.getLogger(__name__)

_WAKE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay)\s+)?jarv(?:is|ice|es)\b[\s,.:!?-]*",
    re.IGNORECASE,
)

_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:can|could|would|will)\s+you(?:\s+please)?|i\s+want\s+to|please|kindly|hey|hi|"
    r"now|ok|okay|so|and|then|also|just)\s+(?=\S)",
    re.IGNORECASE,
)

_TRAILING_FILLER_RE = re.compile(
    r"\s+(?:please|for me)$",
    re.IGNORECASE,
)

_FAREWELL_STRIP_RE = re.compile(
    r"\b(?:jarvice|jarvis|jarves|hey|hi|ok|okay|please|so much|a lot|very much|buddy|for now)\b",
    re.IGNORECASE,
)

_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwhat'?s\b"), "what is"),
    (re.compile(r"\bthat'?s\b"), "that is"),
    (re.compile(r"\bit'?s\b"), "it is"),
    (re.compile(r"\bhow'?s\b"), "how is"),
    (re.compile(r"\bwho'?s\b"), "who is"),
    (re.compile(r"\bwhere'?s\b"), "where is"),
    (re.compile(r"\bhe'?s\b"), "he is"),
    (re.compile(r"\btoday'?s\b"), "today"),
    (re.compile(r"\bwhat'?re\b"), "what are"),
    (re.compile(r"\bdon'?t\b"), "do not"),
    (re.compile(r"\bcan'?t\b"), "cannot"),
    (re.compile(r"\bwon'?t\b"), "will not"),
    (re.compile(r"\bi'?m\b"), "i am"),
)

_ACTION_VERB_RE = re.compile(
    r"\b(?:open|launch|start|close|quit|kill|shut\s?down|power\s+off|restart|reboot|"
    r"sleep|suspend|lock|set|turn\s+(?:on|off)|switch\s+(?:on|off)|enable|disable|install|download|"
    r"play|pause|resume|skip)\b"
)

_UNSUPPORTED_VERB_RE = re.compile(
    r"\b(?:call|dial|ring|text|sms|message|send|email|mail|reply|navigate|directions|"
    r"order|book|buy|purchase|translate)\b"
)

_KNOWN_COMMAND_LEAD_RE = re.compile(
    r"^(?:open|launch|start|close|quit|kill|exit|shut\s?down|power\s+off|restart|reboot|"
    r"sleep|suspend|lock|pause|resume|stop|next|skip|previous|play|search|web\s+search|"
    r"google|look|screenshot|weather|battery|time|date|what|tell|check|how|who|"
    r"turn|switch|set|dim|brighten|make|mute|unmute|download|install|"
    r"call|dial|text|sms|message|send|email|mail|navigate|order|book|buy|translate|"
    r"help|cancel|forget|clear|reset|visit|go|thank|thanks|bye|goodbye|hello|hi|hey)\b"
)

_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "it",
    "are",
    "am",
    "what",
    "how",
    "who",
    "tell",
    "me",
    "my",
    "you",
    "can",
    "could",
    "would",
    "please",
    "in",
    "on",
    "for",
    "to",
    "of",
    "do",
    "i",
}

_CANCEL_WORDS = {
    "cancel",
    "never mind",
    "nevermind",
    "forget it",
    "abort",
    "stop",
    "stop that",
    "nothing",
    "no thanks",
    "no thank you",
}

_KNOWN_WEBSITES = {
    "youtube",
    "google",
    "github",
    "gmail",
    "reddit",
    "netflix",
    "chatgpt",
    "wikipedia",
}

_ORDINAL_MAP = {
    "1": 0,
    "one": 0,
    "first": 0,
    "first one": 0,
    "the first": 0,
    "the first one": 0,
    "2": 1,
    "two": 1,
    "second": 1,
    "second one": 1,
    "the second": 1,
    "the second one": 1,
    "other": 1,
    "other one": 1,
    "the other": 1,
    "the other one": 1,
    "another one": 1,
    "3": 2,
    "three": 2,
    "third": 2,
    "third one": 2,
    "the third": 2,
    "the third one": 2,
    "4": 3,
    "four": 3,
    "fourth": 3,
    "fourth one": 3,
}

_NON_CAPTURE_SCREENSHOT_WORDS_RE = re.compile(
    r"\b(?:send|share|save|copy|open|delete|show|upload|view|email|mail|text|message)\b",
    re.IGNORECASE,
)

# Canonical phrases for high-confidence (>=90) fuzzy matching with keyword overlap.
# Power commands are intentionally excluded so they use strict matching only.
_FUZZY_INTENTS: dict[str, tuple[str, dict[str, Any]]] = {
    "what is the time": ("get_time", {}),
    "what time is it": ("get_time", {}),
    "tell me the time": ("get_time", {}),
    "what is the date": ("get_date", {}),
    "what day is it": ("get_date", {}),
    "today date": ("get_date", {}),
    "tell me the date": ("get_date", {}),
    "battery percentage": ("get_battery", {}),
    "battery level": ("get_battery", {}),
    "how much battery": ("get_battery", {}),
    "check my battery": ("get_battery", {}),
    "what is the weather": ("get_weather", {}),
    "how is the weather": ("get_weather", {}),
    "take a screenshot": ("take_screenshot", {}),
    "capture the screen": ("take_screenshot", {}),
    "web search": ("web_search", {}),
    "search the web": ("web_search", {}),
    "open a website": ("open_website", {}),
    "website": ("open_website", {}),
    "what can you do": ("what_can_you_do", {}),
}


@dataclass(slots=True)
class IntentMatch:
    """Structured parse output from IntentRouter."""

    intent: str
    args: dict[str, Any] = field(default_factory=dict)
    direct_reply: str | None = None
    end_conversation: bool = False
    should_exit: bool = False


def strip_wake_prefix(text: str) -> str:
    """Remove leading 'Hey Jarvis' / 'Jarvice' wake phrase and stray leading separators."""
    cleaned = " ".join(text.strip().split())
    return _WAKE_PREFIX_RE.sub("", cleaned, count=1).lstrip(" ,.:;!?-")


def strip_fillers(text: str) -> str:
    """Strip polite conversational fillers like 'can you', 'could you', 'please', 'hey'."""
    current = text.strip()
    while True:
        updated = _LEADING_FILLER_RE.sub("", current, count=1).strip()
        updated = _TRAILING_FILLER_RE.sub("", updated).strip()
        if updated == current:
            break
        current = updated
    return current


def normalize_text(text: str, strip_filler_words: bool = True) -> str:
    """Normalize wake prefix, apostrophes, contractions, punctuation, and optional fillers."""
    unified = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    body = strip_wake_prefix(unified).lower()
    for pattern, replacement in _CONTRACTIONS:
        body = pattern.sub(replacement, body)
    body = re.sub(r"[?!,;:\"'()\[\]{}]", " ", body)
    body = re.sub(r"(?<!\w)\.(?!\w)|(?<=\w)\.(?!\w)|(?<!\w)\.(?=\w)", " ", body)
    body = body.replace("'", "")
    collapsed = " ".join(body.split())
    if strip_filler_words and collapsed:
        collapsed = strip_fillers(collapsed)
    return collapsed


def _match_farewell_kind(raw_text: str) -> str | None:
    """Detect farewell/end-conversation phrases anywhere in raw_text, ignoring names & fillers."""
    unified = (
        raw_text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .lower()
    )
    for pattern, replacement in _CONTRACTIONS:
        unified = pattern.sub(replacement, unified)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", unified)
    cleaned = _FAREWELL_STRIP_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None

    if re.search(r"\bgo to sleep\b", cleaned):
        return "sleep"
    if re.search(r"\b(?:goodbye|bye)\b", cleaned):
        return "bye"
    if re.search(r"\b(?:thank you|thanks|that is all|that is it|stop listening)\b", cleaned):
        return "general"
    return None


def _parse_pct_token(token: str) -> int | None:
    """Parse an integer percentage token (clamped to 100) or extreme keyword."""
    clean = token.strip().lower()
    if clean in {"maximum", "max", "full", "highest"}:
        return 100
    if clean in {"minimum", "min", "zero", "lowest"}:
        return 0
    if clean.isdigit():
        return min(100, int(clean))
    return None


_DEGREE_SMALL_PAT = r"a little bit|just a bit|a little|a bit|a touch|slightly|little"
_DEGREE_LARGE_PAT = r"a lot|much|way"
_DEGREE_PAT = rf"{_DEGREE_SMALL_PAT}|{_DEGREE_LARGE_PAT}"


def _parse_degree_step(deg: str | None) -> int:
    """Map comparative/degree words to fine (5%) or coarse (20%) steps, else -1."""
    if not deg:
        return -1
    clean = " ".join(deg.strip().lower().split())
    if clean in {"a lot", "much", "way"}:
        return 20
    if clean in {"a bit", "a little", "a little bit", "slightly", "just a bit", "a touch", "little", "even"}:
        return 5
    return -1


def _extract_step_from_groups(m: re.Match[str]) -> int:
    groups = m.groupdict()
    if groups.get("num"):
        return int(groups["num"])
    return _parse_degree_step(groups.get("deg") or groups.get("pre") or groups.get("post"))


def _match_level_command(
    normalized: str,
    *,
    setting: str,
    nouns_pat: str,
    up_verbs_pat: str,
    down_verbs_pat: str,
    extreme_nouns_pat: str,
) -> IntentMatch | None:
    """Uniformly match absolute, extreme, and relative up/down commands for volume & brightness."""
    pct_tok = r"(\d{1,3}(?!\d)|maximum|max|full|minimum|min|zero|lowest)(?:\s*(?:percent|%))?"
    set_verbs = r"(?:set|change|put|adjust|make|turn|reduce|lower|decrease|dim|increase|raise|boost|brighten|bring|get)"
    assign_verbs = r"(?:set|change|put|adjust|make)"
    opt_det = r"(?:(?:the|my)\s+)?"

    # 1a. "<noun> all the way up/down"
    m_all_way = re.match(
        rf"^(?:(?:set|put|turn|bring|crank|push|get)\s+)?{opt_det}(?:{nouns_pat})\s+all\s+the\s+way\s+(up|down)$",
        normalized,
    )
    if m_all_way:
        return IntentMatch(
            intent="set_setting",
            args={"setting": setting, "action": "set", "value": 100 if m_all_way.group(1) == "up" else 0},
        )

    # 1b. Explicit target value across flexible word orders
    m_abs = (
        re.match(
            rf"^{set_verbs}\s+(?:up\s+|down\s+)?{opt_det}(?:{nouns_pat})(?:\s+(?:up|down))?\s+(?:to|at|on)\s+{pct_tok}$",
            normalized,
        )
        or re.match(
            rf"^{assign_verbs}\s+{opt_det}(?:{nouns_pat})\s+{pct_tok}$",
            normalized,
        )
        or re.match(
            rf"^(?:{set_verbs}\s+(?:it|(?:the\s+)?(?:screen|display|monitor))\s+(?:(?:to|at|on)\s+)?)?"
            rf"{pct_tok}\s+(?:of\s+)?{opt_det}(?:{nouns_pat})$",
            normalized,
        )
        or re.match(
            rf"^{opt_det}(?:{nouns_pat})\s+(?:(?:to|at|on)\s+)?{pct_tok}$",
            normalized,
        )
        or re.match(
            rf"^(?:(?:set|put|turn)\s+)?(maximum|max|full|minimum|min|lowest)\s+{opt_det}(?:{extreme_nouns_pat})$",
            normalized,
        )
    )
    if m_abs:
        val = _parse_pct_token(m_abs.group(1))
        if val is not None:
            return IntentMatch(intent="set_setting", args={"setting": setting, "action": "set", "value": val})

    # 2. Direction UP (+ optional degree or "by N%")
    step_suffix = rf"(?:\s+(?:(?:by\s+)?(?P<num>\d{{1,3}}(?!\d))(?:\s*(?:percent|%))?|(?P<post>{_DEGREE_PAT})))?"
    m_up = re.match(
        rf"^(?:(?P<pre>{_DEGREE_PAT})\s+)?(?:{up_verbs_pat})\s+{opt_det}(?:{nouns_pat})(?:\s+up)?{step_suffix}$",
        normalized,
    ) or re.match(
        rf"^(?:turn\s+)?{opt_det}(?:{nouns_pat})\s+up{step_suffix}$",
        normalized,
    )
    if m_up:
        return IntentMatch(
            intent="set_setting",
            args={"setting": setting, "action": "up", "value": _extract_step_from_groups(m_up)},
        )

    # 3. Direction DOWN (+ optional degree or "by N%")
    m_down = re.match(
        rf"^(?:(?P<pre>{_DEGREE_PAT})\s+)?(?:{down_verbs_pat})\s+{opt_det}(?:{nouns_pat})(?:\s+down)?{step_suffix}$",
        normalized,
    ) or re.match(
        rf"^(?:turn\s+)?{opt_det}(?:{nouns_pat})\s+down{step_suffix}$",
        normalized,
    )
    if m_down:
        return IntentMatch(
            intent="set_setting",
            args={"setting": setting, "action": "down", "value": _extract_step_from_groups(m_down)},
        )

    return None


def _match_level_followup(normalized: str, setting: str) -> IntentMatch | None:
    """Match bare/it follow-ups when a level setting ('volume' or 'brightness') is active in memory."""
    pct_tok = r"(\d{1,3}(?!\d)|maximum|max|full|minimum|min|zero|lowest)(?:\s*(?:percent|%))?"
    step_suffix = rf"(?:\s+(?:(?:by\s+)?(?P<num>\d{{1,3}}(?!\d))(?:\s*(?:percent|%))?|(?P<post>{_DEGREE_PAT})))?"

    m_all = re.match(
        r"^(?:(?:set|make|put|turn|bring|crank|push|get)\s+it\s+)?all\s+the\s+way\s+(up|down)$",
        normalized,
    )
    if m_all:
        return IntentMatch(
            intent="set_setting",
            args={"setting": setting, "action": "set", "value": 100 if m_all.group(1) == "up" else 0},
        )

    m_abs = (
        re.match(
            rf"^(?:set|make|put|change|adjust|turn|bring|get)\s+it(?:\s+(?:up|down))?\s+(?:(?:to|at|on)\s+)?{pct_tok}$",
            normalized,
        )
        or re.match(rf"^(?:go\s+to|to|at)\s+{pct_tok}$", normalized)
        or re.match(r"^(\d{1,3}(?!\d))\s*(?:percent|%)$", normalized)
    )
    if m_abs:
        val = _parse_pct_token(m_abs.group(1))
        if val is not None:
            return IntentMatch(intent="set_setting", args={"setting": setting, "action": "set", "value": val})

    m_up = re.match(
        rf"^(?:(?P<deg>{_DEGREE_PAT}|even)\s+)?(?:more|higher|up){step_suffix}$",
        normalized,
    ) or re.match(
        rf"^(?:(?P<pre>{_DEGREE_PAT})\s+)?(?:turn\s+it\s+up|turn\s+up|increase\s+it|raise\s+it|boost\s+it"
        rf"|make\s+it\s+(?:(?:(?P<deg>{_DEGREE_PAT}|even)\s+)?(?:higher|more))){step_suffix}$",
        normalized,
    )
    if m_up:
        return IntentMatch(
            intent="set_setting",
            args={"setting": setting, "action": "up", "value": _extract_step_from_groups(m_up)},
        )

    m_down = re.match(
        rf"^(?:(?P<deg>{_DEGREE_PAT}|even)\s+)?(?:less|lower|down){step_suffix}$",
        normalized,
    ) or re.match(
        rf"^(?:(?P<pre>{_DEGREE_PAT})\s+)?(?:turn\s+it\s+down|turn\s+down|decrease\s+it|lower\s+it|reduce\s+it"
        rf"|make\s+it\s+(?:(?:(?P<deg>{_DEGREE_PAT}|even)\s+)?(?:lower|less))){step_suffix}$",
        normalized,
    )
    if m_down:
        return IntentMatch(
            intent="set_setting",
            args={"setting": setting, "action": "down", "value": _extract_step_from_groups(m_down)},
        )

    return None


def _match_phase4_command(normalized: str, body: str) -> IntentMatch | None:
    """Match strict explicit Phase 4 intents (settings, reminders/alarms/timers, winget installer)."""
    # 1. Theme (light / dark mode or theme)
    theme_obj = r"(?:windows\s+|system\s+|app\s+)?(light|dark)\s+(?:mode|theme)"
    t_on = re.match(rf"^(?:(?:turn|switch|put)\s+on|enable|activate|use)\s+(?:the\s+)?{theme_obj}$", normalized) or re.match(
        rf"^(?:switch|change|set|go)(?:\s+to)?\s+(?:the\s+)?{theme_obj}$", normalized
    ) or re.match(rf"^(?:turn|switch|put)\s+(?:the\s+)?{theme_obj}\s+on$", normalized) or re.match(
        rf"^(?:the\s+)?{theme_obj}$", normalized
    )
    if t_on:
        return IntentMatch(intent="set_setting", args={"setting": "theme", "action": t_on.group(1)})
    t_off = re.match(rf"^(?:(?:turn|switch)\s+off|disable|deactivate|exit|leave)\s+(?:the\s+)?{theme_obj}$", normalized) or re.match(
        rf"^(?:turn|switch)\s+(?:the\s+)?{theme_obj}\s+off$", normalized
    )
    if t_off:
        act = "light" if t_off.group(1) == "dark" else "dark"
        return IntentMatch(intent="set_setting", args={"setting": "theme", "action": act})

    # 2. Volume
    vol_match = _match_level_command(
        normalized,
        setting="volume",
        nouns_pat=r"(?:(?:master|system|media|pc|laptop)\s+)?(?:volume|sound|audio|loudness)",
        up_verbs_pat=r"turn\s+up|increase|raise|boost",
        down_verbs_pat=r"turn\s+down|decrease|lower|reduce",
        extreme_nouns_pat=r"(?:master\s+)?volume",
    )
    if vol_match is not None:
        return vol_match
    m_vol_up = re.match(
        rf"^(?:(?:make|turn|set)\s+(?:it|(?:the\s+)?(?:volume|sound|audio))\s+)?(?:(?P<deg>{_DEGREE_PAT}|even)\s+)?louder"
        rf"(?:\s+(?:by\s+)?(?P<num>\d{{1,3}}(?!\d))(?:\s*(?:percent|%))?)?$",
        normalized,
    ) or re.match(rf"^(?:(?P<deg>{_DEGREE_PAT})\s+)?more\s+(?:volume|sound)$", normalized)
    if m_vol_up:
        return IntentMatch(
            intent="set_setting",
            args={"setting": "volume", "action": "up", "value": _extract_step_from_groups(m_vol_up)},
        )
    m_vol_down = re.match(
        rf"^(?:(?:make|turn|set)\s+(?:it|(?:the\s+)?(?:volume|sound|audio))\s+)?(?:(?P<deg>{_DEGREE_PAT}|even)\s+)?(?:quieter|softer)"
        rf"(?:\s+(?:by\s+)?(?P<num>\d{{1,3}}(?!\d))(?:\s*(?:percent|%))?)?$",
        normalized,
    ) or re.match(rf"^(?:(?P<deg>{_DEGREE_PAT})\s+)?less\s+(?:volume|sound)$", normalized)
    if m_vol_down:
        return IntentMatch(
            intent="set_setting",
            args={"setting": "volume", "action": "down", "value": _extract_step_from_groups(m_vol_down)},
        )
    if re.match(r"^mute(?:\s+(?:the\s+)?(?:volume|sound|audio|system|laptop|pc))?$", normalized):
        return IntentMatch(intent="set_setting", args={"setting": "volume", "action": "mute"})
    if re.match(r"^unmute(?:\s+(?:the\s+)?(?:volume|sound|audio|system|laptop|pc))?$", normalized):
        return IntentMatch(intent="set_setting", args={"setting": "volume", "action": "unmute"})
    if normalized in {"what is the volume", "check volume", "volume level", "volume", "change volume", "change the volume", "set volume"}:
        act = "get" if normalized.startswith(("what ", "check ", "volume level")) else "clarify"
        return IntentMatch(intent="set_setting", args={"setting": "volume", "action": act})

    # 3. Brightness
    bri_match = _match_level_command(
        normalized,
        setting="brightness",
        nouns_pat=r"(?:(?:screen|display|monitor)\s+)?brightness",
        up_verbs_pat=r"turn\s+up|increase|raise|boost|brighten",
        down_verbs_pat=r"turn\s+down|decrease|lower|reduce|dim",
        extreme_nouns_pat=r"(?:screen\s+|display\s+)?brightness",
    )
    if bri_match is not None:
        return bri_match
    m_bri_up = (
        re.match(
            rf"^(?:(?:make|turn|set)\s+(?:it|(?:the\s+)?(?:screen|display|monitor|brightness))\s+)?(?:(?P<deg>{_DEGREE_PAT}|even)\s+)?brighter"
            rf"(?:\s+(?:by\s+)?(?P<num>\d{{1,3}}(?!\d))(?:\s*(?:percent|%))?)?$",
            normalized,
        )
        or re.match(
            rf"^(?:(?P<pre>{_DEGREE_PAT})\s+)?brighten(?:\s+up)?(?:\s+(?:the\s+)?(?:screen|display|monitor|it|brightness))?"
            rf"(?:\s+(?:(?:by\s+)?(?P<num>\d{{1,3}}(?!\d))(?:\s*(?:percent|%))?|(?P<post>{_DEGREE_PAT})))?$",
            normalized,
        )
        or re.match(rf"^(?:(?P<deg>{_DEGREE_PAT})\s+)?more\s+brightness$", normalized)
    )
    if m_bri_up:
        return IntentMatch(
            intent="set_setting",
            args={"setting": "brightness", "action": "up", "value": _extract_step_from_groups(m_bri_up)},
        )
    m_bri_down = (
        re.match(
            rf"^(?:(?:make|turn|set)\s+(?:it|(?:the\s+)?(?:screen|display|monitor|brightness))\s+)?(?:(?P<deg>{_DEGREE_PAT}|even)\s+)?dimmer"
            rf"(?:\s+(?:by\s+)?(?P<num>\d{{1,3}}(?!\d))(?:\s*(?:percent|%))?)?$",
            normalized,
        )
        or re.match(
            rf"^(?:(?P<pre>{_DEGREE_PAT})\s+)?dim(?:\s+down)?(?:\s+(?:the\s+)?(?:screen|display|monitor|it))?"
            rf"(?:\s+(?:(?:by\s+)?(?P<num>\d{{1,3}}(?!\d))(?:\s*(?:percent|%))?|(?P<post>{_DEGREE_PAT})))?$",
            normalized,
        )
        or re.match(rf"^(?:(?P<deg>{_DEGREE_PAT})\s+)?less\s+brightness$", normalized)
    )
    if m_bri_down:
        return IntentMatch(
            intent="set_setting",
            args={"setting": "brightness", "action": "down", "value": _extract_step_from_groups(m_bri_down)},
        )
    if normalized in {"what is the brightness", "check brightness", "brightness level", "brightness", "change brightness", "change the brightness"}:
        act = "get" if normalized.startswith(("what ", "check ", "brightness level")) else "clarify"
        return IntentMatch(intent="set_setting", args={"setting": "brightness", "action": act})

    # 4. Wi-Fi, Bluetooth, Airplane mode, Hotspot, Battery saver (with broad synonyms)
    radio_specs: tuple[tuple[str, str], ...] = (
        ("wifi", r"(?:wi[\s-]?fi|wifi|wireless(?:\s+(?:internet|network|lan|connection|mode))?)"),
        ("bluetooth", r"bluetooth(?:\s+(?:mode|radio|connection))?"),
        ("airplane", r"(?:airplane|aeroplane|flight)(?:\s+mode)?"),
        ("hotspot", r"(?:(?:mobile|personal|wi[\s-]?fi)\s+)?hotspot|(?:mobile\s+)?tethering"),
        (
            "battery_saver",
            r"(?:battery\s+saver|battery\s+safer|battery\s+saving|power\s+saving|power\s+saver|"
            r"energy\s+saver)(?:\s+mode)?",
        ),
    )
    for setting_name, pat in radio_specs:
        if (
            re.match(rf"^(?:turn\s+on|enable|switch\s+on|activate|start|put\s+on|use)\s+(?:the\s+)?{pat}$", normalized)
            or re.match(rf"^(?:turn|switch|put)\s+(?:the\s+)?{pat}\s+on$", normalized)
            or re.match(rf"^(?:the\s+)?{pat}\s+on$", normalized)
        ):
            return IntentMatch(intent="set_setting", args={"setting": setting_name, "action": "on"})
        if (
            re.match(rf"^(?:turn\s+off|disable|switch\s+off|deactivate|stop|exit)\s+(?:the\s+)?{pat}$", normalized)
            or re.match(rf"^(?:turn|switch|put)\s+(?:the\s+)?{pat}\s+off$", normalized)
            or re.match(rf"^(?:the\s+)?{pat}\s+off$", normalized)
        ):
            return IntentMatch(intent="set_setting", args={"setting": setting_name, "action": "off"})
        if re.match(rf"^(?:the\s+)?{pat}$", normalized):
            return IntentMatch(intent="set_setting", args={"setting": setting_name, "action": "clarify"})

    # 5. Alarms, Timers & Reminders
    snooze_m = re.match(r"^snooze(?:\s+(?:for\s+)?(\d{1,3})\s*(?:minutes?|mins?)?)?$", normalized)
    if snooze_m:
        mins = int(snooze_m.group(1)) if snooze_m.group(1) else 5
        return IntentMatch(intent="snooze_alarm", args={"minutes": mins})

    if re.match(r"^(?:stop|dismiss|turn\s+off)\s+(?:the\s+)?(?:alarm|timer|reminder)$", normalized) or normalized in {
        "dismiss alarm",
        "stop ringing",
    }:
        return IntentMatch(intent="stop_alarm")

    list_m = re.match(
        r"^(?:what\s+(?:are|do\s+i\s+have\s+for)|list|show|check)(?:\s+all)?(?:\s+my)?\s+(alarms?|reminders?|timers?)"
        r"(?:\s+(?:and|or)\s+(?:alarms?|reminders?|timers?))?$",
        normalized,
    )
    if list_m or re.match(r"^what\s+(?:alarms?|reminders?|timers?)\s+do\s+i\s+have$", normalized):
        noun = (list_m.group(1) if list_m else normalized).lower()
        kfilter = "" if "and" in normalized else ("alarm" if "alarm" in noun else ("timer" if "timer" in noun else "reminder"))
        if "what are my alarms" in normalized or "what are my reminders" in normalized:
            kfilter = "alarm" if "alarm" in normalized and "reminder" not in normalized else ("reminder" if "reminder" in normalized and "alarm" not in normalized else "")
        return IntentMatch(intent="list_reminders", args={"kind_filter": kfilter})

    cancel_all_m = re.match(
        r"^(?:cancel|clear|delete|remove)\s+all(?:\s+my)?\s+(alarms?|reminders?|timers?)"
        r"(?:\s+and\s+(?:alarms?|reminders?|timers?))?$",
        normalized,
    )
    if cancel_all_m:
        noun = cancel_all_m.group(1).lower()
        kfilter = "" if " and " in normalized else ("alarm" if "alarm" in noun else ("timer" if "timer" in noun else "reminder"))
        return IntentMatch(intent="cancel_all_reminders", args={"kind_filter": kfilter})

    cancel_one_m = re.match(
        r"^(?:cancel|clear|delete|remove)\s+(?:the\s+|my\s+)?(.+?)\s+(alarm|timer|reminder)$",
        normalized,
    ) or re.match(
        r"^(?:cancel|clear|delete|remove)\s+(?:the\s+|my\s+)?(alarm|timer|reminder)(?:\s+(?:for|at|to)\s+(.+))?$",
        normalized,
    )
    if cancel_one_m:
        g1, g2 = cancel_one_m.group(1), (cancel_one_m.group(2) or "")
        if g1 in {"alarm", "timer", "reminder"}:
            kind_f, q_txt = g1, g2
        else:
            kind_f, q_txt = g2, g1
        return IntentMatch(intent="cancel_reminder", args={"query": q_txt.strip(), "kind_filter": kind_f})

    alarm_m = re.match(r"^(?:set|add|create)\s+(?:an\s+)?alarm(?:\s+(?:for|at)\s+(.+))?$", normalized)
    if alarm_m:
        return IntentMatch(intent="set_alarm", args={"when": (alarm_m.group(1) or "").strip()})

    timer_m = re.match(r"^(?:set|start|add)\s+(?:a\s+)?timer(?:\s+(?:for|in)\s+(.+))?$", normalized) or re.match(
        r"^timer\s+(?:for\s+)?(\d+.+)$", normalized
    )
    if timer_m:
        return IntentMatch(intent="set_timer", args={"duration": (timer_m.group(1) or "").strip()})

    rem_m1 = re.match(r"^(?:remind\s+me|add\s+(?:a\s+)?reminder)\s+to\s+(.+?)\s+((?:in|at|for|tomorrow)\b.+)$", normalized)
    if rem_m1:
        return IntentMatch(
            intent="set_reminder",
            args={"text": _preserve_target_casing(body, rem_m1.group(1).strip()), "when": rem_m1.group(2).strip()},
        )
    rem_m2 = re.match(r"^remind\s+me\s+((?:in|at|tomorrow)\b.+?)\s+to\s+(.+)$", normalized)
    if rem_m2:
        return IntentMatch(
            intent="set_reminder",
            args={"text": _preserve_target_casing(body, rem_m2.group(2).strip()), "when": rem_m2.group(1).strip()},
        )
    rem_m3 = re.match(r"^(?:remind\s+me(?:\s+to\s+(.+))?|add\s+(?:a\s+)?reminder(?:\s+to\s+(.+))?)$", normalized)
    if rem_m3:
        txt = (rem_m3.group(1) or rem_m3.group(2) or "").strip()
        return IntentMatch(intent="set_reminder", args={"text": _preserve_target_casing(body, txt) if txt else "", "when": ""})

    # 6. Winget app installer (never captures "play ..." or "open ...")
    inst_m = re.match(r"^(?:(?:download\s+(?:and\s+)?)|winget\s+)?install(?:ed)?\s+(.+)$", normalized)
    if inst_m:
        target = _preserve_target_casing(body, inst_m.group(1).strip())
        return IntentMatch(intent="install_app", args={"name": target})
    if normalized in {"install", "install app", "install an app", "install software"}:
        return IntentMatch(intent="install_app", args={"name": ""})

    return None


def _phonetic_setting_word(word: str) -> str:
    """Reduce a word to a spoken consonant skeleton (voiced/unvoiced b/p/v/f, c/k/q, d/t, s/z)."""
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    if not w:
        return ""
    w = re.sub(r"^wh", "w", w)
    w = w.replace("ph", "f").replace("gh", "").replace("kn", "n").replace("wr", "r")
    w = w.replace("ck", "k").replace("qu", "kw").replace("x", "ks")
    w = w.replace("c", "k").replace("q", "k")
    w = w.replace("v", "b").replace("p", "b").replace("f", "b")
    w = w.replace("z", "s").replace("d", "t").replace("j", "g")
    first = w[0]
    rest = re.sub(r"[aeiouyhw]", "", w[1:])
    sk = first + rest
    return re.sub(r"(.)\1+", r"\1", sk)


def _phonetic_setting_phrase(text: str) -> str:
    tokens = [_phonetic_setting_word(tok) for tok in text.lower().split()]
    return " ".join(tok for tok in tokens if tok)


_SETTING_FUZZY_CATALOG: tuple[tuple[str, str, str | None, tuple[str, ...]], ...] = (
    (
        "battery_saver",
        "battery saver",
        None,
        ("battery saver", "battery saver mode", "power saving", "power saving mode", "power saver", "energy saver"),
    ),
    ("wifi", "Wi-Fi", None, ("wifi", "wi fi", "wireless")),
    ("bluetooth", "Bluetooth", None, ("bluetooth",)),
    ("hotspot", "mobile hotspot", None, ("hotspot", "mobile hotspot", "tethering")),
    ("airplane", "airplane mode", None, ("airplane mode", "flight mode", "aeroplane mode")),
    ("theme", "dark theme", "dark", ("dark mode", "dark theme")),
    ("theme", "light theme", "light", ("light mode", "light theme")),
)
_SETTING_MODIFIER_STOP = {"mode", "theme", "a", "the"}
_SETTING_QUALIFIER_MISHEARS = {
    "model": "mode", "models": "mode", "modal": "mode", "mod": "mode", "mood": "mode",
    "mold": "mode", "modes": "mode", "themes": "theme", "theam": "theme",
}


def _fuzzy_match_toggle_setting(
    target: str,
    want_on: bool,
    *,
    cutoff: float = 74.0,
) -> tuple[str, str, str] | None:
    """Fuzzy+phonetic match for garbled 'turn on/off/enable/disable/switch to <phrase>' -> (setting, label, action).

    'switch to <phrase>' is passed with want_on=True (e.g. 'switch to light model' -> light theme).
    """
    q_clean = " ".join(re.sub(r"[^a-z0-9\s]", " ", target.lower()).split())
    if not q_clean:
        return None
    # Common Whisper mishears of the trailing qualifier ("light model" -> "light mode").
    q_clean = " ".join(_SETTING_QUALIFIER_MISHEARS.get(w, w) for w in q_clean.split())
    q_mod = " ".join(w for w in q_clean.split() if w not in _SETTING_MODIFIER_STOP)
    if not q_mod:
        return None
    qp_full = _phonetic_setting_phrase(q_clean).replace(" ", "")
    qp_mod = _phonetic_setting_phrase(q_mod).replace(" ", "")
    if not qp_mod:
        return None

    best_score = 0.0
    best_hit: tuple[str, str, str] | None = None
    for setting_key, label, theme_target, aliases in _SETTING_FUZZY_CATALOG:
        for alias in aliases:
            a_mod = " ".join(w for w in alias.split() if w not in _SETTING_MODIFIER_STOP)
            if not a_mod:
                continue
            ap_full = _phonetic_setting_phrase(alias).replace(" ", "")
            ap_mod = _phonetic_setting_phrase(a_mod).replace(" ", "")
            s_text = float(fuzz.ratio(q_mod, a_mod))
            s_phon = float(fuzz.ratio(qp_mod, ap_mod))
            s_full = float(fuzz.ratio(qp_full, ap_full))
            score = max(0.75 * s_text + 0.25 * s_phon, 0.70 * s_phon + 0.30 * s_full)
            if score > best_score:
                best_score = score
                if theme_target is not None:
                    action = theme_target if want_on else ("light" if theme_target == "dark" else "dark")
                else:
                    action = "on" if want_on else "off"
                best_hit = (setting_key, label, action)

    if best_hit is not None and best_score >= cutoff:
        return best_hit
    return None


def _content_keywords(normalized: str) -> set[str]:
    """Return meaningful non-stopword tokens for fuzzy-match verification."""
    return {tok for tok in normalized.split() if tok not in _STOPWORDS and len(tok) >= 2}


def _preserve_target_casing(raw_body: str, target_lower: str) -> str:
    """Recover original capitalization & punctuation (e.g. 'WhatsApp', 'self-aware') when present."""
    clean_body = raw_body.strip(" .,!?")
    idx = clean_body.lower().find(target_lower)
    if idx != -1:
        return clean_body[idx : idx + len(target_lower)].strip()
    words = target_lower.split()
    if words:
        pattern = r"\W+".join(re.escape(w) for w in words)
        m = re.search(pattern, clean_body, flags=re.IGNORECASE)
        if m:
            return m.group(0).strip()
    return target_lower


def _parse_play_args(raw_music: str, original_body: str) -> dict[str, Any]:
    """Parse optional 'on youtube', 'on spotify', artist requests, and 'by <artist>' from a play query."""
    cleaned = raw_music.strip()
    force_youtube = False
    yt_suffix = re.search(r"(?:^|\s+)(?:on|in)\s+youtube$", cleaned, flags=re.IGNORECASE)
    if yt_suffix:
        force_youtube = True
        cleaned = cleaned[: yt_suffix.start()].strip()
    sp_suffix = re.search(r"(?:^|\s+)(?:on|in)\s+spotify$", cleaned, flags=re.IGNORECASE)
    if sp_suffix:
        cleaned = cleaned[: sp_suffix.start()].strip()
    if cleaned.strip(" .,!?\"'").lower() == "spotify":
        cleaned = ""  # "play spotify" / "play in spotify": no song named -> "Which song?"

    # Explicit artist requests: "any/some <artist> song(s)", "something by <artist>", "songs by <artist>"
    explicit_artist_patterns = (
        r"^(?:any|some|a|the)?\s*(?:song|songs|music|track|tracks|something)\s+(?:by|from|of)\s+(.+)$",
        r"^(?:songs|music|tracks)\s+(?:by|from|of)\s+(.+)$",
        r"^(?:any|some)\s+(.+?)\s+(?:song|songs|music|track|tracks)$",
    )
    for pat in explicit_artist_patterns:
        am = re.match(pat, cleaned, flags=re.IGNORECASE)
        if am:
            art_raw = am.group(1).strip(" .,!?\"'")
            if art_raw:
                return {
                    "query": "",
                    "artist": _preserve_target_casing(original_body, art_raw),
                    "artist_request": True,
                    "force_youtube": force_youtube,
                }

    some_only = re.match(r"^(?:any|some)\s+(.+)$", cleaned, flags=re.IGNORECASE)
    if some_only:
        tail = some_only.group(1).strip(" .,!?\"'")
        if tail.lower() not in {"music", "song", "songs", "tunes", "track", "tracks", "thing", "anything"}:
            return {
                "query": "",
                "artist": _preserve_target_casing(original_body, tail),
                "artist_request": True,
                "force_youtube": force_youtube,
            }

    artist: str | None = None
    by_match = re.match(r"^(.+?)\s+by\s+(.+)$", cleaned, flags=re.IGNORECASE)
    if by_match:
        song_part = by_match.group(1).strip()
        artist_part = by_match.group(2).strip()
        if song_part.lower() not in {
            "a song",
            "some music",
            "music",
            "song",
            "songs",
            "a track",
            "track",
            "tracks",
            "something",
            "any song",
            "any songs",
            "some songs",
        }:
            cleaned = song_part
            artist = _preserve_target_casing(original_body, artist_part)

    preserved = _preserve_target_casing(original_body, cleaned) if cleaned else ""
    args: dict[str, Any] = {"query": preserved, "force_youtube": force_youtube}
    if artist:
        args["artist"] = artist
    return args


_LETTER_NAME_MAP: dict[str, str] = {
    "es": "s",
    "esse": "s",
    "ess": "s",
    "zed": "z",
    "zee": "z",
    "jay": "j",
    "ay": "a",
    "bee": "b",
    "cee": "c",
    "dee": "d",
    "ee": "e",
    "ef": "f",
    "eff": "f",
    "gee": "g",
    "aitch": "h",
    "eye": "i",
    "kay": "k",
    "el": "l",
    "em": "m",
    "en": "n",
    "oh": "o",
    "pea": "p",
    "pee": "p",
    "cue": "q",
    "ar": "r",
    "tea": "t",
    "tee": "t",
    "you": "u",
    "vee": "v",
    "ex": "x",
    "why": "y",
}


def _collapse_spelled_letters(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = cleaned.split()
    out: list[str] = []
    for tok in tokens:
        mapped = _LETTER_NAME_MAP.get(tok)
        if mapped:
            out.append(mapped)
        else:
            out.append(tok)
    return "".join(out)


def _matches_short_or_spelled_artist(answer: str, options: list[str]) -> str | None:
    """Match letter-spelled / phonetic short artist answers ('S J', 'S Z A', 'esse' -> 'SZA')."""
    ans_norm = re.sub(r"^(?:by|from|the)\s+", "", answer.strip(), flags=re.IGNORECASE).strip()
    ans_norm = re.sub(r"^(?:the)\s+", "", ans_norm, flags=re.IGNORECASE).strip()
    collapsed = _collapse_spelled_letters(ans_norm)
    if not collapsed or len(collapsed) > 6 or len(ans_norm.split()) > 4:
        return None

    hits: list[tuple[float, str]] = []
    for opt in options:
        opt_alpha = re.sub(r"[^a-z0-9]", "", opt.lower())
        if not opt_alpha or len(opt_alpha) > 6:
            continue
        if collapsed == opt_alpha:
            return opt
        sim = float(fuzz.ratio(collapsed, opt_alpha))
        if sim >= 65.0:
            hits.append((sim, opt))
            continue
        # Whisper acronym / spoken initialism confusion (e.g. "S.J." / "S J" -> "SZA", "esse" -> "SZA")
        if len(opt_alpha) <= 4 and collapsed[0] == opt_alpha[0]:
            if len(collapsed) == 1 or (
                2 <= len(collapsed) <= 4
                and any(ch in opt_alpha for ch in ("z", "x", "q", "j", "g", "c", "s"))
                and sim >= 35.0
            ):
                hits.append((max(sim, 60.0), opt))

    if len(hits) == 1:
        return hits[0][1]
    if len(hits) > 1:
        hits.sort(reverse=True)
        if hits[0][0] >= hits[1][0] + 10.0:
            return hits[0][1]
    return None


# Pre-Phase-4.5 acks: still rejected as "Which song?" answers (users may say them back).
_LEGACY_WAKE_ACKS: tuple[str, ...] = ("Ah-ha?", "Mm-hm?", "Yes?", "I'm listening.", "Ahh, yes?", "Hmm?")

_BARE_SPOTIFY_RE = re.compile(
    r"^(?:(?:in|on|at|to|into|onto|from|with|via|using|inside|the|please|my)\s+)*spotify(?:\s+(?:please|app|now))*$"
)


def is_bare_spotify_mention(text: str) -> bool:
    """True for 'in Spotify' / 'on Spotify' / 'Spotify' alone: names the app but no song or command verb."""
    norm = normalize_text(text, strip_filler_words=True)
    return bool(norm) and bool(_BARE_SPOTIFY_RE.match(norm))


def _is_youtube_confirm_affirmative(normalized: str) -> bool:
    has_no = bool(re.search(r"\b(?:no|nope|nah|dont|do not|cancel)\b", normalized))
    if has_no:
        return False
    if normalized in {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "ok",
        "okay",
        "please do",
        "yes please",
        "sure please",
        "try youtube",
        "open youtube",
        "youtube",
        "you tube",
        "your tube",
        "yes youtube",
        "play on youtube",
        "play it on youtube",
    }:
        return True
    return bool(re.search(r"\b(?:you\s*tube|your\s*tube|u\s*tube)\b", normalized))


_PAUSE_LISTENING_RE = re.compile(
    r"^(?:(?:jarvis|jarvice)\s+)?(?:pause|mute)\s+(?:the\s+)?(?:listening|wake\s+word)(?:\s+(?:for\s+now|please))?$"
)
_RESUME_LISTENING_RE = re.compile(
    r"^(?:(?:jarvis|jarvice)\s+)?(?:resume|unpause|unmute)\s+(?:the\s+)?(?:listening|wake\s+word)(?:\s+please)?$"
    r"|^(?:(?:jarvis|jarvice)\s+)?start\s+listening\s+again$"
)

_LLM_FORBIDDEN_INTENTS: frozenset[str] = frozenset({
    "pause_listening",
    "resume_listening",
    "power_action",
    "close_app",
    "install_app",
    "cancel_all_reminders",
    "cancel_reminder",
    "forget_app_choices",
    "forget_song_memory",
    "stop_alarm",
    "snooze_alarm",
    "confirm_setting_fuzzy",
})

_LLM_FORBIDDEN_SETTINGS: frozenset[str] = frozenset({
    "wifi",
    "bluetooth",
    "airplane",
    "airplane_mode",
    "hotspot",
    "battery_saver",
})

_LLM_COMMAND_CUES: dict[str, tuple[str, ...]] = {
    "volume": ("volume", "sound", "loud", "louder", "quiet", "quieter", "mute", "unmute", "hear"),
    "brightness": ("bright", "brightness", "brighter", "dim", "dimmer", "dark", "darker", "light", "screen"),
    "theme": ("dark", "light", "theme", "mode"),
    "music": ("play", "song", "music", "listen", "track", "pause", "resume", "next", "previous", "skip"),
    "reminders": ("wake", "alarm", "timer", "remind", "reminder", "minutes", "hours"),
    "weather": ("weather", "rain", "temperature", "hot", "cold", "forecast"),
    "info": ("time", "date", "day", "battery", "charge"),
    "apps_sites": ("open", "launch", "start", "visit", "website"),
    "search": ("search", "look", "google", "find"),
    "screenshot": ("screenshot", "screen", "capture"),
}


def _llm_command_family(match: IntentMatch) -> str | None:
    intent = match.intent
    if intent == "set_setting":
        setting = str(match.args.get("setting", "")).lower()
        if setting in {"volume", "brightness", "theme"}:
            return setting
        return None
    if intent in {"play_music", "media_control", "next_music_result"}:
        return "music"
    if intent in {"set_alarm", "set_timer", "add_reminder", "list_alarms", "list_reminders"}:
        return "reminders"
    if intent == "get_weather":
        return "weather"
    if intent in {"get_time", "get_date", "get_battery"}:
        return "info"
    if intent in {"open_app", "open_website"}:
        return "apps_sites"
    if intent == "web_search":
        return "search"
    if intent in {
        "take_screenshot",
        "save_screenshot",
        "copy_screenshot",
        "open_screenshot",
        "open_screenshots_folder",
    }:
        return "screenshot"
    return None


def _is_llm_command_grounded(utterance: str, match: IntentMatch) -> bool:
    """Require at least one lower-case word or prefix cue match between current utterance and command family."""
    family = _llm_command_family(match)
    if family is None:
        return True
    cues = _LLM_COMMAND_CUES[family]
    words = re.findall(r"[a-z0-9']+", (utterance or "").lower())
    return any(w == cue or w.startswith(cue) for w in words for cue in cues)


class IntentRouter:
    """Fast-path regex + high-threshold rapidfuzz router with once-per-conversation boss phrasing."""

    def __init__(
        self,
        registry: ToolRegistry,
        context: ConversationContext | None = None,
        user_title: str = "boss!",
        fuzzy_cutoff: float = 90.0,
        llm_brain: LLMBrain | None = None,
    ) -> None:
        self.registry = registry
        self.context = context or ConversationContext()
        self.user_title = user_title
        self.fuzzy_cutoff = fuzzy_cutoff
        self.llm_brain = llm_brain
        self.learning = None  # Phase 8 LearningManager (set by build_router)
        self._last_routed_intent = ""
        self.last_timing: dict[str, float] = {"match_s": 0.0, "tool_s": 0.0}
        self.last_chain: dict[str, Any] | None = None
        self.last_llm: dict[str, Any] | None = None

    def format_reply(self, text: str, keep_boss: bool = False) -> str:
        """Apply per-conversation 'boss' rule (first reply or errors/dangerous confirmations only)."""
        include_boss = self.context.should_address_boss(force_keep=keep_boss)
        return format_boss_reply(text, self.user_title, include_boss=include_boss)

    def retitle(self, text: str) -> str:
        """Pool/fixed lines written with 'boss' -> configured user title (no-op for 'boss!')."""
        return retitle_reply(text, self.user_title)

    def _pick_farewell_reply(self, kind: str) -> str:
        return self.retitle(self._pick_farewell_reply_raw(kind))

    def _pick_farewell_reply_raw(self, kind: str) -> str:
        include_boss = self.context.should_address_boss()
        if kind == "sleep":
            pool = FAREWELL_SLEEP_POOL_BOSS if include_boss else FAREWELL_SLEEP_POOL_NOBOSS
            return self.context.picker.pick(f"farewell_sleep_{include_boss}", pool)
        if kind == "bye":
            pool = FAREWELL_BYE_POOL_BOSS if include_boss else FAREWELL_BYE_POOL_NOBOSS
            return self.context.picker.pick(f"farewell_bye_{include_boss}", pool)
        pool = FAREWELL_GENERAL_POOL_BOSS if include_boss else FAREWELL_GENERAL_POOL_NOBOSS
        return self.context.picker.pick(f"farewell_general_{include_boss}", pool)

    def _fuzzy_fallback(self, normalized: str) -> IntentMatch | None:
        if len(normalized) < 4:
            return None
        user_keywords = _content_keywords(normalized)
        if not user_keywords:
            return None

        has_non_capture_ss = bool(
            re.search(r"\bscreen\s?shots?\b", normalized) and _NON_CAPTURE_SCREENSHOT_WORDS_RE.search(normalized)
        )
        candidates = process.extract(
            normalized,
            list(_FUZZY_INTENTS.keys()),
            scorer=fuzz.token_sort_ratio,
            score_cutoff=self.fuzzy_cutoff,
            limit=3,
        )
        for phrase, _score, _ in candidates:
            phrase_keywords = _content_keywords(phrase)
            if user_keywords & phrase_keywords:
                intent, args = _FUZZY_INTENTS[phrase]
                if intent == "take_screenshot" and has_non_capture_ss:
                    continue
                return IntentMatch(intent=intent, args=dict(args))
        return None

    def _alarm_is_ringing(self) -> bool:
        """True while a reminder/alarm/timer is actively ringing (stop_alarm tool bound to ReminderManager)."""
        if not self.registry.is_registered("stop_alarm"):
            return False
        spec = self.registry._tools.get("stop_alarm") if hasattr(self.registry, "_tools") else None
        rem_mgr = getattr(getattr(spec, "handler", None), "__self__", None)
        try:
            return bool(rem_mgr is not None and getattr(rem_mgr, "is_ringing", lambda: False)())
        except Exception:
            return False

    def match(self, raw_text: str, *, allow_fuzzy: bool = True) -> IntentMatch:
        """Parse normalized text into a structured IntentMatch without executing tools.

        allow_fuzzy=False skips the rapidfuzz phrase fallback (strict dry-run used by command chaining).
        """
        body = strip_wake_prefix(raw_text)
        raw_lower_no_fill = normalize_text(raw_text, strip_filler_words=False)
        normalized = normalize_text(raw_text, strip_filler_words=True)

        if not raw_lower_no_fill:
            return IntentMatch(intent="greeting", direct_reply=f"Yes, {self.user_title.rstrip('!')}?")

        if normalized in {"quit", "exit", "exit jarvice", "quit jarvice"}:
            return IntentMatch(
                intent="exit",
                direct_reply="Standing by whenever you need me, boss!",
                end_conversation=True,
                should_exit=True,
            )

        # (0) RINGING ALARM/TIMER: "stop", "stop ..." (trailing mic pickup), "stop alarm/timer", "dismiss ..."
        if self._alarm_is_ringing() and (
            re.match(r"^(?:stop|dismiss)\b", normalized)
            or normalized in {"turn it off", "shut it off", "shut up", "enough", "ok stop", "okay stop"}
        ):
            return IntentMatch(intent="stop_alarm")

        # (a0) PHASE 7 PAUSE / RESUME LISTENING (strict phrases only; never reachable from the LLM path)
        if _PAUSE_LISTENING_RE.match(normalized):
            return IntentMatch(intent="pause_listening")
        if _RESUME_LISTENING_RE.match(normalized):
            return IntentMatch(intent="resume_listening")

        # (a) END-CONVERSATION
        farewell_kind = _match_farewell_kind(raw_text)
        if farewell_kind is not None:
            return IntentMatch(
                intent="end_conversation",
                args={"farewell_kind": farewell_kind},
                end_conversation=True,
            )

        # (b) KNOWN SETTINGS (real synonyms only, never hijacked by apps or song search)
        p4_cmd = _match_phase4_command(normalized, body)
        if p4_cmd is not None:
            return p4_cmd

        # (b2) CONTEXT LEVEL FOLLOW-UP ("turn it up", "make it 80", "go to 90", "a bit more")
        if (
            self.context.last_level_setting in {"brightness", "volume"}
            and not self.context.has_active_pending()
        ):
            lvl_followup = _match_level_followup(normalized, self.context.last_level_setting)
            if lvl_followup is not None:
                return lvl_followup

        # (c) POWER COMMANDS (strict exact phrasings only, never fuzzy matched)
        if re.match(
            r"^(?:shut\s?down|power off|turn off)(?: (?:the )?(?:pc|laptop|computer|system|windows))?$",
            normalized,
        ):
            return IntentMatch(intent="power_action", args={"action": "shutdown"})
        if re.match(
            r"^(?:restart|reboot)(?: (?:the )?(?:pc|laptop|computer|system|windows))?$",
            normalized,
        ):
            return IntentMatch(intent="power_action", args={"action": "restart"})
        if re.match(
            r"^(?:sleep|suspend|sleep mode|put (?:the )?(?:pc|laptop|computer|system) (?:(?:in|into|to) )?sleep(?: mode)?)$",
            normalized,
        ):
            return IntentMatch(intent="power_action", args={"action": "sleep"})
        if re.match(
            r"^lock(?: (?:the )?(?:screen|laptop|pc|computer|windows))?$",
            normalized,
        ):
            return IntentMatch(intent="power_action", args={"action": "lock"})

        # (d) MEMORY FORGET & WEBSITES
        if re.match(r"^(?:forget|clear|reset)\s+(?:my\s+)?app\s+choices?$", normalized):
            return IntentMatch(intent="forget_app_choices")

        if re.match(r"^(?:forget|clear|reset)\s+(?:my\s+)?(?:song|songs|music)\s+memory$", normalized):
            return IntentMatch(intent="forget_song_memory")

        if re.match(r"^(?:(?:open|visit|go to) )?(?:a )?website$", normalized):
            return IntentMatch(intent="open_website", args={})

        site_explicit_match = re.match(
            r"^(?:open|visit|go to) (?:website |site )?([a-z0-9-]+(?:\.[a-z]{2,})+(?:/\S*)?)$",
            normalized,
        )
        if site_explicit_match:
            return IntentMatch(intent="open_website", args={"site": site_explicit_match.group(1)})

        site_prefix_match = re.match(r"^(?:open website|open site|website)\s+(.+)$", normalized)
        if site_prefix_match:
            site_target = site_prefix_match.group(1).strip()
            if re.search(r"[a-z.]", site_target):
                return IntentMatch(intent="open_website", args={"site": site_target})

        site_alias_match = re.match(r"^(?:visit|go to)\s+(.+)$", normalized)
        if site_alias_match:
            site_target = site_alias_match.group(1).strip()
            if (
                site_target in _KNOWN_WEBSITES
                or ("." in site_target and " " not in site_target and bool(re.search(r"[a-z]", site_target)))
            ):
                return IntentMatch(intent="open_website", args={"site": site_target})

        # Music result cycling ("not that one" / "wrong song" / "next one")
        if re.match(
            r"^(?:not that one|not this one|wrong song|wrong track|next one|play a different one|different song|another one|another version)$",
            normalized,
        ):
            return IntentMatch(intent="next_music_result")

        # Global Windows media keys (must run BEFORE generic play_<anything>)
        if re.match(r"^(?:pause|pause (?:the )?(?:music|song|track|playback|audio))$", normalized):
            return IntentMatch(intent="media_control", args={"action": "pause"})
        if re.match(r"^stop (?:the )?(?:music|song|track|playback|playing|audio)$", normalized):
            return IntentMatch(intent="media_control", args={"action": "stop"})
        if re.match(r"^(?:resume|resume (?:playback|audio)|unpause)$", normalized):
            return IntentMatch(intent="media_control", args={"action": "resume"})
        if normalized in {"resume the music", "resume music"}:
            return IntentMatch(intent="play_music", args={"query": "", "force_youtube": False})
        if re.match(r"^(?:next|next song|next track|skip|skip (?:this )?(?:song|track))$", normalized):
            return IntentMatch(intent="media_control", args={"action": "next"})
        if re.match(r"^(?:previous|previous song|previous track|last song|prev song|go back(?: one song)?)$", normalized):
            return IntentMatch(intent="media_control", args={"action": "previous"})

        # Compound play commands ("<anything> Spotify and play X", "opens Spotify and play a X", "Spotify play X") BEFORE open_app
        compound_play_match = re.match(
            r"^(?:.+?\s+)?spotify\b(?:\s+(?:and(?:\s+then)?|then|to|please))*\s+play(?:\s+(.*))?$",
            normalized,
        )
        if compound_play_match:
            rest_play = (compound_play_match.group(1) or "").strip()
            return IntentMatch(intent="play_music", args=_parse_play_args(rest_play, body))

        # Screenshot intents BEFORE open_match so "open the screenshot" never hits open_app
        has_ss = bool(re.search(r"\bscreen\s?shots?\b", normalized))
        ss_take_and_save = re.match(
            r"^(?:take|capture|grab|snap)\s+(?:a\s+)?(?:screen\s?shot|the\s+screen)\s+and\s+save\s+(?:it\s+)?(?:to|on|in)\s+(?:my\s+)?(desktop|pictures)\b.*$",
            normalized,
        )
        if ss_take_and_save:
            return IntentMatch(intent="take_screenshot", args={"destination": ss_take_and_save.group(1).lower()})

        if has_ss and re.search(r"\b(?:send|share|upload|email|mail|text|message)\b", normalized):
            return IntentMatch(intent="unsupported_screenshot_share", args={"raw": body})

        if re.search(r"\b(?:open|show|view)\b", normalized) and re.search(
            r"\bscreen\s?shots?\s+folder\b|\bfolder\b.*\bscreen\s?shots?\b", normalized
        ):
            return IntentMatch(intent="open_screenshots_folder")

        if has_ss and re.search(r"\b(?:open|show|view)\b", normalized):
            return IntentMatch(intent="open_screenshot")

        if re.search(r"\bcopy\b", normalized) and (
            has_ss or re.search(r"\bcopy\s+it\s+to\s+(?:the\s+)?clipboard\b", normalized)
        ):
            return IntentMatch(intent="copy_screenshot")

        if re.search(r"\bsave\b", normalized) and (
            has_ss or re.search(r"\bsave\s+(?:it|this|that)\b.*?\b(?:desktop|pictures)\b", normalized)
        ):
            dest = "pictures" if "pictures" in normalized else "desktop"
            return IntentMatch(intent="save_screenshot", args={"destination": dest})

        if has_ss and re.search(r"\bdelete\b", normalized):
            return IntentMatch(intent="unsupported_verb", args={"raw": body})

        if not _NON_CAPTURE_SCREENSHOT_WORDS_RE.search(normalized):
            if (
                re.search(r"\b(?:take|capture|grab|snap)\s+(?:a\s+)?(?:screen\s?shot|the\s+screen)\b", normalized)
                or normalized in {"screenshot", "screen shot"}
            ):
                return IntentMatch(intent="take_screenshot")

        # Open / Launch / Start app or "turn on/off/enable/disable <app | fuzzy setting>"
        app_spec = self.registry._tools.get("open_app") if hasattr(self.registry, "_tools") else None
        app_mgr = getattr(getattr(app_spec, "handler", None), "__self__", None)

        open_match = re.match(r"^(?:open|launch|start)\s+(.+)$", normalized)
        if open_match:
            target = re.sub(r"^the\s+", "", open_match.group(1).strip(), flags=re.IGNORECASE).strip()
            if target in _KNOWN_WEBSITES:
                return IntentMatch(intent="open_website", args={"site": target})
            return IntentMatch(intent="open_app", args={"name": _preserve_target_casing(body, target)})

        toggle_phrase_match = re.match(
            r"^(turn\s+on|turn\s+off|switch\s+on|switch\s+off|enable|disable)\s+(.+)$",
            normalized,
        )
        if toggle_phrase_match:
            verb = toggle_phrase_match.group(1)
            raw_target = toggle_phrase_match.group(2).strip()
            target = re.sub(r"^the\s+", "", raw_target, flags=re.IGNORECASE).strip()
            want_on = ("on" in verb) or (verb == "enable")

            if want_on and target in _KNOWN_WEBSITES:
                return IntentMatch(intent="open_website", args={"site": target})

            known_app = (
                (app_mgr is not None and hasattr(app_mgr, "has_app_match") and app_mgr.has_app_match(target))
                or ("spotify" in target.lower().split())
            )
            if want_on and known_app:
                return IntentMatch(intent="open_app", args={"name": _preserve_target_casing(body, target)})

            if self.registry.is_registered("set_setting"):
                fuzzy_setting = _fuzzy_match_toggle_setting(target, want_on)
                if fuzzy_setting is not None:
                    s_key, s_label, s_action = fuzzy_setting
                    return IntentMatch(
                        intent="confirm_setting_fuzzy",
                        args={"setting": s_key, "label": s_label, "action": s_action},
                    )

            if want_on and self.registry.is_registered("open_app"):
                return IntentMatch(intent="open_app", args={"name": _preserve_target_casing(body, target)})

        switch_to_match = re.match(r"^(?:switch|change)\s+(?:over\s+)?to\s+(?:the\s+)?(.+)$", normalized)
        if switch_to_match and self.registry.is_registered("set_setting"):
            fuzzy_switch = _fuzzy_match_toggle_setting(switch_to_match.group(1).strip(), True)
            if fuzzy_switch is not None:
                s_key, s_label, s_action = fuzzy_switch
                return IntentMatch(
                    intent="confirm_setting_fuzzy",
                    args={"setting": s_key, "label": s_label, "action": s_action},
                )

        force_close_match = re.match(r"^force[\s-]+(?:close|quit|kill|exit)\s+(.+)$", normalized)
        if force_close_match:
            target = re.sub(r"^the\s+", "", force_close_match.group(1).strip(), flags=re.IGNORECASE).strip()
            return IntentMatch(
                intent="close_app",
                args={"name": _preserve_target_casing(body, target), "force": True},
            )

        close_match = re.match(r"^(?:close|quit|kill|exit)\s+(.+)$", normalized)
        if close_match:
            target = re.sub(r"^the\s+", "", close_match.group(1).strip(), flags=re.IGNORECASE).strip()
            return IntentMatch(
                intent="close_app",
                args={"name": _preserve_target_casing(body, target), "force": False},
            )

        # (e) SONG SEARCH ("play ...", "songs by ...", or in-app Spotify search)
        spotify_search_in_match = re.match(
            r"^(?:search|look up)(?:\s+for)?\s+(.+?)\s+(?:in|on)\s+spotify$",
            normalized,
        )
        if spotify_search_in_match:
            q = _preserve_target_casing(body, spotify_search_in_match.group(1).strip())
            return IntentMatch(intent="search_spotify", args={"query": q})

        spotify_search_prefix = re.match(
            r"^search\s+(?:in\s+|on\s+)?spotify(?:\s+for\s+(.+))?$",
            normalized,
        )
        if spotify_search_prefix:
            raw_q = (spotify_search_prefix.group(1) or "").strip()
            q = _preserve_target_casing(body, raw_q) if raw_q else ""
            return IntentMatch(intent="search_spotify", args={"query": q})

        songs_by_match = re.match(r"^(?:songs|music|tracks)\s+(?:by|from|of)\s+(.+)$", normalized)
        if songs_by_match:
            art_raw = songs_by_match.group(1).strip()
            return IntentMatch(
                intent="play_music",
                args={
                    "query": "",
                    "artist": _preserve_target_casing(body, art_raw),
                    "artist_request": True,
                    "force_youtube": False,
                },
            )

        if normalized == "play":
            return IntentMatch(intent="play_music", args={"query": "", "force_youtube": False})

        play_match = re.match(r"^play\s+(.+)$", normalized)
        if play_match:
            return IntentMatch(intent="play_music", args=_parse_play_args(play_match.group(1), body))

        search_match = re.match(
            r"^(?:do a )?(?:web search|search(?: the web| google| online)?)(?:\s+for)?\s+(.+)$",
            normalized,
        )
        if search_match and normalized not in {"web search", "search the web", "search google", "do a web search"}:
            query = search_match.group(1).strip()
            if query in {"something", "the web", "google", "for something"}:
                return IntentMatch(intent="web_search", args={})
            return IntentMatch(intent="web_search", args={"query": query})

        google_match = re.match(r"^(?:google|look up)\s+(.+)$", normalized)
        if google_match:
            query = google_match.group(1).strip()
            if query in {"something", "the web"}:
                return IntentMatch(intent="web_search", args={})
            return IntentMatch(intent="web_search", args={"query": query})

        if re.match(r"^(?:web search|search(?: the web| google)?|do a (?:web )?search|look something up)$", normalized):
            return IntentMatch(intent="web_search", args={})

        # ------------------------------------------------------------------
        # 2. INFO & BASIC TOOL INTENTS
        # ------------------------------------------------------------------
        if (
            re.search(r"\b(what can you do|your capabilities|list commands|what are your commands)\b", normalized)
            or normalized in {"help", "help me", "commands"}
        ):
            return IntentMatch(intent="what_can_you_do")

        if (
            re.search(
                r"\b(what is the time|what time is it|tell me the time|current time|the time|time please|got the time)\b",
                normalized,
            )
            or normalized == "time"
        ):
            return IntentMatch(intent="get_time")

        if (
            re.search(
                r"\b(what is the date|what date is it|what day is it|today date|tell me the date|current date|date today)\b",
                normalized,
            )
            or normalized == "date"
        ):
            return IntentMatch(intent="get_date")

        if re.search(
            r"\b(battery|battery percentage|battery level|how much battery|charge level|how much power|am i charging)\b",
            normalized,
        ):
            return IntentMatch(intent="get_battery")

        wx_city_match = re.match(
            r"^(?:check |get |tell me |what is )?(?:the )?(?:weather|forecast|temperature)\s+(?:in|for|at)\s+(.+)$",
            normalized,
        )
        if wx_city_match:
            city = wx_city_match.group(1).strip()
            if city in {"a city", "another city", "somewhere", "city"}:
                return IntentMatch(intent="get_weather", args={"ask_if_missing": True})
            return IntentMatch(intent="get_weather", args={"city": city.title()})

        if re.search(r"\b(weather|forecast|temperature outside)\b", normalized):
            return IntentMatch(intent="get_weather", args={})

        # General "play" followed by text anywhere (when not an open/turn-on/close/search/web command)
        if not re.match(
            r"^(?:open|launch|start|turn\s+on|switch\s+on|close|quit|kill|exit|web\s+search|search|google|look\s+up)\b",
            normalized,
        ):
            anywhere_play = re.search(r"\bplay\s+(.+)$", normalized)
            if anywhere_play:
                return IntentMatch(
                    intent="play_music",
                    args=_parse_play_args(anywhere_play.group(1), body),
                )

        # ------------------------------------------------------------------
        # 3. ACTION-VERB GUARD (never fall through to small talk / date / fuzzy)
        # ------------------------------------------------------------------
        if re.search(r"\bwhats\s?app\b", normalized) and re.search(r"\b(?:chat|message|messages|dm|send|text|call)\b", normalized):
            return IntentMatch(intent="open_app", args={"name": body})

        if _ACTION_VERB_RE.search(normalized):
            return IntentMatch(intent="unknown", args={"raw": body})

        if _UNSUPPORTED_VERB_RE.search(normalized):
            return IntentMatch(intent="unsupported_verb", args={"raw": body})

        # ------------------------------------------------------------------
        # 4. STRICT FUZZY (>=90 + shared content keyword) & SMALL TALK
        # ------------------------------------------------------------------
        fuzzy_hit = self._fuzzy_fallback(normalized) if allow_fuzzy else None
        if fuzzy_hit is not None:
            return fuzzy_hit

        if raw_lower_no_fill in {"hello", "hi", "hey", "are you there", "wake up"}:
            return IntentMatch(intent="greeting", direct_reply="At your service.")

        if normalized in {"how are you", "how are you doing", "how are things"}:
            return IntentMatch(intent="smalltalk", direct_reply="All systems nominal.")

        if re.search(r"\b(who are you|what is your name)\b", normalized):
            return IntentMatch(
                intent="identity",
                direct_reply="I'm Jarvice, your Windows voice assistant.",
            )

        # Misheard "play" ("please/plea/plays/plate <song>") when rest doesn't start with a command verb
        misheard_play = re.match(
            r"^(?:please|plea|plays|plate)\s+(.+)$",
            body.strip(" .,!?\"'"),
            flags=re.IGNORECASE,
        )
        if misheard_play:
            rest_raw = misheard_play.group(1).strip()
            rest_norm = normalize_text(rest_raw, strip_filler_words=False)
            if rest_norm and not _KNOWN_COMMAND_LEAD_RE.match(rest_norm):
                return IntentMatch(intent="play_music", args=_parse_play_args(rest_norm, rest_raw))

        return IntentMatch(intent="unknown", args={"raw": body})

    def _finalize_tool_result(self, result: ToolResult) -> ToolResult:
        """Normalize a tool's reply against the per-conversation 'boss' rule."""
        is_confirm = result.followup is not None and result.followup.kind == "confirm"
        keep_boss = result.keep_boss or is_confirm or (not result.success and not result.is_unmatched)
        result.reply = self.format_reply(result.reply, keep_boss=keep_boss)
        return result

    def _resolve_disambiguation(self, raw_text: str, options: list[str]) -> str | None:
        normalized = normalize_text(raw_text, strip_filler_words=True)
        if normalized in _ORDINAL_MAP:
            idx = _ORDINAL_MAP[normalized]
            if 0 <= idx < len(options):
                return options[idx]

        # Match against provided options via exact substring or rapidfuzz
        for opt in options:
            opt_norm = normalize_text(opt, strip_filler_words=False)
            if normalized == opt_norm or (len(normalized) >= 2 and normalized in opt_norm.split()):
                return opt

        match = process.extractOne(normalized, options, scorer=fuzz.WRatio, score_cutoff=65.0)
        return match[0] if match else None

    def _is_awaiting_song_echo_or_filler(self, raw_text: str) -> bool:
        """Reject wake-ack phrases, filler acknowledgements, or echoes of Jarvice's last reply."""
        norm_keep = normalize_text(raw_text, strip_filler_words=False)
        norm_strip = normalize_text(raw_text, strip_filler_words=True)
        if not norm_keep and not norm_strip:
            return True

        reject_phrases: set[str] = {
            "go ahead",
            "yes",
            "yeah",
            "yep",
            "yup",
            "okay",
            "ok",
            "thank you",
            "thanks",
            "mm hm",
            "mmhm",
            "mhm",
            "mmm",
            "alright lets go",
            "alright let s go",
            "alright let us go",
            "i am listening",
            "im listening",
            "listening",
            "yes boss",
            "ah ha",
            "ahh yes",
            "hmm",
        }
        reject_phrases |= set(_WINDOW_FILLER_JUNK)
        for ack in (*WAKE_ACK_POOL, *_LEGACY_WAKE_ACKS):
            reject_phrases.add(normalize_text(ack, strip_filler_words=False))
            reject_phrases.add(normalize_text(ack, strip_filler_words=True))
        reject_phrases.discard("")

        if norm_keep in reject_phrases or norm_strip in reject_phrases:
            return True

        for role, reply_text in reversed(self.context.history):
            if role == "assistant":
                last_keep = normalize_text(reply_text, strip_filler_words=False)
                last_strip = normalize_text(reply_text, strip_filler_words=True)
                if norm_keep and (norm_keep == last_keep or norm_keep == last_strip):
                    return True
                if norm_strip and (norm_strip == last_keep or norm_strip == last_strip):
                    return True
                break
        return False

    def _extract_complete_new_request(
        self,
        raw_text: str,
        cleaned: str,
        *,
        pending_title: str | None = None,
        allow_bare_commands: bool = True,
    ) -> IntentMatch | None:
        """Detect a complete new request ('play X', '<song> by <artist>', '<song> <artist>', or direct command)."""
        if allow_bare_commands:
            direct = self.match(raw_text)
            if direct.intent not in {
                "unknown",
                "unsupported_verb",
                "greeting",
                "smalltalk",
                "identity",
            }:
                return direct

        by_m = re.match(r"^(.+?)\s+by\s+(.+)$", cleaned, flags=re.IGNORECASE)
        if by_m:
            song_part = by_m.group(1).strip()
            if song_part and not (
                pending_title
                and fuzz.ratio(
                    normalize_text(song_part, strip_filler_words=False),
                    normalize_text(pending_title, strip_filler_words=False),
                )
                >= 75.0
            ):
                return IntentMatch(intent="play_music", args=_parse_play_args(cleaned, raw_text))

        play_spec = self.registry._tools.get("play_music") if hasattr(self.registry, "_tools") else None
        media_mgr = getattr(getattr(play_spec, "handler", None), "__self__", None)
        if media_mgr is not None and hasattr(media_mgr, "split_trailing_artist"):
            split_hit = media_mgr.split_trailing_artist(cleaned)
            if split_hit is not None:
                title_part, artist_part = split_hit
                if not (
                    pending_title
                    and fuzz.ratio(
                        normalize_text(title_part, strip_filler_words=False),
                        normalize_text(pending_title, strip_filler_words=False),
                    )
                    >= 75.0
                ):
                    return IntentMatch(
                        intent="play_music",
                        args={"query": title_part, "artist": artist_part, "force_youtube": False},
                    )
        return None

    def _build_fuzzy_setting_result(self, match: IntentMatch, finalize: bool = True) -> ToolResult:
        """Ask 'Did you mean <setting>, boss?' and attach clear-yes confirmation pending state."""
        s_label = str(match.args.get("label") or "that setting")
        s_key = str(match.args.get("setting") or "")
        s_act = str(match.args.get("action") or "on")
        prompt = f"Did you mean {s_label}, boss?"
        followup = PendingInteraction(
            kind="confirm_setting_fuzzy",
            tool_name="set_setting",
            partial_args={"setting": s_key, "action": s_act, "value": -1},
            expires_at=time.monotonic() + 10.0,
            max_reasks=0,
            prompt_text=prompt,
        )
        result = ToolResult(reply=prompt, followup=followup, keep_boss=True)
        return self._finalize_tool_result(result) if finalize else result

    def _run_matched_intent(self, raw_text: str, match: IntentMatch) -> ToolResult:
        """Execute a resolved IntentMatch after clearing any superseded pending prompt."""
        self.context.clear_pending()
        if match.intent == "end_conversation":
            return ToolResult(
                reply=self._pick_farewell_reply(match.args.get("farewell_kind", "general")),
                end_conversation=True,
            )
        if match.direct_reply is not None:
            return ToolResult(
                reply=self.format_reply(match.direct_reply),
                end_conversation=match.end_conversation,
                should_exit=match.should_exit,
            )
        if match.intent == "confirm_setting_fuzzy":
            result = self._build_fuzzy_setting_result(match)
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            return result

        if self.registry.is_registered(match.intent):
            res = self._finalize_tool_result(self.registry.execute(match.intent, match.args))
            if res.followup is not None:
                self.context.attach_followup(res.followup)
            return res
        return ToolResult(reply=self.format_reply("I can't do that yet."), success=False)

    def _handle_pending(self, raw_text: str) -> ToolResult | None:
        """Resolve an active multi-turn follow-up, disambiguation, or strict confirmation."""
        pending = self.context.get_active_pending()
        if pending is None:
            return None

        normalized = normalize_text(raw_text, strip_filler_words=True)
        cleaned = strip_wake_prefix(raw_text).strip(" .,!?")

        if pending.kind == "confirm":
            self.context.clear_pending()
            # Only an explicit "yes" (with optional assistant name) confirms destructive actions.
            strict_confirm = re.sub(r"\b(?:jarvice|jarvis|jarves)\b", "", normalized).strip()
            if strict_confirm == "yes":
                args = dict(pending.partial_args)
                args["confirmed"] = True
                return self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
            return ToolResult(reply=self.format_reply("Cancelled."), end_conversation=True)

        if not normalized:
            return ToolResult(
                reply=self.format_reply("Sorry boss, say that again?"),
                success=False,
                is_reask=True,
                is_unmatched=True,
            )

        if normalized in _CANCEL_WORDS:
            self.context.clear_pending()
            return ToolResult(reply=self.format_reply("Cancelled."), end_conversation=True)

        if pending.kind == "awaiting_song" and pending.missing_param:
            if self._is_awaiting_song_echo_or_filler(raw_text):
                return ToolResult(
                    reply=self.format_reply("Which song?", keep_boss=True),
                    success=False,
                    is_reask=True,
                    is_unmatched=True,
                )
            value = cleaned
            if normalized in {"anything", "surprise me", "any song"}:
                value = "__resume_anything__"
            args = dict(pending.partial_args)
            args[pending.missing_param] = value
            self.context.clear_pending()
            result = self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            return result

        if pending.kind == "awaiting_artist" and pending.missing_param:
            if not cleaned:
                return ToolResult(
                    reply=self.format_reply("Sorry boss, say that again?"),
                    success=False,
                    is_reask=True,
                    is_unmatched=True,
                )
            args = dict(pending.partial_args)
            args[pending.missing_param] = cleaned
            self.context.clear_pending()
            result = self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            return result

        if pending.kind in {"confirm_song", "confirm_top_candidate"}:
            args = dict(pending.partial_args)
            if normalized in {"yes", "yeah", "yep", "yup", "sure", "correct", "right", "play it", "that one"}:
                args["answer"] = "yes"
            elif normalized in {"no", "nope", "wrong", "not that one", "wrong song"}:
                args["answer"] = "no"
            else:
                new_req = self._extract_complete_new_request(raw_text, cleaned)
                if new_req is not None:
                    return self._run_matched_intent(raw_text, new_req)
                if pending.kind == "confirm_top_candidate":
                    self.context.clear_pending()
                    return ToolResult(reply=self.format_reply("No problem."), end_conversation=True)
                return ToolResult(
                    reply=self.format_reply("Sorry boss, say yes or no."),
                    success=False,
                    is_reask=True,
                )
            self.context.clear_pending()
            result = self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            return result

        if pending.kind == "confirm_setting_fuzzy":
            self.context.clear_pending()
            raw_no_strip = normalize_text(raw_text, strip_filler_words=False)
            clear_yes_set = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "please do", "yes please"}
            if normalized in clear_yes_set or raw_no_strip in clear_yes_set:
                args = dict(pending.partial_args)
                args["confirmed"] = True
                result = self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
                if result.followup is not None:
                    self.context.attach_followup(result.followup)
                return result
            return ToolResult(reply=self.format_reply("No problem."), end_conversation=True)

        if pending.kind == "confirm_youtube_or_artist":
            self.context.clear_pending()
            if not cleaned:
                return ToolResult(reply=self.format_reply("No problem."), end_conversation=True)
            args = dict(pending.partial_args)
            args["from_yt_confirm"] = "1"
            raw_no_strip = normalize_text(raw_text, strip_filler_words=False)
            if _is_youtube_confirm_affirmative(normalized) or _is_youtube_confirm_affirmative(raw_no_strip):
                args["answer"] = "yes"
                result = self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
                if result.followup is not None:
                    self.context.attach_followup(result.followup)
                return result
            return ToolResult(reply=self.format_reply("No problem."), end_conversation=True)

        if pending.kind in {"disambiguate_song", "disambiguate_artist_pair", "disambiguate_artist_or_song"}:
            options = list(pending.metadata.get("options") or [])
            pending_title = pending.metadata.get("title")
            chosen = ""

            ord_norm = re.sub(
                r"^(?:the\s+)?(first|second|third|1st|2nd|3rd|1|2|3|one|two|three)(?:\s+one)?$",
                r"\1",
                normalized,
            )
            ord_lookup = dict(_ORDINAL_MAP)
            ord_lookup.update({"1st": 0, "2nd": 1, "3rd": 2})
            if ord_norm in ord_lookup and 0 <= ord_lookup[ord_norm] < len(options):
                chosen = str(ord_lookup[ord_norm])
            elif normalized in ord_lookup and 0 <= ord_lookup[normalized] < len(options):
                chosen = str(ord_lookup[normalized])

            if not chosen:
                spelled_opt = _matches_short_or_spelled_artist(cleaned, options)
                if spelled_opt is not None:
                    chosen = str(options.index(spelled_opt)) if spelled_opt in options else spelled_opt

            if not chosen:
                new_req = self._extract_complete_new_request(
                    raw_text,
                    cleaned,
                    pending_title=pending_title,
                    allow_bare_commands=True,
                )
                if new_req is not None:
                    return self._run_matched_intent(raw_text, new_req)

                artist_clean = re.sub(r"^(?:by|from)\s+", "", cleaned, flags=re.IGNORECASE).strip()
                if len(artist_clean.split()) <= 5:
                    matched_opt = self._resolve_disambiguation(artist_clean or raw_text, options)
                    if matched_opt:
                        chosen = str(options.index(matched_opt)) if pending.kind == "disambiguate_artist_or_song" else matched_opt

            if not chosen:
                # For 2-option prompts with short artists / "Say first or second.", keep asking ordinal (never "Say one of the artist names.")
                if (
                    pending.kind == "disambiguate_artist_or_song"
                    or "say first or second" in (pending.prompt_text or "").lower()
                ):
                    return ToolResult(
                        reply=self.format_reply("Say first or second."),
                        success=False,
                        is_reask=True,
                    )
                self.context.clear_pending()
                if self.registry.is_registered("offer_top_candidate_confirm"):
                    confirm_res = self._finalize_tool_result(
                        self.registry.execute(
                            "offer_top_candidate_confirm",
                            {"raw_heard": pending.partial_args.get("raw_heard", "")},
                        )
                    )
                    if confirm_res.followup is not None:
                        self.context.attach_followup(confirm_res.followup)
                    return confirm_res
                return ToolResult(reply=self.format_reply("No problem."), end_conversation=True)

            args = dict(pending.partial_args)
            args["choice"] = chosen
            self.context.clear_pending()
            result = self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            return result

        if pending.kind == "disambiguate" and pending.missing_param:
            options = list(pending.metadata.get("options") or [])
            chosen = self._resolve_disambiguation(raw_text, options) if options else cleaned
            if not chosen:
                return ToolResult(
                    reply=self.format_reply("Which one did you want?"),
                    success=False,
                    is_reask=True,
                )
            args = dict(pending.partial_args)
            args[pending.missing_param] = chosen
            query_key = pending.metadata.get("query_key")
            if query_key and pending.tool_name == "open_app":
                args["query_key"] = query_key
            self.context.clear_pending()
            result = self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            return result

        if pending.kind == "slot_fill" and pending.missing_param:
            value = re.sub(r"^(?:for|in|at|to|on|search for|open|play)\s+", "", cleaned, flags=re.IGNORECASE).strip()
            if not value:
                return ToolResult(
                    reply=self.format_reply("Sorry boss, say that again?"),
                    success=False,
                    is_reask=True,
                    is_unmatched=True,
                )

            if pending.tool_name == "play_music" and normalize_text(value) in {
                "anything",
                "anything at all",
                "whatever",
                "just play anything",
            }:
                value = "__media_play__"

            args = dict(pending.partial_args)
            args[pending.missing_param] = value
            self.context.clear_pending()
            result = self._finalize_tool_result(self.registry.execute(pending.tool_name, args))
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            return result

        self.context.clear_pending()
        return None

    # ------------------------------------------------------------------
    # Phase 4a: multi-command chains
    # ------------------------------------------------------------------
    def plan_chain(self, raw_text: str) -> ChainPlan | None:
        """Dry-run: return a chain plan for compound commands (never while a follow-up is pending)."""
        if self.context.get_active_pending() is not None:
            return None
        app_spec = self.registry._tools.get("open_app") if hasattr(self.registry, "_tools") else None
        app_mgr = getattr(getattr(app_spec, "handler", None), "__self__", None)
        known_app = getattr(app_mgr, "has_app_match", None)
        return plan_chain(
            raw_text,
            lambda t: self.match(t, allow_fuzzy=False),
            known_app_fn=known_app if callable(known_app) else None,
        )

    def _update_level_memory(self, match: IntentMatch | None) -> None:
        """Remember 'volume' or 'brightness' across follow-ups; clear on any other command turn."""
        if (
            match is not None
            and match.intent == "set_setting"
            and str(match.args.get("setting", "")).lower() in {"brightness", "volume"}
        ):
            self.context.last_level_setting = str(match.args["setting"]).lower()
        else:
            self.context.last_level_setting = None

    def _execute_chain_step(self, step: ChainStep) -> ToolResult:
        match = step.match
        if match.intent == "confirm_setting_fuzzy":
            return self._build_fuzzy_setting_result(match, finalize=False)
        if match.direct_reply is not None:
            return ToolResult(reply=match.direct_reply)
        if self.registry.is_registered(match.intent):
            return self.registry.execute(match.intent, match.args)
        return ToolResult(reply="I can't do that yet.", success=False)

    def handle_chain(self, raw_text: str, plan: ChainPlan) -> ToolResult:
        """Run a validated chain: safety wall, gated stop, partial-failure isolation, one combined reply."""
        steps = plan.steps
        intents = [s.match.intent for s in steps]
        self.last_timing["chain_steps"] = float(len(steps))
        self.last_chain = {"steps": len(steps), "intents": intents, "step_ms": [], "executed": 0, "status": ""}
        self.context.last_level_setting = None

        if plan.destructive_label is not None:
            self.last_chain["status"] = f"refused:{plan.destructive_label}"
            log_action("chain", f"refused destructive={plan.destructive_label} steps={len(steps)} intents={intents} text='{raw_text}'",
                       success=False, logs_dir=self.registry.logs_dir)
            reply = f"For safety, please ask for {plan.destructive_label} on its own."
            return ToolResult(reply=self.format_reply(reply, keep_boss=True), success=False, keep_boss=True)

        if plan.too_many:
            self.last_chain["status"] = "too_many"
            log_action("chain", f"refused too_many steps={len(steps)} intents={intents} text='{raw_text}'",
                       success=False, logs_dir=self.registry.logs_dir)
            reply = f"That's {len(steps)} commands at once. Please give me up to {MAX_CHAIN_STEPS} at a time."
            return ToolResult(reply=self.format_reply(reply, keep_boss=True), success=False, keep_boss=True)

        self.context.clear_pending()
        parts: list[str] = []
        step_ms: list[float] = []
        gated: ToolResult | None = None
        gated_text = ""
        skipped = 0
        ok_count = 0
        fail_count = 0
        t_all = time.perf_counter()
        for idx, step in enumerate(steps):
            t0 = time.perf_counter()
            res = self._execute_chain_step(step)
            step_ms.append(round((time.perf_counter() - t0) * 1000.0, 1))
            text = strip_boss_address(self.retitle(res.reply or ""), self.user_title)
            if res.followup is not None:
                self.context.last_level_setting = None
                gated, gated_text = res, self.retitle(res.reply or "")
                skipped = len(steps) - idx - 1
                break
            self._update_level_memory(step.match)
            if res.success:
                ok_count += 1
            else:
                fail_count += 1
            if text:
                parts.append(text)
            if res.should_exit or res.end_conversation:
                skipped = len(steps) - idx - 1
                break
        self.last_timing["tool_s"] = round(time.perf_counter() - t_all, 4)

        done_text = join_step_replies(parts)
        if gated is not None:
            pieces = [done_text] if done_text else []
            if skipped:
                pieces.append(f"I skipped the {'next command' if skipped == 1 else f'next {skipped} commands'} for now.")
            pieces.append(gated_text)
            reply = self.format_reply(" ".join(pieces), keep_boss=True)
            self.context.attach_followup(gated.followup)
            status = f"gated:{gated.followup.kind}"
        else:
            reply = self.format_reply(done_text or "Done.", keep_boss=fail_count > 0 and ok_count == 0)
            status = "ok" if fail_count == 0 else f"partial:{fail_count}_failed"
        executed = len(step_ms) - (1 if gated is not None else 0)
        self.last_chain.update({"step_ms": step_ms, "executed": executed, "status": status, "skipped": skipped})
        log_action(
            "chain",
            f"steps={len(steps)} executed={executed} status={status} skipped={skipped} intents={intents} "
            f"step_ms={step_ms} text='{raw_text}' reply='{reply}'",
            success=fail_count == 0,
            logs_dir=self.registry.logs_dir,
        )
        return ToolResult(
            reply=reply,
            success=ok_count > 0 or gated is not None,
            followup=gated.followup if gated is not None else None,
            keep_boss=gated is not None,
            data={"chain_steps": len(steps), "chain_executed": executed},
        )

    def _handle_llm_fallback(
        self,
        raw_text: str,
        prior_history: list[tuple[str, str]],
    ) -> ToolResult | None:
        """Ask the Stage A fallback LLM when the router could not match, enforcing all safety gates."""
        if self.llm_brain is None:
            return None
        utt_body = strip_wake_prefix(raw_text).strip()
        if len(re.findall(r"[A-Za-z0-9']+", utt_body)) < 2:
            return None

        decision = self.llm_brain.ask(utt_body, prior_history)
        lc = getattr(self.llm_brain, "last_call", None)
        if lc is None:
            return None

        def _record(
            dec_type: str,
            accepted: bool,
            intent_name: str,
            ok: bool,
            *,
            reason: str = "",
        ) -> None:
            self.last_llm = {
                "provider": lc.provider,
                "model": lc.model,
                "ms": lc.ms,
                "type": dec_type,
                "accepted": accepted,
                "intent": intent_name,
            }
            reason_part = f" reason={reason}" if reason else ""
            log_action(
                "llm",
                f"provider={lc.provider} model={lc.model} ms={lc.ms:.1f} "
                f"type={dec_type} accepted={accepted} intent={intent_name}{reason_part}",
                success=ok,
                logs_dir=self.registry.logs_dir,
            )

        if decision is None:
            _record("error", False, "", False)
            return None

        if decision.type in {"answer", "clarify"}:
            max_chars = int(getattr(getattr(self.llm_brain, "cfg", None), "max_answer_chars", 300) or 300)
            cleaned = clean_llm_reply_text(decision.text, max_chars=max_chars)
            if not cleaned:
                _record(decision.type, False, "", False)
                return None
            reply_text = self.format_reply(cleaned)
            _record(decision.type, True, decision.type, True)
            self.context.add_llm_turn("user", utt_body)
            self.context.add_llm_turn("assistant", reply_text)
            self.context.last_level_setting = None
            return ToolResult(reply=reply_text, success=True)

        if decision.type == "command":
            cmd = decision.command.strip()
            is_chain = self.plan_chain(cmd) is not None
            cmd_match = self.match(cmd, allow_fuzzy=False)
            if is_chain or cmd_match.intent == "unknown":
                _record("command", False, ("chain" if is_chain else "unknown"), False)
                return None

            is_forbidden = (
                cmd_match.intent.startswith("unsupported")
                or cmd_match.intent in _LLM_FORBIDDEN_INTENTS
                or (
                    cmd_match.intent == "set_setting"
                    and str(cmd_match.args.get("setting", "")).lower() in _LLM_FORBIDDEN_SETTINGS
                )
            )
            if is_forbidden:
                _record("command", False, cmd_match.intent, False)
                self.context.last_level_setting = None
                return ToolResult(
                    reply=self.format_reply(f"I can do that, but please say it directly: '{cmd}'."),
                    success=False,
                )

            if not _is_llm_command_grounded(utt_body, cmd_match):
                _record("command", False, cmd_match.intent, False, reason="ungrounded")
                self.context.last_level_setting = None
                return None

            t_ex0 = time.perf_counter()
            res = self._run_matched_intent(cmd, cmd_match)
            self.last_timing["tool_s"] = round(time.perf_counter() - t_ex0, 4)
            _record("command", True, cmd_match.intent, res.success)
            self._update_level_memory(cmd_match if res.followup is None else None)
            return res

        return None

    def handle(self, raw_text: str, *, allow_llm: bool = True) -> ToolResult:
        """Route user text: Phase 8 learning (corrections, memory, routines) first, then the normal router."""
        learning = getattr(self, "learning", None)
        if learning is None:
            return self._handle_core(raw_text, allow_llm=allow_llm)
        text, applied = learning.rewrite(raw_text)
        if applied:
            logger.info("learning | corrected '%s' -> '%s'", raw_text, text)
        early = learning.pre_route(text, self)
        if early is not None:
            self.last_timing = {"match_s": 0.0, "tool_s": 0.0}
            self.last_chain = None
            self.last_llm = None
            self.context.add_turn("user", text)
            self.context.add_turn("assistant", early.reply)
            return early
        learning.note_routed(text)
        self._last_routed_intent = ""
        result = self._handle_core(text, allow_llm=allow_llm)
        intent = getattr(self, "_last_routed_intent", "")
        if intent and result.success and not result.is_unmatched and not result.is_reask:
            learning.record_usage(text, intent)
            result = learning.maybe_offer(self, result)
        return result

    def _handle_core(self, raw_text: str, *, allow_llm: bool = True) -> ToolResult:
        """Route user text through multi-turn context, fast-path intents, and whitelisted tools."""
        self.last_timing = {"match_s": 0.0, "tool_s": 0.0}
        self.last_chain = None
        self.last_llm = None
        prior_history = list(self.context.llm_history)
        self.context.add_turn("user", raw_text)
        pending_before = self.context.get_active_pending()
        had_pending = pending_before is not None

        t_p0 = time.perf_counter()
        pending_result = self._handle_pending(raw_text)
        if pending_result is not None:
            self.last_timing["tool_s"] = round(time.perf_counter() - t_p0, 4)
            if (
                pending_before is not None
                and pending_before.tool_name == "set_setting"
                and str(pending_before.partial_args.get("setting", "")).lower() in {"brightness", "volume"}
                and pending_result.followup is None
                and pending_result.success
            ):
                self.context.last_level_setting = str(pending_before.partial_args["setting"]).lower()
            else:
                self.context.last_level_setting = None
            self.context.add_turn("assistant", pending_result.reply)
            return pending_result

        if not had_pending:  # never split a reply to a pending question
            t_c0 = time.perf_counter()
            plan = self.plan_chain(raw_text)
            self.last_timing["match_s"] = round(time.perf_counter() - t_c0, 4)
            if plan is not None:
                chain_result = self.handle_chain(raw_text, plan)
                self.context.add_turn("assistant", chain_result.reply)
                return chain_result

        t_m0 = time.perf_counter()
        match = self.match(raw_text)
        self.last_timing["match_s"] = round(time.perf_counter() - t_m0, 4)
        if match.intent == "end_conversation":
            self.context.last_level_setting = None
            reply = self._pick_farewell_reply(match.args.get("farewell_kind", "general"))
            result = ToolResult(reply=reply, end_conversation=True)
            self.context.add_turn("assistant", result.reply)
            return result

        if match.direct_reply is not None:
            self.context.last_level_setting = None
            if match.intent == "greeting" and not strip_wake_prefix(raw_text):
                reply = match.direct_reply if self.context.should_address_boss() else "Yes?"
            else:
                reply = self.format_reply(match.direct_reply)
            result = ToolResult(
                reply=reply,
                end_conversation=match.end_conversation,
                should_exit=match.should_exit,
            )
            self.context.add_turn("assistant", result.reply)
            return result

        if match.intent == "confirm_setting_fuzzy":
            self.context.last_level_setting = None
            result = self._build_fuzzy_setting_result(match)
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            return result

        if self.registry.is_registered(match.intent):
            t_ex0 = time.perf_counter()
            result = self._finalize_tool_result(self.registry.execute(match.intent, match.args))
            self.last_timing["tool_s"] = round(time.perf_counter() - t_ex0, 4)
            self._last_routed_intent = match.intent
            self._update_level_memory(match if result.followup is None else None)
            if result.followup is not None:
                self.context.attach_followup(result.followup)
            self.context.add_turn("assistant", result.reply)
            return result

        if match.intent in {"open_app", "close_app"}:
            self.context.last_level_setting = None
            target = match.args.get("name", "that app")
            result = ToolResult(
                reply=self.format_reply(f"App control for {target} comes online in Phase 3."),
                success=True,
            )
            self.context.add_turn("assistant", result.reply)
            return result

        if match.intent == "power_action":
            self.context.last_level_setting = None
            action = match.args.get("action", "power")
            result = ToolResult(
                reply=self.format_reply(f"Power control ({action}) comes online in Phase 3."),
                success=True,
            )
            self.context.add_turn("assistant", result.reply)
            return result

        if match.intent == "unsupported_verb":
            self.context.last_level_setting = None
            log_unmatched(raw_text, logs_dir=self.registry.logs_dir)
            result = ToolResult(
                reply=self.format_reply("I can't do that yet."),
                success=False,
                is_unsupported=True,
            )
            self.context.add_turn("assistant", result.reply)
            return result

        norm_check = normalize_text(raw_text, strip_filler_words=True)
        if (
            self.registry.is_registered("propose_music_context")
            and not is_bare_spotify_mention(raw_text)
            and not _KNOWN_COMMAND_LEAD_RE.match(norm_check)
            and not _ACTION_VERB_RE.search(norm_check)
            and not _UNSUPPORTED_VERB_RE.search(norm_check)
        ):
            play_spec = self.registry._tools.get("play_music") if hasattr(self.registry, "_tools") else None
            media_mgr = getattr(getattr(play_spec, "handler", None), "__self__", None)
            if media_mgr is not None and media_mgr.match_music_context(raw_text) is not None:
                self.context.last_level_setting = None
                ctx_res = self._finalize_tool_result(
                    self.registry.execute("propose_music_context", {"raw_text": raw_text})
                )
                if ctx_res.followup is not None:
                    self.context.attach_followup(ctx_res.followup)
                self.context.add_turn("assistant", ctx_res.reply)
                return ctx_res

        if self.llm_brain is not None and allow_llm and not had_pending:
            llm_result = self._handle_llm_fallback(raw_text, prior_history)
            if llm_result is not None:
                self.context.add_turn("assistant", llm_result.reply)
                return llm_result

        self.context.last_level_setting = None
        log_unmatched(raw_text, logs_dir=self.registry.logs_dir)
        result = ToolResult(
            reply=self.format_reply("Sorry boss, say that again?"),
            success=False,
            is_unmatched=True,
        )
        self.context.add_turn("assistant", result.reply)
        return result
