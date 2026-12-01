"""Multi-turn conversation state, per-conversation 'boss' policy, and reply pools."""

from __future__ import annotations

import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence

_NOISE_TRANSCRIPT_RE = re.compile(r"^[\s.,!?…\-–—\[\]()'\"]*$")
_WHISPER_TAG_RE = re.compile(r"^\[.*\]$|^\(.*\)$")

_WINDOW_FILLER_JUNK = {
    "uh",
    "uhh",
    "um",
    "umm",
    "hmm",
    "hm",
    "mm",
    "mmm",
    "mhm",
    "ah",
    "ohh",
    "oh",
    "oh no",
    "er",
    "erm",
    "huh",
    "uh huh",
    "okay",
    "ok",
    "hey",
    "ha",
    "haha",
    "hahaha",
    "hehe",
    "ha ha",
    "ha ha ha",
    "go ahead",
    "alright lets go",
    "alright let s go",
    "alright let us go",
}

_LAUGHTER_RE = re.compile(r"^(?:ha+|he+|haha+|hehe+)(?:\s+(?:ha+|he+|haha+|hehe+))*$", re.IGNORECASE)
_PURE_FILLER_WORDS = {
    "uh", "uhh", "um", "umm", "hmm", "hm", "mm", "mmm", "mhm",
    "ah", "oh", "ohh", "er", "erm", "huh", "hey", "ok", "okay",
    "ha", "haha", "hahaha", "hehe",
}

# Siri-style wake acknowledgements. "{title}" becomes the user title without trailing punctuation
# ("boss!" -> "boss"). Filler sounds ("Mm-hm?", "Hmm?", "Ahh, yes?") were removed: edge-tts spells or
# garbles them (heard back by Whisper as "MMHM" / "them"). Override with wake_ack_phrases in
# config.yaml or <data_dir>/user_config.yaml.
DEFAULT_WAKE_ACK_PHRASES: tuple[str, ...] = (
    "Uh-huh?",
    "Yeah?",
    "What's up?",
    "I'm here.",
    "Yes, {title}?",
    "Go ahead.",
)


def title_word(user_title: str = "boss!") -> str:
    """'boss!' -> 'boss' (the spoken form used inside sentences)."""
    return (user_title or "").strip().rstrip("!?.,; ") or "boss"


def render_wake_ack_phrases(phrases: Sequence[str] | None, user_title: str = "boss!") -> list[str]:
    """Fill {title} and drop blanks/duplicates; falls back to the defaults when nothing usable is left."""
    word = title_word(user_title)
    out: list[str] = []
    for raw in phrases or ():
        if not isinstance(raw, str):
            continue
        text = " ".join(raw.replace("{title}", word).split())
        if text and text not in out:
            out.append(text)
    if not out and phrases is not DEFAULT_WAKE_ACK_PHRASES:
        return render_wake_ack_phrases(DEFAULT_WAKE_ACK_PHRASES, user_title)
    return out


WAKE_ACK_POOL: tuple[str, ...] = tuple(render_wake_ack_phrases(DEFAULT_WAKE_ACK_PHRASES, "boss!"))

FIRST_TIMEOUT_POOL_BOSS: tuple[str, ...] = (
    "Still here if you need me.",
    "Ah, never mind then.",
    "Call me when you're ready, boss.",
)

FIRST_TIMEOUT_POOL_NOBOSS: tuple[str, ...] = (
    "Still here if you need me.",
    "Ah, never mind then.",
    "Call me when you're ready.",
)

FAREWELL_GENERAL_POOL_BOSS: tuple[str, ...] = (
    "You're welcome!",
    "Anytime!",
    "Happy to help!",
    "Anytime, boss!",
    "Always, boss!",
)

FAREWELL_GENERAL_POOL_NOBOSS: tuple[str, ...] = (
    "You're welcome!",
    "Anytime!",
    "Happy to help!",
)

FAREWELL_SLEEP_POOL_BOSS: tuple[str, ...] = (
    "Good night, boss!",
    "Rest well, boss!",
)

FAREWELL_SLEEP_POOL_NOBOSS: tuple[str, ...] = (
    "Good night!",
    "Rest well!",
)

FAREWELL_BYE_POOL_BOSS: tuple[str, ...] = (
    "Goodbye, boss!",
    "See you soon, boss!",
)

FAREWELL_BYE_POOL_NOBOSS: tuple[str, ...] = (
    "Goodbye!",
    "See you soon!",
)


class NonRepeatingPicker:
    """Selects random phrases per pool key without repeating the previous pick back-to-back."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self._last_by_key: dict[str, str] = {}

    def pick(self, key: str, pool: Sequence[str]) -> str:
        """Choose a random phrase from pool different from the last choice for this key."""
        if not pool:
            raise ValueError(f"Empty phrase pool for key '{key}'")
        if len(pool) == 1:
            choice = pool[0]
            self._last_by_key[key] = choice
            return choice
        prev = self._last_by_key.get(key)
        candidates = [item for item in pool if item != prev]
        choice = self._rng.choice(candidates or list(pool))
        self._last_by_key[key] = choice
        return choice


def get_all_prewarm_phrases() -> list[str]:
    """Return the combined ordered list of wake acks, timeouts, farewells, and common replies."""
    ordered: list[str] = []
    seen: set[str] = set()
    groups = (
        WAKE_ACK_POOL,
        FIRST_TIMEOUT_POOL_BOSS,
        FIRST_TIMEOUT_POOL_NOBOSS,
        FAREWELL_GENERAL_POOL_BOSS,
        FAREWELL_GENERAL_POOL_NOBOSS,
        FAREWELL_SLEEP_POOL_BOSS,
        FAREWELL_SLEEP_POOL_NOBOSS,
        FAREWELL_BYE_POOL_BOSS,
        FAREWELL_BYE_POOL_NOBOSS,
        (
            "At your service, boss!",
            "At your service.",
            "Cancelled, boss!",
            "Cancelled.",
            "No problem, boss.",
            "No problem.",
            "What should I search for, boss?",
            "What should I search for?",
            "Which website, boss?",
            "Which website?",
            "Which city should I check the weather for, boss?",
            "Which city should I check the weather for?",
            "Sorry boss, say that again?",
            "Sorry, say that again?",
        ),
    )
    for group in groups:
        for phrase in group:
            if phrase not in seen:
                seen.add(phrase)
                ordered.append(phrase)
    return ordered


def get_level_prewarm_phrases() -> list[str]:
    """Return the 42 un-titled brightness/volume replies (0..100 in steps of 5) for background prewarm."""
    out: list[str] = []
    for n in range(0, 101, 5):
        out.append(f"Brightness is at {n} percent.")
        out.append(f"Volume is at {n} percent.")
    return out


def strip_boss_address(text: str, user_title: str = "boss!") -> str:
    """Remove trailing or leading 'boss' vocative while leaving clean punctuation."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    title_word = re.escape(user_title.rstrip("!?., ") or "boss")

    cleaned = re.sub(
        rf"^(Sorry|Yes|No|Sure|Okay|Alright),?\s+{title_word}\s*([,!?])",
        r"\1\2",
        cleaned,
        flags=re.IGNORECASE,
    )
    trailing_q = re.search(rf",?\s*\b{title_word}\?$", cleaned, flags=re.IGNORECASE)
    if trailing_q:
        stem = cleaned[: trailing_q.start()].rstrip(" .,!?")
        return f"{stem}?"

    trailing_stmt = re.search(rf",?\s*\b{title_word}[.!]*$", cleaned, flags=re.IGNORECASE)
    if trailing_stmt:
        stem = cleaned[: trailing_stmt.start()].rstrip(" .,!")
        return f"{stem}." if stem else ""

    return cleaned


DEFAULT_USER_TITLE = "boss!"


def retitle_reply(text: str, user_title: str = DEFAULT_USER_TITLE) -> str:
    """Rewrite replies written with the default title ("boss!") for the configured title.

    Tool replies hard-code "boss!"/"boss". With user_title "boss!" this is a no-op (identical to
    before). With "boss": "It's 9 PM, boss!" -> "It's 9 PM, boss.". With "Captain": "Which song, boss?"
    -> "Which song, Captain?".
    """
    if not text or (user_title or DEFAULT_USER_TITLE) == DEFAULT_USER_TITLE:
        return text
    word = (user_title or "").strip().rstrip("!?.,; ") or "boss"
    full = (user_title or "").strip() or word
    end_form = full if full[-1:] in "!?." else f"{full}."
    out = re.sub(r"\bboss!(?=[\s\"')\]]*$)", lambda _m: end_form, text, flags=re.IGNORECASE)
    out = re.sub(r"\bboss!", lambda _m: f"{word}!", out, flags=re.IGNORECASE)
    out = re.sub(r"\bboss\b", lambda _m: word, out, flags=re.IGNORECASE)
    return out


def format_boss_reply(
    text: str,
    user_title: str = "boss!",
    include_boss: bool = True,
) -> str:
    """Format a Jarvice reply, optionally addressing the user as 'boss!' without stray punctuation."""
    cleaned = retitle_reply(" ".join(text.strip().split()), user_title)
    if not include_boss:
        stripped = strip_boss_address(cleaned, user_title=user_title)
        if not stripped:
            return "At your service."
        if stripped[-1] not in ".!?":
            return f"{stripped}."
        return stripped

    if not cleaned:
        return f"At your service, {user_title}"

    title_word = user_title.rstrip("!?., ") or "boss"
    lowered = cleaned.lower()
    tw_low = title_word.lower()  # case-insensitive so titles like "Captain" are not appended twice
    if f", {tw_low}" in lowered or f" {tw_low}," in lowered or lowered.endswith(tw_low):
        return cleaned

    if cleaned.endswith("?"):
        stem = cleaned[:-1].rstrip(" .,!")
        return f"{stem}, {title_word}?"

    stem = cleaned.rstrip(" .,!")
    end = "" if user_title[-1:] in "!?." else "."  # "boss" -> "Opening YouTube, boss."
    return f"{stem}, {user_title}{end}"


def is_unintelligible_transcript(text: str | None) -> bool:
    """Return True when Whisper output is blank, punctuation-only, or an acoustic tag."""
    if text is None:
        return True
    cleaned = text.strip()
    if not cleaned:
        return True
    if _NOISE_TRANSCRIPT_RE.match(cleaned) or _WHISPER_TAG_RE.match(cleaned):
        return True
    if not any(ch.isalnum() for ch in cleaned):
        return True
    return False


def is_short_junk_transcript(text: str | None) -> bool:
    """Return True for <2-char fragments, laughter ('ha ha ha'), or pure filler noise ('hmm', 'uh', 'oh', 'hey')."""
    if is_unintelligible_transcript(text):
        return True
    assert text is not None
    alnum_count = sum(1 for ch in text if ch.isalnum())
    if alnum_count < 2:
        return True
    normalized = " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())
    if not normalized:
        return True
    if _LAUGHTER_RE.match(normalized) or normalized in _WINDOW_FILLER_JUNK:
        return True
    tokens = normalized.split()
    return all(tok in _PURE_FILLER_WORDS or bool(_LAUGHTER_RE.match(tok)) for tok in tokens)


def count_real_words(text: str | None) -> int:
    """Count non-filler alphanumeric words (used to suppress 'Sorry, say that again?' on single fragments)."""
    if not text:
        return 0
    tokens = re.findall(r"[a-zA-Z0-9']+", text.lower())
    real = 0
    for tok in tokens:
        clean = tok.replace("'", "")
        if len(clean) < 2:
            continue
        if clean in _PURE_FILLER_WORDS or _LAUGHTER_RE.match(clean):
            continue
        real += 1
    return real


_EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U00002B00-\U00002BFF"
    "\u200d\ufe0f"
    "]+",
    flags=re.UNICODE,
)


def sanitize_tts_text(text: str) -> str:
    """Make text safe for TTS: replace '$' with 'S', strip emoji, brackets, and stray symbols."""
    if not text:
        return ""
    cleaned = text.replace("$", "S")
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[()\[\]{}<>]", " ", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9\s,.'!?\-:]", " ", cleaned)
    cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
    return " ".join(cleaned.split())


@dataclass(slots=True)
class PendingInteraction:
    """Represents a pending follow-up question or confirmation awaiting user reply."""

    kind: str  # "slot_fill" | "confirm" | "disambiguate"
    tool_name: str
    missing_param: str | None = None
    partial_args: dict[str, Any] = field(default_factory=dict)
    expires_at: float = 0.0
    reask_count: int = 0
    max_reasks: int = 1
    prompt_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class ConversationContext:
    """Maintains per-conversation state, 'boss' address flag, and generic follow-up prompts."""

    def __init__(self, max_turns: int = 10) -> None:
        self.history: deque[tuple[str, str]] = deque(maxlen=max_turns)
        self.llm_history: deque[tuple[str, str]] = deque(maxlen=4)
        self.pending: PendingInteraction | None = None
        self.addressed_boss: bool = False
        self.picker = NonRepeatingPicker()
        self.last_level_setting: str | None = None

    def reset_conversation(self) -> None:
        """Reset per-conversation state when returning to idle after a wake session."""
        self.addressed_boss = False
        self.pending = None
        self.last_level_setting = None
        self.llm_history.clear()

    def add_llm_turn(self, role: str, text: str) -> None:
        """Record a conversational LLM turn (user question or spoken LLM reply) for follow-ups."""
        clean = text.strip()
        if clean:
            self.llm_history.append((role, clean))

    def should_address_boss(self, force_keep: bool = False) -> bool:
        """Return True on the first spoken reply of a conversation (or when force_keep=True)."""
        if force_keep:
            self.addressed_boss = True
            return True
        if not self.addressed_boss:
            self.addressed_boss = True
            return True
        return False

    def add_turn(self, role: str, text: str) -> None:
        """Record a user or assistant utterance."""
        clean = text.strip()
        if clean:
            self.history.append((role, clean))

    def set_pending(
        self,
        kind: str,
        tool_name: str,
        missing_param: str | None = None,
        partial_args: dict[str, Any] | None = None,
        ttl_s: float = 30.0,
        max_reasks: int = 1,
        prompt_text: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> PendingInteraction:
        """Store a follow-up state that expires after ttl_s seconds."""
        self.pending = PendingInteraction(
            kind=kind,
            tool_name=tool_name,
            missing_param=missing_param,
            partial_args=dict(partial_args or {}),
            expires_at=time.monotonic() + ttl_s,
            reask_count=0,
            max_reasks=max_reasks,
            prompt_text=prompt_text,
            metadata=dict(metadata or {}),
        )
        return self.pending

    def attach_followup(self, interaction: PendingInteraction, ttl_s: float = 30.0) -> PendingInteraction:
        """Register a PendingInteraction returned by a tool and normalize its expiry."""
        if interaction.expires_at <= 0:
            interaction.expires_at = time.monotonic() + ttl_s
        self.pending = interaction
        return interaction

    def get_active_pending(self) -> PendingInteraction | None:
        """Return active pending follow-up if not expired, otherwise clear and return None."""
        if self.pending is None:
            return None
        if self.pending.expires_at > 0 and time.monotonic() > self.pending.expires_at:
            self.pending = None
            return None
        return self.pending

    def has_active_pending(self) -> bool:
        """Return True when Jarvice is waiting for a user follow-up answer."""
        return self.get_active_pending() is not None

    def try_reask(self, ttl_s: float = 30.0) -> bool:
        """Allow up to max_reasks retries on unintelligible input; clear and return False if exhausted."""
        pending = self.get_active_pending()
        if pending is None:
            return False
        if pending.reask_count >= pending.max_reasks:
            self.pending = None
            return False
        pending.reask_count += 1
        pending.expires_at = time.monotonic() + ttl_s
        return True

    def clear_pending(self) -> None:
        """Clear any pending follow-up prompt."""
        self.pending = None
