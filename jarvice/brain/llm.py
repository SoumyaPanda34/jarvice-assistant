"""Phase 5 Stage A: Safe fallback LLM brain (Gemini primary, Ollama secondary, stdlib-only)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from jarvice.config import DEFAULT_GEMINI_MODEL, LLMConfig
from jarvice.logger import log_action
from jarvice.net import default_network

_GEMINI_ENDPOINT_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

def gemini_supports_thinking_config(model: str) -> bool:
    """`-lite` Gemini models reject generationConfig.thinkingConfig (HTTP 400 INVALID_ARGUMENT): never send it to them."""
    return "lite" not in (model or "").lower()


def _gemini_error_summary(body_text: str) -> str:
    """Short, key-free summary of a Gemini error body: 'NOT_FOUND: This model ...' (max 160 chars)."""
    try:
        err = json.loads(body_text).get("error", {})
        summary = f"{err.get('status') or err.get('code') or 'error'}: {err.get('message') or ''}".strip(": ")
    except Exception:
        summary = " ".join((body_text or "").split())
    return summary[:160]


_SAFETY_FINISH_REASONS: tuple[str, ...] = (
    "SAFETY",
    "BLOCK",
    "PROHIBITED",
    "RECITATION",
    "SPII",
    "BLOCKLIST",
)

CANONICAL_COMMAND_CATALOG: tuple[str, ...] = (
    "what time is it",
    "what's the date",
    "what's the battery",
    "what's the weather",
    "weather in <city>",
    "set volume to <0-100>",
    "volume up",
    "volume down",
    "mute",
    "unmute",
    "set brightness to <0-100>",
    "brightness up",
    "brightness down",
    "turn on dark mode",
    "turn on light mode",
    "open <app name>",
    "open <website>",
    "play <song> [by <artist>]",
    "pause the music",
    "resume",
    "next song",
    "previous song",
    "set a timer for <N> minutes",
    "set an alarm for <time>",
    "remind me to <text> in <N> minutes",
    "what are my alarms",
    "what are my reminders",
    "search for <query>",
    "take a screenshot",
)

RESTRICTED_COMMAND_CATALOG: tuple[str, ...] = (
    "shut down the computer",
    "restart the computer",
    "put the computer to sleep",
    "lock the computer",
    "close <app>",
    "install <app>",
    "turn off wifi",
    "turn off bluetooth",
    "cancel all alarms",
)

_RETRYABLE_PARSE_REASONS: frozenset[str] = frozenset({"bad_json", "missing_text", "unknown_type"})

_GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "type": {"type": "STRING", "enum": ["answer", "command", "clarify"]},
        "text": {"type": "STRING"},
        "command": {"type": "STRING"},
    },
    "required": ["type"],
}


def _clean_llm_snippet(raw: str | None, max_len: int = 120, secret: str = "") -> str:
    """Format model output snippet on a single line (<=120 chars), never embedding API keys."""
    single = " ".join(str(raw or "").split())[:max_len]
    if secret and secret in single:
        single = single.replace(secret, "***")
    return single.replace("'", '"')

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)?[^)]+\)")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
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


class LLMTransportError(RuntimeError):
    """Sanitized transport/timeout error that never embeds request headers or API keys."""


@dataclass(slots=True)
class LLMDecision:
    """Validated structured response from the fallback LLM."""

    type: str  # "answer" | "command" | "clarify"
    text: str = ""
    command: str = ""


@dataclass(slots=True)
class LLMAskResult:
    """Per-call telemetry captured even when provider output is unusable."""

    decision: LLMDecision | None
    provider: str
    model: str
    ms: float
    status_type: str  # "answer" | "command" | "clarify" | "error"


HttpFn = Callable[..., tuple[int, Any]]
OnlineFn = Callable[[], bool]
EnvFn = Callable[[str, str | None], str | None]
ClockFn = Callable[[], float]


class LLMProvider(Protocol):
    """Minimal provider protocol for the Stage A fallback brain."""

    name: str
    model: str

    def is_available(self) -> bool:
        ...

    def complete(self, system: str, messages: list[dict[str, str]], timeout_s: float) -> str | None:
        ...


def build_system_prompt() -> str:
    """Build the system instruction with capabilities, canonical command catalog, and JSON contract."""
    catalog = "\n".join(f"- {cmd}" for cmd in CANONICAL_COMMAND_CATALOG)
    restricted = "\n".join(f"- {cmd}" for cmd in RESTRICTED_COMMAND_CATALOG)
    return (
        "You are Jarvice, a concise Windows voice assistant.\n"
        "You only handle utterances that the local intent router could not match directly.\n"
        "Capabilities: time, date, battery, weather, volume, brightness, light/dark theme, opening apps/websites,\n"
        "music playback/controls, alarms/timers/reminders, web search, screenshots, and brief general Q&A.\n"
        "Never execute shell commands, access local files, or confirm destructive system changes.\n\n"
        "You must reply with a single JSON object matching ONE of these contracts:\n"
        '1. {"type": "answer", "text": "..."}\n'
        '2. {"type": "command", "command": "..."}\n'
        '3. {"type": "clarify", "text": "..."}\n\n'
        "Canonical command catalog (use ONLY these single-command forms when returning type=command):\n"
        f"{catalog}\n\n"
        "Restricted commands:\n"
        f"{restricted}\n"
        'When the user asks for one of these, always return {"type": "command", "command": "<that canonical form>"} '
        "and never refuse on your own (the local safety wall handles user confirmation).\n\n"
        "Rules:\n"
        "- answers: at most 2 short sentences, no markdown, no emojis, no lists.\n"
        "- For requests that map cleanly to one canonical command, return type=command with that exact command pattern.\n"
        "- Return type=command only when the CURRENT utterance itself asks for that action. Never infer actions from earlier turns; earlier turns are only for resolving references in questions.\n"
        "- Never combine multiple commands into a chain.\n"
        "- if unsure, return clarify.\n"
    )


def _default_http_fn(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout_s: float = 6.0,
) -> tuple[int, bytes]:
    """Stdlib urllib transport that strips/omits headers from any error raised."""
    req = urllib.request.Request(
        url,
        data=body,
        headers=dict(headers or {}),
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            return status, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read() or b""
        except Exception:
            err_body = b""
        return int(exc.code), err_body
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise LLMTransportError(f"http {method.upper()} failed: {type(exc).__name__}") from None


def _decode_http_body(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    if isinstance(raw, (dict, list)):
        return json.dumps(raw)
    return str(raw)


def _call_http(
    http_fn: HttpFn,
    url: str,
    *,
    method: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout_s: float,
) -> tuple[int, str]:
    """Call injectable http_fn cleanly and convert urllib HTTPError without leaking headers."""
    try:
        status, raw = http_fn(
            url,
            method=method,
            headers=headers,
            body=body,
            timeout_s=timeout_s,
        )
        return int(status), _decode_http_body(raw)
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read() or b""
        except Exception:
            err_body = b""
        return int(exc.code), _decode_http_body(err_body)
    except LLMTransportError:
        raise
    except Exception as exc:
        raise LLMTransportError(f"http error: {type(exc).__name__}") from None


class OllamaProvider:
    """Secondary local provider talking to Ollama /api/chat and /api/tags."""

    name = "ollama"

    def __init__(
        self,
        url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        *,
        http_fn: HttpFn | None = None,
        clock_fn: ClockFn | None = None,
    ) -> None:
        self.url = (url or "http://localhost:11434").strip().rstrip("/")
        self.model = (model or "qwen2.5:3b").strip()
        self._http_fn: HttpFn = http_fn or _default_http_fn
        self._clock_fn: ClockFn = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._avail_cache: tuple[bool, float] | None = None

    def _model_in_tags(self, tags_payload: dict[str, Any]) -> bool:
        target = self.model.lower()
        models = tags_payload.get("models")
        if not isinstance(models, list):
            return False
        for item in models:
            if not isinstance(item, dict):
                continue
            for key in ("name", "model"):
                val = str(item.get(key) or "").strip().lower()
                if not val:
                    continue
                if val == target:
                    return True
                if ":" not in target and val == f"{target}:latest":
                    return True
        return False

    def is_available(self) -> bool:
        """Probe GET {url}/api/tags with 0.5s timeout + configured model check, cached for 60s."""
        now = self._clock_fn()
        with self._lock:
            if self._avail_cache is not None:
                cached_ok, cached_at = self._avail_cache
                if (now - cached_at) < 60.0:
                    return cached_ok

        available = False
        try:
            status, body_text = _call_http(
                self._http_fn,
                f"{self.url}/api/tags",
                method="GET",
                headers={},
                body=None,
                timeout_s=0.5,
            )
            if status == 200 and body_text:
                parsed = json.loads(body_text)
                if isinstance(parsed, dict):
                    available = self._model_in_tags(parsed)
        except Exception:
            available = False

        with self._lock:
            self._avail_cache = (available, self._clock_fn())
        return available

    def complete(self, system: str, messages: list[dict[str, str]], timeout_s: float) -> str | None:
        chat_messages = [{"role": "system", "content": system}]
        for m in messages:
            role = "assistant" if m.get("role") in {"assistant", "model"} else "user"
            chat_messages.append({"role": role, "content": str(m.get("content", ""))})

        payload = {
            "model": self.model,
            "messages": chat_messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_predict": 160},
            "keep_alive": "10m",
        }
        try:
            status, body_text = _call_http(
                self._http_fn,
                f"{self.url}/api/chat",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps(payload).encode("utf-8"),
                timeout_s=float(timeout_s),
            )
            if status != 200 or not body_text:
                return None
            data = json.loads(body_text)
            if not isinstance(data, dict):
                return None
            msg = data.get("message")
            content = msg.get("content") if isinstance(msg, dict) else data.get("response")
            if isinstance(content, str) and content.strip():
                return content.strip()
            return None
        except Exception:
            return None


class GeminiProvider:
    """Primary cloud provider using Gemini generateContent REST API with x-goog-api-key header."""

    name = "gemini"

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str = "",
        *,
        online_fn: OnlineFn | None = None,
        http_fn: HttpFn | None = None,
        clock_fn: ClockFn | None = None,
        logs_dir: Path | None = None,
        print_fn: Callable[[str], None] = print,
    ) -> None:
        self.model = (model or DEFAULT_GEMINI_MODEL).strip()
        self._api_key = (api_key or "").strip()
        self._online_fn = online_fn
        self._http_fn: HttpFn = http_fn or _default_http_fn
        self._clock_fn: ClockFn = clock_fn or time.monotonic
        self._logs_dir = logs_dir
        self._print_fn = print_fn
        self._lock = threading.Lock()
        self._cooldown_until: float = 0.0
        self._key_rejected: bool = False
        self._model_unavailable: bool = False  # HTTP 404: circuit breaker for the rest of the session
        self._disable_thinking: bool = not gemini_supports_thinking_config(self.model)
        self._disable_schema: bool = False
        self._warned: set[str] = set()
        self.last_parse_failure: tuple[str, str] | None = None

    def __repr__(self) -> str:
        key_state = "set" if self._api_key else "not set"
        return f"GeminiProvider(model={self.model!r}, api_key={key_state!r})"

    def _is_online(self) -> bool:
        try:
            if self._online_fn is not None:
                return bool(self._online_fn())
            return not default_network.is_network_offline(reprobe_after_s=10.0)
        except Exception:
            return False

    def is_in_cooldown(self) -> bool:
        now = self._clock_fn()
        with self._lock:
            if self._cooldown_until <= 0.0:
                return False
            if now < self._cooldown_until:
                return True
            self._cooldown_until = 0.0
            return False

    def is_available(self) -> bool:
        if not self._api_key:
            return False
        with self._lock:
            if self._key_rejected or self._model_unavailable:
                return False
        if self.is_in_cooldown():
            return False
        return self._is_online()

    def _build_body(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        include_thinking: bool,
        include_schema: bool = True,
    ) -> bytes:
        contents: list[dict[str, Any]] = []
        for m in messages:
            role = "model" if m.get("role") in {"assistant", "model"} else "user"
            contents.append({"role": role, "parts": [{"text": str(m.get("content", ""))}]})
        gen_cfg: dict[str, Any] = {
            "responseMimeType": "application/json",
            "temperature": 0.2,
            "maxOutputTokens": 200,
        }
        if include_schema:
            gen_cfg["responseSchema"] = _GEMINI_RESPONSE_SCHEMA
        if include_thinking:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        return json.dumps(payload).encode("utf-8")

    def _parse_response(self, body_text: str) -> str | None:
        snippet = _clean_llm_snippet(body_text, secret=self._api_key)
        try:
            data = json.loads(body_text)
        except Exception:
            self.last_parse_failure = ("bad_json", snippet)
            return None
        if not isinstance(data, dict):
            self.last_parse_failure = ("empty_candidate", snippet)
            return None
        prompt_fb = data.get("promptFeedback")
        if isinstance(prompt_fb, dict) and prompt_fb.get("blockReason"):
            self.last_parse_failure = ("blocked", snippet)
            return None
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            self.last_parse_failure = ("empty_candidate", snippet)
            return None
        cand = candidates[0]
        if not isinstance(cand, dict):
            self.last_parse_failure = ("empty_candidate", snippet)
            return None
        finish = str(cand.get("finishReason") or cand.get("finish_reason") or "").upper()
        if finish and any(marker in finish for marker in _SAFETY_FINISH_REASONS):
            self.last_parse_failure = ("blocked", snippet)
            return None
        content = cand.get("content")
        if not isinstance(content, dict):
            self.last_parse_failure = ("empty_candidate", snippet)
            return None
        parts = content.get("parts")
        if not isinstance(parts, list) or not parts:
            self.last_parse_failure = ("empty_candidate", snippet)
            return None
        chunks = [
            str(part.get("text"))
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part.get("text")
        ]
        joined = "".join(chunks).strip()
        if not joined:
            self.last_parse_failure = ("empty_candidate", snippet)
            return None
        return joined

    def complete(self, system: str, messages: list[dict[str, str]], timeout_s: float) -> str | None:
        self.last_parse_failure = None
        if not self.is_available():
            return None

        url = _GEMINI_ENDPOINT_TMPL.format(model=self.model)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        with self._lock:
            include_thinking = not self._disable_thinking
            include_schema = not self._disable_schema

        try:
            status, body_text = _call_http(
                self._http_fn,
                url,
                method="POST",
                headers=headers,
                body=self._build_body(
                    system,
                    messages,
                    include_thinking=include_thinking,
                    include_schema=include_schema,
                ),
                timeout_s=float(timeout_s),
            )
            for _ in range(2):
                if status != 400:
                    break
                low_body = body_text.lower()
                retry_thinking = include_thinking and "thinking" in low_body
                retry_schema = include_schema and (
                    "schema" in low_body or "responseschema" in low_body or "response_schema" in low_body
                )
                if not (retry_thinking or retry_schema):
                    break
                with self._lock:
                    if retry_thinking:
                        self._disable_thinking = True
                    if retry_schema:
                        self._disable_schema = True
                    include_thinking = not self._disable_thinking
                    include_schema = not self._disable_schema
                status, body_text = _call_http(
                    self._http_fn,
                    url,
                    method="POST",
                    headers=headers,
                    body=self._build_body(
                        system,
                        messages,
                        include_thinking=include_thinking,
                        include_schema=include_schema,
                    ),
                    timeout_s=float(timeout_s),
                )
        except Exception:
            return None

        if status in (401, 403):
            should_warn = False
            with self._lock:
                if not self._key_rejected:
                    self._key_rejected = True
                    should_warn = True
            if should_warn:
                self._print_fn(f"[llm] Gemini key rejected (HTTP {status}) - check GEMINI_API_KEY")
                log_action(
                    "llm",
                    f"gemini status={status} key_rejected",
                    success=False,
                    logs_dir=self._logs_dir,
                )
            return None

        if status == 404:
            with self._lock:
                self._model_unavailable = True
            self._warn_once(
                "404",
                f"[llm] Gemini model '{self.model}' not available (HTTP 404) - set llm.gemini_model",
                f"gemini status=404 model={self.model} model_unavailable detail='{_gemini_error_summary(body_text)}'",
            )
            return None

        if status == 429 or (500 <= status < 600):
            with self._lock:
                self._cooldown_until = self._clock_fn() + 60.0
            log_action(
                "llm",
                f"gemini status={status} cooldown=60s",
                success=False,
                logs_dir=self._logs_dir,
            )
            return None

        if status != 200:
            detail = _gemini_error_summary(body_text)
            if status == 400:
                with self._lock:  # bad request (e.g. unsupported field): back off instead of failing every turn
                    self._cooldown_until = self._clock_fn() + 60.0
            self._warn_once(
                str(status),
                f"[llm] Gemini request failed (HTTP {status}) for model '{self.model}': {detail[:100]}",
                f"gemini status={status} model={self.model} detail='{detail}'",
            )
            return None
        if not body_text:
            self.last_parse_failure = ("empty_candidate", "")
            return None

        return self._parse_response(body_text)

    def _warn_once(self, code: str, console_line: str, log_detail: str) -> None:
        """One console warning per status code per session; every occurrence is logged (never with the key)."""
        with self._lock:
            first = code not in self._warned
            self._warned.add(code)
        if first:
            self._print_fn(console_line)
        log_action("llm", log_detail, success=False, logs_dir=self._logs_dir)


def resolve_gemini_api_key(
    llm_cfg: LLMConfig,
    *,
    env_fn: EnvFn | None = None,
) -> str:
    """Resolve Gemini key from GEMINI_API_KEY env var first, then user_config llm.gemini_api_key."""
    getter = env_fn or os.environ.get
    try:
        env_key = getter("GEMINI_API_KEY", None)
    except TypeError:
        env_key = getter("GEMINI_API_KEY")
    if isinstance(env_key, str) and env_key.strip():
        return env_key.strip()
    cfg_key = getattr(llm_cfg, "gemini_api_key", "") or ""
    return cfg_key.strip() if isinstance(cfg_key, str) else ""


def resolve_provider(
    llm_cfg: LLMConfig,
    *,
    http_fn: HttpFn | None = None,
    online_fn: OnlineFn | None = None,
    env_fn: EnvFn | None = None,
    clock_fn: ClockFn | None = None,
    logs_dir: Path | None = None,
    print_fn: Callable[[str], None] = print,
) -> LLMProvider | None:
    """Resolve configured provider ('none' | 'gemini' | 'ollama' | 'auto')."""
    mode = (getattr(llm_cfg, "provider", "auto") or "auto").strip().lower()
    if mode == "none":
        return None

    def _make_gemini() -> GeminiProvider:
        key = resolve_gemini_api_key(llm_cfg, env_fn=env_fn)
        return GeminiProvider(
            model=getattr(llm_cfg, "gemini_model", "") or DEFAULT_GEMINI_MODEL,
            api_key=key,
            online_fn=online_fn,
            http_fn=http_fn,
            clock_fn=clock_fn,
            logs_dir=logs_dir,
            print_fn=print_fn,
        )

    def _make_ollama() -> OllamaProvider:
        return OllamaProvider(
            url=getattr(llm_cfg, "ollama_url", "http://localhost:11434"),
            model=getattr(llm_cfg, "ollama_model", "qwen2.5:3b"),
            http_fn=http_fn,
            clock_fn=clock_fn,
        )

    if mode == "gemini":
        gem = _make_gemini()
        return gem if gem.is_available() else None
    if mode == "ollama":
        ol = _make_ollama()
        return ol if ol.is_available() else None

    gem = _make_gemini()
    if gem.is_available():
        return gem
    ol = _make_ollama()
    if ol.is_available():
        return ol
    return None


def inspect_llm_status(
    llm_cfg: LLMConfig,
    *,
    http_fn: HttpFn | None = None,
    online_fn: OnlineFn | None = None,
    env_fn: EnvFn | None = None,
    clock_fn: ClockFn | None = None,
) -> dict[str, Any]:
    """Inspect LLM configuration and reachability without ever revealing the API key."""
    online = bool(online_fn()) if online_fn is not None else bool(default_network.probe_network_online())
    key_set = bool(resolve_gemini_api_key(llm_cfg, env_fn=env_fn))
    ol = OllamaProvider(
        url=getattr(llm_cfg, "ollama_url", "http://localhost:11434"),
        model=getattr(llm_cfg, "ollama_model", "qwen2.5:3b"),
        http_fn=http_fn,
        clock_fn=clock_fn,
    )
    ollama_ok = ol.is_available()
    mode = (getattr(llm_cfg, "provider", "auto") or "auto").strip().lower()

    resolved_provider = "none"
    resolved_model = "none"
    if mode == "gemini" and key_set and online:
        resolved_provider = "gemini"
        resolved_model = llm_cfg.gemini_model
    elif mode == "ollama" and ollama_ok:
        resolved_provider = "ollama"
        resolved_model = llm_cfg.ollama_model
    elif mode not in {"none", "gemini", "ollama"}:
        if key_set and online:
            resolved_provider = "gemini"
            resolved_model = llm_cfg.gemini_model
        elif ollama_ok:
            resolved_provider = "ollama"
            resolved_model = llm_cfg.ollama_model

    return {
        "configured_provider": mode,
        "resolved_provider": resolved_provider,
        "resolved_model": resolved_model,
        "ollama_reachable": ollama_ok,
        "ollama_url": ol.url,
        "ollama_model": ol.model,
        "gemini_key_set": key_set,
        "gemini_model": llm_cfg.gemini_model,
        "online": online,
    }


def format_llm_status(status: dict[str, Any]) -> str:
    """Format human-readable CLI status lines (API key strictly masked as set/not set)."""
    lines = [
        f"[llm] provider={status['resolved_provider']} model={status['resolved_model']} "
        f"(configured={status['configured_provider']})",
        f"[llm] gemini_key={'set' if status['gemini_key_set'] else 'not set'} model={status['gemini_model']}",
        f"[llm] ollama_reachable={'yes' if status['ollama_reachable'] else 'no'} "
        f"url={status['ollama_url']} model={status['ollama_model']}",
        f"[llm] online={'yes' if status['online'] else 'no'}",
    ]
    return "\n".join(lines)


def parse_llm_decision_with_reason(raw_text: str | None) -> tuple[LLMDecision | None, str]:
    """Parse strict JSON decision output, or promote non-empty plain text (no '{') to an answer."""
    if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
        return None, "empty_candidate"
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    if not cleaned:
        return None, "empty_candidate"
    start = cleaned.find("{")
    if start < 0:
        return LLMDecision(type="answer", text=cleaned), ""
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    except Exception:
        return None, "bad_json"
    if not isinstance(obj, dict):
        return None, "bad_json"

    kind = str(obj.get("type") or "").strip().lower()
    if kind in {"answer", "clarify"}:
        text = obj.get("text")
        if isinstance(text, str) and text.strip():
            return LLMDecision(type=kind, text=text.strip()), ""
        return None, "missing_text"
    if kind == "command":
        cmd = obj.get("command")
        if isinstance(cmd, str) and cmd.strip():
            return LLMDecision(type="command", command=cmd.strip()), ""
        return None, "missing_text"
    return None, "unknown_type"


def parse_llm_decision(raw_text: str | None) -> LLMDecision | None:
    """Defensively parse the strict JSON decision object from raw LLM output."""
    decision, _ = parse_llm_decision_with_reason(raw_text)
    return decision


def clean_llm_reply_text(text: str, max_chars: int = 300) -> str:
    """Strip markdown, links and emojis; cap to at most 2 sentences and max_chars."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    lines = [re.sub(r"^\s*(?:[-*•]+|\d+[.)]|#+|>+)\s*", "", ln) for ln in cleaned.splitlines()]
    cleaned = " ".join(lines)
    cleaned = re.sub(r"[`*#_~]+", "", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return ""

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if len(sentences) > 2:
        cleaned = " ".join(sentences[:2])

    cap = max(20, int(max_chars))
    if len(cleaned) > cap:
        clipped = cleaned[:cap].rstrip()
        if " " in clipped[cap // 2 :]:
            clipped = clipped.rsplit(" ", 1)[0]
        cleaned = clipped.rstrip(" ,;:-")
        if cleaned and cleaned[-1] not in ".!?":
            cleaned += "."
    return cleaned


class LLMBrain:
    """Lazy-resolving, safe fallback brain wrapping Gemini (primary) and Ollama (secondary)."""

    def __init__(
        self,
        cfg: LLMConfig,
        *,
        provider: LLMProvider | None = None,
        http_fn: HttpFn | None = None,
        online_fn: OnlineFn | None = None,
        env_fn: EnvFn | None = None,
        clock_fn: ClockFn | None = None,
        logs_dir: Path | None = None,
        print_fn: Callable[[str], None] = print,
    ) -> None:
        self.cfg = cfg
        self._injected_provider = provider
        self._http_fn = http_fn
        self._online_fn = online_fn
        self._env_fn = env_fn
        self._clock_fn = clock_fn
        self._logs_dir = logs_dir
        self._print_fn = print_fn
        self._gemini: GeminiProvider | None = None
        self._ollama: OllamaProvider | None = None
        self._lock = threading.Lock()
        self.last_call: LLMAskResult | None = None

    def _get_gemini(self) -> GeminiProvider:
        key = resolve_gemini_api_key(self.cfg, env_fn=self._env_fn)
        with self._lock:
            if self._gemini is None or self._gemini._api_key != key or self._gemini.model != self.cfg.gemini_model:
                self._gemini = GeminiProvider(
                    model=self.cfg.gemini_model,
                    api_key=key,
                    online_fn=self._online_fn,
                    http_fn=self._http_fn,
                    clock_fn=self._clock_fn,
                    logs_dir=self._logs_dir,
                    print_fn=self._print_fn,
                )
            return self._gemini

    def _get_ollama(self) -> OllamaProvider:
        with self._lock:
            if self._ollama is None or self._ollama.model != self.cfg.ollama_model or self._ollama.url != self.cfg.ollama_url.rstrip("/"):
                self._ollama = OllamaProvider(
                    url=self.cfg.ollama_url,
                    model=self.cfg.ollama_model,
                    http_fn=self._http_fn,
                    clock_fn=self._clock_fn,
                )
            return self._ollama

    def active_provider(self) -> LLMProvider | None:
        if self._injected_provider is not None:
            is_avail = getattr(self._injected_provider, "is_available", None)
            if callable(is_avail) and not is_avail():
                return None
            return self._injected_provider

        mode = (getattr(self.cfg, "provider", "auto") or "auto").strip().lower()
        if mode == "none":
            return None
        if mode == "gemini":
            gem = self._get_gemini()
            return gem if gem.is_available() else None
        if mode == "ollama":
            ol = self._get_ollama()
            return ol if ol.is_available() else None

        gem = self._get_gemini()
        if gem.is_available():
            return gem
        ol = self._get_ollama()
        if ol.is_available():
            return ol
        return None

    def warmup_async(self) -> None:
        """If Ollama is the resolved provider at voice startup, warm it in a daemon thread."""
        if (getattr(self.cfg, "provider", "auto") or "auto").strip().lower() == "none":
            return

        def _warm() -> None:
            try:
                provider = self.active_provider()
                if provider is None or provider.name != "ollama":
                    return
                provider.complete(
                    'Reply with JSON: {"type": "answer", "text": "Ready."}',
                    [{"role": "user", "content": "ping"}],
                    timeout_s=min(float(getattr(self.cfg, "timeout_s", 6.0) or 6.0), 10.0),
                )
            except Exception:
                pass

        threading.Thread(target=_warm, daemon=True, name="jarvice-llm-warmup").start()

    def ask(
        self,
        utterance: str,
        recent_turns: Sequence[tuple[str, str]] | None = None,
    ) -> LLMDecision | None:
        """Query the resolved fallback provider with bounded history and strict JSON parsing."""
        self.last_call = None
        clean_utt = (utterance or "").strip()
        if not clean_utt:
            return None

        provider = self.active_provider()
        if provider is None:
            return None

        messages: list[dict[str, str]] = []
        for role, text in list(recent_turns or ())[-4:]:
            snippet = " ".join(str(text or "").split())[:200]
            if snippet:
                msg_role = "assistant" if str(role).lower() == "assistant" else "user"
                messages.append({"role": msg_role, "content": snippet})
        messages.append({"role": "user", "content": clean_utt})

        timeout_s = max(0.5, float(getattr(self.cfg, "timeout_s", 6.0) or 6.0))
        system = build_system_prompt()
        memory_fn = getattr(self, "memory_context_fn", None)
        if memory_fn is not None:
            try:
                facts = (memory_fn() or "").strip()
            except Exception:
                facts = ""
            if facts:
                system += (
                    "\n\nFacts the user asked you to remember (use only when relevant; never invent more):\n"
                    + facts[:1500]
                )
        clock = self._clock_fn or time.monotonic
        key_for_redact = resolve_gemini_api_key(self.cfg, env_fn=self._env_fn)
        t0 = clock()
        raw: str | None = None
        try:
            raw = provider.complete(system, messages, timeout_s=timeout_s)
        except Exception:
            raw = None

        if raw is not None:
            decision, reason = parse_llm_decision_with_reason(raw)
            raw_for_snippet = raw
        else:
            decision = None
            pf = getattr(provider, "last_parse_failure", None)
            if isinstance(pf, tuple) and len(pf) == 2:
                reason, raw_for_snippet = str(pf[0]), str(pf[1])
            else:
                reason, raw_for_snippet = "", ""

        if decision is None and reason:
            snippet = _clean_llm_snippet(raw_for_snippet, secret=key_for_redact)
            log_action(
                "llm",
                f"parse_error reason={reason} snippet='{snippet}'",
                success=False,
                logs_dir=self._logs_dir,
            )
            if reason in _RETRYABLE_PARSE_REASONS:
                remaining = timeout_s - max(0.0, clock() - t0)
                if remaining >= 1.5:
                    raw2: str | None = None
                    try:
                        raw2 = provider.complete(system, messages, timeout_s=remaining)
                    except Exception:
                        raw2 = None
                    if raw2 is not None:
                        decision2, _ = parse_llm_decision_with_reason(raw2)
                        if decision2 is not None:
                            decision = decision2

        elapsed_ms = round(max(0.0, clock() - t0) * 1000.0, 1)
        self.last_call = LLMAskResult(
            decision=decision,
            provider=provider.name,
            model=provider.model,
            ms=elapsed_ms,
            status_type=(decision.type if decision is not None else "error"),
        )
        return decision
