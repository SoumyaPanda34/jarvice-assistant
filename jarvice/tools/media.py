"""Music playback, strict Stage 1 ranking, multi-query search, album dedupe, diagnostics, and media keys."""

from __future__ import annotations

import ctypes
import logging
import os
import random
import re
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import psutil
from rapidfuzz import fuzz

from jarvice.brain.context import sanitize_tts_text
from jarvice.brain.registry import PendingInteraction, ToolRegistry, ToolResult, ToolSpec
from jarvice.config import MusicConfig
from jarvice.net import ConnectivityTracker, default_network
from jarvice.tools.apps import AppEntry, AppManager
from jarvice.tools.music_store import (
    CandidateScore,
    LibraryTrack,
    MusicStore,
    _compute_artist_delta,
    _extract_artist_names,
    dedupe_spotify_items,
    is_non_title_phrase,
    normalize_music_text,
    score_and_rank_candidates,
    strip_feat_suffix,
)

logger = logging.getLogger(__name__)

# Windows Virtual Key codes for global hardware media controls
_VK_MEDIA_NEXT_TRACK = 0xB0
_VK_MEDIA_PREV_TRACK = 0xB1
_VK_MEDIA_STOP = 0xB2
_VK_MEDIA_PLAY_PAUSE = 0xB3
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002

_MEDIA_ACTION_VK: dict[str, int] = {
    "next": _VK_MEDIA_NEXT_TRACK,
    "previous": _VK_MEDIA_PREV_TRACK,
    "stop": _VK_MEDIA_STOP,
    "play_pause": _VK_MEDIA_PLAY_PAUSE,
    "pause": _VK_MEDIA_PLAY_PAUSE,
    "resume": _VK_MEDIA_PLAY_PAUSE,
    "play": _VK_MEDIA_PLAY_PAUSE,
}

_MEDIA_ACTION_REPLIES: dict[str, str] = {
    "pause": "Paused.",
    "stop": "Stopped.",
    "resume": "Resuming playback.",
    "play": "Playing.",
    "play_pause": "Toggled playback.",
    "next": "Next track.",
    "previous": "Previous track.",
}

# Stage 1 Authorization Code + PKCE user scopes (playback + private + top/recent/liked library)
_SPOTIFY_SCOPES = (
    "user-read-playback-state "
    "user-modify-playback-state "
    "user-read-private "
    "user-top-read "
    "user-read-recently-played "
    "user-library-read"
)

_VAGUE_PLAY_QUERIES = {
    "",
    "music",
    "the music",
    "my music",
    "a song",
    "song",
    "songs",
    "something",
    "anything",
    "some music",
    "any music",
    "any song",
    "a track",
    "track",
    "tracks",
    "tunes",
    "some tunes",
}

_LIBRARY_SYNC_TTL_S = 600.0
_SPOTIFY_SEARCH_LIMIT_CAP = 10
_DEVICE_POLL_INTERVAL_S = 0.5
_SPOTIFY_QUERY_CACHE_TTL_S = 300.0

_SPOKEN_PAREN_RE = re.compile(
    r"\s*(?:"
    r"\(\s*(?:with|feat\.?|ft\.?|featuring|remaster(?:ed)?|live|deluxe|bonus|acoustic|remix|"
    r"radio\s+edit|single\s+version|album\s+version|explicit|clean|extended|mono|stereo|from\b|\d{4}\s+remaster)[^)]*\)"
    r"|\[\s*(?:with|feat\.?|ft\.?|featuring|remaster(?:ed)?|live|deluxe|bonus|acoustic|remix|"
    r"radio\s+edit|single\s+version|album\s+version|explicit|clean|extended|mono|stereo|from\b|\d{4}\s+remaster)[^\]]*\]"
    r")",
    re.IGNORECASE,
)
_SPOKEN_DASH_SUFFIX_RE = re.compile(
    r"\s+-\s+(?:(?:with|feat\.?|ft\.?|featuring)\b|"
    r"(?:\d{4}\s+)?remaster(?:ed)?\b|live\b|acoustic\b|deluxe\b|bonus\s+track\b|"
    r"radio\s+edit\b|single\s+version\b|album\s+version\b|remix\b|from\s+[\"'“]).*$",
    re.IGNORECASE,
)


def format_spoken_music_desc(title: str, artist: str | None = None, requested_artist: str | None = None) -> str:
    """Build a short spoken '<title> by <artist1, artist2>' string without altering raw track metadata.

    ``requested_artist`` (the artist the user asked for) is kept even when it only appears as a featured artist in
    the title, e.g. "Lost in the Fire by Gesaffelstein and The Weeknd". Reply text only; never affects selection.
    """
    raw_title = " ".join((title or "").split()).strip()
    clean_title = raw_title
    for _ in range(4):
        updated = _SPOKEN_DASH_SUFFIX_RE.sub("", clean_title).strip()
        updated = _SPOKEN_PAREN_RE.sub("", updated).strip()
        updated = strip_feat_suffix(updated).strip()
        if updated == clean_title:
            break
        clean_title = updated
    clean_title = clean_title or raw_title
    spoken_title = sanitize_tts_text(clean_title).strip() or sanitize_tts_text(raw_title).strip()

    raw_artists = [a.strip() for a in (artist or "").split(",") if a.strip()]
    norm_raw_title = f" {normalize_music_text(raw_title)} " if raw_title else " "
    norm_clean_title = f" {normalize_music_text(clean_title)} " if clean_title else " "
    kept: list[str] = []
    seen_norm: set[str] = set()
    for art in raw_artists:
        clean_art = sanitize_tts_text(art).strip()
        norm_art = normalize_music_text(art)
        if not clean_art or not norm_art or norm_art in seen_norm:
            continue
        if f" {norm_art} " in norm_raw_title:
            continue
        seen_norm.add(norm_art)
        kept.append(clean_art)
        if len(kept) >= 2:
            break
    if not kept and raw_artists:
        first_art = sanitize_tts_text(raw_artists[0]).strip()
        first_norm = normalize_music_text(raw_artists[0])
        if first_art and first_norm and f" {first_norm} " not in norm_clean_title:
            kept.append(first_art)

    norm_req = normalize_music_text(requested_artist or "")
    if norm_req:
        kept_norm = {normalize_music_text(k) for k in kept}
        for art in raw_artists:
            norm_art = normalize_music_text(art)
            if not norm_art or norm_art in kept_norm:
                continue
            if (
                norm_req == norm_art
                or f" {norm_req} " in f" {norm_art} "
                or f" {norm_art} " in f" {norm_req} "
                or fuzz.ratio(norm_req, norm_art) >= 85  # spoken "the weekend" vs "The Weeknd"
            ):
                clean_art = sanitize_tts_text(art).strip()
                if clean_art:
                    kept = kept[:1] + [clean_art]
                    return f"{spoken_title} by {' and '.join(kept)}"
                break

    if kept:
        return f"{spoken_title} by {', '.join(kept)}"
    return spoken_title


def send_media_key_windows(vk_code: int) -> None:
    """Press and release a global Windows media virtual key via user32.keybd_event."""
    user32 = ctypes.windll.user32
    user32.keybd_event(vk_code, 0, _KEYEVENTF_EXTENDEDKEY, 0)
    user32.keybd_event(vk_code, 0, _KEYEVENTF_EXTENDEDKEY | _KEYEVENTF_KEYUP, 0)


def launch_uri_via_user_shell(uri: str) -> None:
    """Open a protocol URI (e.g. spotify:search:...) through explorer.exe with shell=False."""
    import subprocess

    subprocess.Popen(["explorer.exe", uri], shell=False)


def _is_spotify_process_running() -> bool:
    """Return True if a Spotify desktop/Store process is currently active."""
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in {"spotify.exe", "spotify"} or name.startswith("spotify"):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def _clean_music_query(raw_query: str) -> str:
    """Strip common spoken filler around a song/artist request."""
    q = " ".join(raw_query.strip(" .,!?\"'").split())
    for _ in range(3):
        updated = re.sub(
            r"^(?:some|any|the\s+song|a\s+song|song|the\s+track|a\s+track|track|"
            r"music\s+called|song\s+called|track\s+called|the\s+music|music|playlist)\s+",
            "",
            q,
            flags=re.IGNORECASE,
        ).strip()
        if updated == q:
            break
        q = updated
    return q.strip(" .,!?\"'")


def _is_connection_error(exc: Exception) -> bool:
    """Return True when exc represents a socket/connection/DNS failure rather than an HTTP API error."""
    if getattr(exc, "http_status", None) is not None:
        return False
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    name = type(exc).__name__.lower()
    return any(tok in name for tok in ("connection", "timeout", "gaierror", "sslerror", "urlerror"))


def _extract_retry_after(exc: Exception) -> float | None:
    """Extract Retry-After seconds from a Spotipy 429 HTTP exception headers or message."""
    headers = getattr(exc, "headers", None)
    if isinstance(headers, dict):
        for k in ("Retry-After", "retry-after", "RETRY-AFTER"):
            val = headers.get(k)
            if val is not None:
                try:
                    return max(0.5, float(val))
                except (TypeError, ValueError):
                    pass
    msg = f"{getattr(exc, 'reason', '') or ''} {exc}"
    m = re.search(r"retry[-_\s]+after[:=\s]+(\d+(?:\.\d+)?)", msg, flags=re.IGNORECASE)
    if m:
        try:
            return max(0.5, float(m.group(1)))
        except ValueError:
            pass
    return None


def _format_spotify_error(exc: Exception) -> tuple[str, str]:
    """Return (terminal_reason, short_spoken_reason) for a Spotipy or network exception."""
    status = getattr(exc, "http_status", None)
    reason = str(getattr(exc, "reason", "") or "").strip()
    msg = str(exc or "").strip()
    exc_type = type(exc).__name__
    combined = f"{reason} {msg}".upper()

    if status == 403 or "PREMIUM_REQUIRED" in combined:
        detail = f"HTTP {status or 403} {reason or msg}".strip()
        if "PREMIUM" in combined:
            return detail, "Spotify Premium is required"
        return detail, f"Spotify denied playback (HTTP {status or 403})"
    if status == 401:
        return f"HTTP 401 {reason or msg}".strip(), "Spotify authorization expired"
    if status == 404:
        return f"HTTP 404 {reason or msg}".strip(), "No active Spotify device was found"
    if status == 429:
        return f"HTTP 429 {reason or msg}".strip(), "Spotify rate limit reached"
    if status is not None:
        return f"HTTP {status} {reason or msg}".strip(), f"Spotify returned HTTP {status}"
    return f"{exc_type}: {msg}".strip(), f"Spotify failed with {exc_type}"


@dataclass(slots=True)
class TrackCandidate:
    """Normalized music search result across Spotify and YouTube."""

    title: str
    artist: str = ""
    uri: str = ""
    track_id: str = ""
    url: str = ""
    provider: str = ""
    popularity: int = 0
    score: float = 0.0
    title_sim: float = 0.0
    artist_delta: float = 0.0
    memory_boost: float = 0.0


@dataclass(slots=True)
class LastMusicState:
    """Tracks the latest music search for 'not that one' cycling and song memory confirmation."""

    raw_heard: str
    query: str
    artist: str | None
    provider: str
    force_youtube: bool = False
    candidates: list[TrackCandidate] = field(default_factory=list)
    index: int = 0
    tried_count: int = 1


@dataclass(slots=True)
class MultiSearchTrace:
    """Records exact search queries sent, raw returned titles, and deduplication counts."""

    queries_and_titles: list[tuple[str, list[str]]] = field(default_factory=list)
    raw_total: int = 0
    deduped_total: int = 0
    collapsed_count: int = 0
    search_limit_cap: int = _SPOTIFY_SEARCH_LIMIT_CAP
    connection_error: bool = False


def _default_spotify_client_factory(
    client_id: str,
    redirect_uri: str,
    cache_path: Path,
    open_browser: bool = False,
) -> Any:
    """Construct an authenticated spotipy.Spotify client using PKCE (no client secret)."""
    import spotipy
    from spotipy.oauth2 import SpotifyPKCE

    auth_manager = SpotifyPKCE(
        client_id=client_id,
        redirect_uri=redirect_uri,
        scope=_SPOTIFY_SCOPES,
        cache_path=str(cache_path),
        open_browser=open_browser,
    )
    return spotipy.Spotify(auth_manager=auth_manager)


def _default_ytdlp_search(query: str, limit: int = 1) -> list[TrackCandidate]:
    """Query YouTube via yt-dlp without downloading audio/video."""
    import yt_dlp

    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist",
        "noplaylist": True,
        "default_search": "ytsearch",
    }
    search_spec = f"ytsearch{max(1, int(limit))}:{query}"
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(search_spec, download=False)

    entries = info.get("entries") if isinstance(info, dict) else None
    if not entries:
        return []

    results: list[TrackCandidate] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        vid_id = str(item.get("id") or "").strip()
        url = str(item.get("webpage_url") or item.get("url") or "").strip()
        if not url and vid_id:
            url = f"https://www.youtube.com/watch?v={vid_id}"
        elif url and not url.startswith("http") and vid_id:
            url = f"https://www.youtube.com/watch?v={vid_id}"
        if not url:
            continue
        title = str(item.get("title") or query).strip()
        uploader = str(item.get("uploader") or item.get("channel") or "").strip()
        results.append(
            TrackCandidate(
                title=title,
                artist=uploader,
                track_id=vid_id,
                url=url,
                provider="youtube",
            )
        )
    return results


class MediaManager:
    """Handles Spotify PKCE playback, strict ranking, multi-search, dedupe, diagnostics, and media keys."""

    def __init__(
        self,
        data_dir: Path,
        app_manager: AppManager,
        music_cfg: MusicConfig | None = None,
        send_key_fn: Callable[[int], None] = send_media_key_windows,
        uri_launch_fn: Callable[[str], None] = launch_uri_via_user_shell,
        browser_open_fn: Callable[[str], bool] = webbrowser.open,
        spotify_client_factory: Callable[..., Any] = _default_spotify_client_factory,
        yt_search_fn: Callable[[str, int], list[TrackCandidate]] = _default_ytdlp_search,
        is_spotify_running_fn: Callable[[], bool] = _is_spotify_process_running,
        sleep_fn: Callable[[float], None] = time.sleep,
        env_getter: Callable[[str], str | None] = os.environ.get,
        diag_fn: Callable[[str], None] = print,
        network: ConnectivityTracker | None = None,
        rng: random.Random | None = None,
        time_fn: Callable[[], float] = time.monotonic,
        bg_retry_delay_s: float = 4.0,
        device_poll_interval_s: float = _DEVICE_POLL_INTERVAL_S,
        wait_ack_fn: Callable[[], None] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.app_manager = app_manager
        self.music_cfg = music_cfg or MusicConfig()
        self.token_cache_path = self.data_dir / "spotify_token"
        self.store = MusicStore(self.data_dir / "music.db")
        self._send_key_fn = send_key_fn
        self._uri_launch_fn = uri_launch_fn
        self._browser_open_fn = browser_open_fn
        self._spotify_client_factory = spotify_client_factory
        self._yt_search_fn = yt_search_fn
        self._is_spotify_running_fn = is_spotify_running_fn
        self._sleep_fn = sleep_fn
        self._env_getter = env_getter
        self._diag_fn = diag_fn
        self.network = network or default_network
        self._rng = rng or random.Random()
        self._time_fn = time_fn
        self._bg_retry_delay_s = float(bg_retry_delay_s)
        self._device_poll_interval_s = max(0.2, float(device_poll_interval_s))
        self._wait_ack_fn: Callable[[], None] | None = wait_ack_fn
        self._last_music: LastMusicState | None = None
        self._pending_candidates: list[TrackCandidate] = []
        self._pending_raw_heard: str = ""
        self._pending_query: str = ""
        self._pending_artist: str | None = None
        self._pending_artist_or_song: tuple[str, TrackCandidate] | None = None
        self._prelaunch_thread: threading.Thread | None = None
        self._device_retry_thread: threading.Thread | None = None
        self._last_prelaunch_at: float = 0.0
        self._cached_device_id: str | None = None
        self._rate_limit_until: float = 0.0
        self._http_calls: int = 0
        self._last_play_success_at: float = 0.0
        # Incremented whenever a play_music turn actually starts/resumes playback (session uses it to
        # return to idle instead of listening while the song plays into the mic).
        self.playback_started_count: int = 0
        self.last_timing: dict[str, Any] = self._fresh_timing()
        self._search_cache: dict[tuple[int, str, str], tuple[float, list[CandidateScore], list[TrackCandidate], MultiSearchTrace]] = {}
        self._sp_query_cache: dict[tuple[int, str], tuple[float, list[dict[str, Any]]]] = {}
        self._defer_playback: bool = False
        self._deferred_playback: tuple[Any, str, list[str]] | None = None

    def set_wait_ack_fn(self, fn: Callable[[], None] | None) -> None:
        """Set or clear the non-blocking callback spoken when Spotify device wait exceeds 2.0 s."""
        self._wait_ack_fn = fn

    @staticmethod
    def _fresh_timing() -> dict[str, Any]:
        return {
            "prelaunch_s": 0.0,
            "search_s": 0.0,
            "rank_s": 0.0,
            "device_wait_s": 0.0,
            "device_polls": 0,
            "wake_key_s": 0.0,
            "start_playback_s": 0.0,
            "spotify_s": 0.0,
            "http_calls": 0,
        }

    def prelaunch_spotify(self) -> bool:
        """Start Spotify in the background immediately when 'spotify' is mentioned."""
        spotify_entry = self.find_spotify_app()
        if spotify_entry is None:
            return False
        self._prelaunch_spotify_async(spotify_entry)
        return True

    def clear_search_cache(self) -> None:
        """Invalidate normalized Spotify search caches."""
        self._search_cache.clear()
        self._sp_query_cache.clear()

    def set_defer_playback(self, defer: bool) -> None:
        """Control whether start_playback can be deferred until after TTS (when play_before_speak=False)."""
        self._defer_playback = bool(defer)
        if not defer:
            self._deferred_playback = None

    def flush_deferred_playback(self) -> bool:
        """Execute any deferred start_playback call after speaking."""
        pending = self._deferred_playback
        self._deferred_playback = None
        if pending is None:
            return False
        sp, device_id, uris = pending
        try:
            sp.start_playback(device_id=device_id, uris=uris)
            return True
        except Exception as exc:
            diag, _ = _format_spotify_error(exc)
            self._emit_diag("spotify_api", diag)
            return False

    @staticmethod
    def _first_artist(artist_str: str) -> str:
        first = artist_str.split(",")[0].strip() if artist_str else ""
        return sanitize_tts_text(first)

    @staticmethod
    def _tts_title(title: str) -> str:
        return sanitize_tts_text(title)

    def _emit_diag(self, provider: str, reason: str) -> None:
        line = f"[{provider}] {reason}"
        logger.warning("%s", line)
        self._diag_fn(f"{provider}: {reason}")

    def _prelaunch_spotify_async(self, spotify_entry: AppEntry) -> None:
        """Start Spotify in the background immediately when a play intent arrives."""
        if self._is_spotify_running_fn():
            return
        now = time.monotonic()
        if (now - self._last_prelaunch_at) < 5.0:
            return
        if self._prelaunch_thread is not None and self._prelaunch_thread.is_alive():
            return
        self._last_prelaunch_at = now

        def _worker() -> None:
            t_p0 = time.perf_counter()
            try:
                self.app_manager._launch_fn(spotify_entry)
            except Exception as exc:
                logger.warning("Background Spotify launch failed: %s", exc)
            finally:
                self.last_timing["prelaunch_s"] = max(
                    float(self.last_timing.get("prelaunch_s", 0.0)),
                    round(time.perf_counter() - t_p0, 3),
                )

        t = threading.Thread(target=_worker, name="JarviceSpotifyPrelaunch", daemon=True)
        self._prelaunch_thread = t
        t.start()

    def media_control(self, action: str) -> ToolResult:
        """Send a global Windows media key (pause/resume/stop/next/previous)."""
        key = action.strip().lower()
        vk = _MEDIA_ACTION_VK.get(key)
        if vk is None:
            return ToolResult(reply=f"Unknown media action {action}.", success=False)
        self._send_key_fn(vk)
        reply = _MEDIA_ACTION_REPLIES.get(key, "Done.")
        return ToolResult(reply=reply, success=True, data={"media_action": key})

    def apply_alias(self, query: str) -> str:
        """Apply music_aliases mapping (case-insensitive) when present."""
        cleaned = _clean_music_query(query)
        lowered = cleaned.lower()
        for alias_key, target in self.music_cfg.aliases.items():
            if lowered == alias_key.strip().lower():
                return target.strip()
        return cleaned

    def find_spotify_app(self) -> AppEntry | None:
        """Inspect Phase 3 AppManager index to see if Spotify is installed (without launching)."""
        entries = self.app_manager._ensure_index()
        exact = [e for e in entries if e.name.strip().lower() == "spotify"]
        if exact:
            return exact[0]
        scored = self.app_manager._score_candidates("spotify", entries)
        for score, entry in scored:
            if score >= 88.0 and "spotify" in entry.name.lower():
                return entry
        return None

    def _resolve_spotify_client_id(self) -> tuple[str, str]:
        """Return (client_id, source_label). Checks SPOTIFY_CLIENT_ID env var first, then config.yaml."""
        env_id = (self._env_getter("SPOTIFY_CLIENT_ID") or "").strip()
        if env_id:
            return env_id, "SPOTIFY_CLIENT_ID env var"
        cfg_id = (self.music_cfg.spotify_client_id or "").strip()
        if cfg_id:
            return cfg_id, "config.yaml (music_spotify_client_id)"
        return "", "unset"

    def _get_spotify_client(self, open_browser: bool = False) -> tuple[Any | None, str | None, str | None]:
        """Return (sp_client, terminal_diag_reason, spoken_reason) using PKCE user token only."""
        client_id, _ = self._resolve_spotify_client_id()
        if not client_id:
            return (
                None,
                "Spotify Client ID not set (set SPOTIFY_CLIENT_ID env var or music_spotify_client_id in config.yaml)",
                "Spotify login isn't set up",
            )
        if not open_browser and not self.token_cache_path.exists():
            return None, "no token, run --spotify-login", "Spotify login isn't set up"
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            sp = self._spotify_client_factory(
                client_id=client_id,
                redirect_uri=self.music_cfg.redirect_uri,
                cache_path=self.token_cache_path,
                open_browser=open_browser,
            )
            if not open_browser and hasattr(sp, "auth_manager"):
                auth_mgr = sp.auth_manager
                cache_handler = getattr(auth_mgr, "cache_handler", None)
                cached = cache_handler.get_cached_token() if cache_handler else None
                if cached is None:
                    return None, "no valid cached token, run --spotify-login", "Spotify needs you to log in"
                cached_scopes = set(str(cached.get("scope") or "").split())
                needed_scopes = set(_SPOTIFY_SCOPES.split())
                if cached_scopes and not needed_scopes.issubset(cached_scopes):
                    missing = sorted(needed_scopes - cached_scopes)
                    return (
                        None,
                        f"token missing new Stage 1 scopes ({', '.join(missing)}); run --spotify-login",
                        "Spotify needs a quick re-login for the new library permissions",
                    )
            return sp, None, None
        except Exception as exc:
            diag, spoken = _format_spotify_error(exc)
            return None, diag, spoken

    def sync_user_library(self, sp: Any, force: bool = False) -> dict[str, str]:
        """Cache top tracks, top artists, recently played, and saved songs into data/music.db."""
        last_sync = self.store.get_meta("last_library_sync")
        stats_now = self.store.get_library_stats()
        if not force and last_sync:
            try:
                if (
                    (time.time() - float(last_sync)) < _LIBRARY_SYNC_TTL_S
                    and stats_now["tracks"] > 0
                    and stats_now["top_artists"] > 0
                ):
                    return {
                        "top_tracks": self.store.get_meta("endpoint_top_tracks") or "cached",
                        "top_artists": self.store.get_meta("endpoint_top_artists") or "cached",
                        "recently_played": self.store.get_meta("endpoint_recently_played") or "cached",
                        "saved_tracks": self.store.get_meta("endpoint_saved_tracks") or "cached",
                    }
            except ValueError:
                pass

        statuses: dict[str, str] = {}
        track_endpoints = (
            ("top_tracks", "current_user_top_tracks", "top"),
            ("recently_played", "current_user_recently_played", "recent"),
            ("saved_tracks", "current_user_saved_tracks", "liked"),
        )
        for ep_name, method_name, source_tag in track_endpoints:
            fn = getattr(sp, method_name, None)
            if fn is None:
                statuses[ep_name] = "skipped"
                continue
            try:
                resp = fn(limit=50)
                items = (resp or {}).get("items") or []
                stored = self.store.upsert_library_tracks(items, source_tag=source_tag)
                msg = f"ok ({stored} tracks)"
            except Exception as exc:
                diag, _ = _format_spotify_error(exc)
                msg = f"restricted ({diag})"
                logger.warning("Spotify endpoint %s restricted/failed: %s", ep_name, diag)
            statuses[ep_name] = msg
            self.store.set_meta(f"endpoint_{ep_name}", msg)

        top_art_fn = getattr(sp, "current_user_top_artists", None)
        if top_art_fn is not None:
            try:
                resp = top_art_fn(limit=20)
                art_items = (resp or {}).get("items") or []
                stored_art = self.store.upsert_top_artists(art_items)
                msg = f"ok ({stored_art} artists)"
            except Exception as exc:
                diag, _ = _format_spotify_error(exc)
                msg = f"restricted ({diag})"
                logger.warning("Spotify endpoint top_artists restricted/failed: %s", diag)
            statuses["top_artists"] = msg
            self.store.set_meta("endpoint_top_artists", msg)

        self.store.set_meta("last_library_sync", str(time.time()))
        return statuses

    def spotify_login(self) -> tuple[bool, str]:
        """Interactive Spotify PKCE login for `--spotify-login` CLI mode."""
        client_id, _ = self._resolve_spotify_client_id()
        if not client_id:
            return (
                False,
                "Spotify Client ID is not set (checked SPOTIFY_CLIENT_ID env var and music_spotify_client_id in config.yaml).\n"
                "Create a free Spotify app in the Spotify Developer Dashboard with redirect URI\n"
                f"  {self.music_cfg.redirect_uri}\n"
                "then either set in PowerShell:\n"
                '  $env:SPOTIFY_CLIENT_ID = "<your_client_id>"\n'
                "OR set music_spotify_client_id in config.yaml, and run:\n"
                "  python -m jarvice --spotify-login",
            )
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            sp = self._spotify_client_factory(
                client_id=client_id,
                redirect_uri=self.music_cfg.redirect_uri,
                cache_path=self.token_cache_path,
                open_browser=True,
            )
            profile = sp.current_user() or {}
            sync_report = self.sync_user_library(sp, force=True)
        except Exception as exc:
            return False, f"Spotify login failed: {exc}"

        display_name = profile.get("display_name") or profile.get("id") or "Spotify user"
        product = str(profile.get("product") or "unknown").lower()
        ep_lines = ", ".join(f"{k}={v}" for k, v in sync_report.items())
        return (
            True,
            f"Signed in to Spotify as {display_name} (plan: {product}).\n"
            f"Token cached at {self.token_cache_path}\n"
            f"Library sync (data/music.db): {ep_lines}",
        )

    def spotify_status(self) -> tuple[bool, str]:
        """Diagnostic report for `--spotify-status`: Client ID source, token validity, plan, cache, devices."""
        lines: list[str] = []
        client_id, source = self._resolve_spotify_client_id()
        if client_id:
            lines.append(f"Spotify Client ID: set (source: {source})")
        else:
            lines.append(
                "Spotify Client ID: NOT SET (checked SPOTIFY_CLIENT_ID env var and music_spotify_client_id in config.yaml)"
            )
        token_exists = self.token_cache_path.exists()
        lines.append(f"Token cache ({self.token_cache_path}): {'exists' if token_exists else 'NOT FOUND'}")

        if not client_id or not token_exists:
            lines.append(
                "Status: unavailable (set SPOTIFY_CLIENT_ID or config.yaml music_spotify_client_id, and run --spotify-login)."
            )
            return False, "\n".join(lines)

        try:
            sp = self._spotify_client_factory(
                client_id=client_id,
                redirect_uri=self.music_cfg.redirect_uri,
                cache_path=self.token_cache_path,
                open_browser=False,
            )
            auth_mgr = getattr(sp, "auth_manager", None)
            if auth_mgr is not None:
                cache_handler = getattr(auth_mgr, "cache_handler", None)
                cached = cache_handler.get_cached_token() if cache_handler else None
                if cached is None:
                    lines.append("Token validity: missing/invalid (run --spotify-login)")
                    return False, "\n".join(lines)
                cached_scopes = set(str(cached.get("scope") or "").split())
                needed_scopes = set(_SPOTIFY_SCOPES.split())
                if cached_scopes and not needed_scopes.issubset(cached_scopes):
                    missing = sorted(needed_scopes - cached_scopes)
                    lines.append(
                        f"Token scopes outdated (missing {', '.join(missing)}) -> re-run --spotify-login"
                    )
                    return False, "\n".join(lines)
                if hasattr(auth_mgr, "validate_token"):
                    refreshed = auth_mgr.validate_token(cached)
                    lines.append(f"Token validity: {'valid' if refreshed else 'invalid/expired'}")
            profile = sp.current_user() or {}
            product = profile.get("product") or "unknown"
            display_name = profile.get("display_name") or profile.get("id") or "unknown"
            lines.append(f"Account: {display_name} | plan (product): {product}")

            sync_report = self.sync_user_library(sp, force=False)
            stats = self.store.get_library_stats()
            lines.append(
                f"Library cache ({self.store.db_path}): {stats['tracks']} tracks, "
                f"{stats['top_artists']} top artists, {stats['memory']} remembered queries"
            )
            lines.append("Endpoints: " + ", ".join(f"{k}={v}" for k, v in sync_report.items()))

            dev_resp = sp.devices() or {}
            devices = [d for d in (dev_resp.get("devices") or []) if isinstance(d, dict)]
            if devices:
                lines.append(f"Devices ({len(devices)}):")
                for dev in devices:
                    active_mark = "*" if dev.get("is_active") else "-"
                    lines.append(
                        f"  [{active_mark}] {dev.get('name', '?')} "
                        f"(type={dev.get('type', '?')}, id={dev.get('id', '?')})"
                    )
            else:
                lines.append("Devices (0): none active (open Spotify desktop app)")
            return True, "\n".join(lines)
        except Exception as exc:
            diag, _ = _format_spotify_error(exc)
            lines.append(f"Spotify API error: {diag}")
            return False, "\n".join(lines)

    def _search_multi_spotify(
        self,
        sp: Any,
        resolved_query: str,
        artist: str | None,
        lib_hits: list[Any],
    ) -> tuple[list[dict[str, Any]], MultiSearchTrace, str | None, str | None]:
        """Run 2-3 searches (capped at limit=10 per call), merge results, and preserve trace info."""
        trace = MultiSearchTrace()
        clean_artist = (artist or "").strip()
        queries: list[str] = []

        if clean_artist:
            queries.append(f"track:{resolved_query} artist:{clean_artist}")
            queries.append(f"{resolved_query} {clean_artist}")
        else:
            queries.append(resolved_query)
            if resolved_query.lower().startswith("a ") and len(resolved_query) > 3:
                no_art = resolved_query[2:].strip()
                if no_art and no_art not in queries:
                    queries.append(no_art)
            else:
                quoted = f'track:"{resolved_query}"'
                if quoted not in queries:
                    queries.append(quoted)

        merged_raw: list[dict[str, Any]] = []
        last_err_diag: str | None = None
        last_err_spoken: str | None = None
        target_norm = normalize_music_text(resolved_query)

        def _run_one(q_str: str) -> list[dict[str, Any]]:
            nonlocal last_err_diag, last_err_spoken
            norm_op_q = " ".join(re.sub(r"[-_]+", " ", q_str.lower()).split())
            cache_k = (id(sp), norm_op_q)
            now_t = self._time_fn()
            cached_q = self._sp_query_cache.get(cache_k)
            if cached_q is not None and (now_t - cached_q[0]) < _SPOTIFY_QUERY_CACHE_TTL_S:
                raw = [dict(x) for x in cached_q[1]]
            else:
                if now_t < self._rate_limit_until:
                    rem = round(self._rate_limit_until - now_t, 1)
                    last_err_diag = f"HTTP 429 backoff ({rem}s remaining)"
                    last_err_spoken = "Spotify rate limit reached"
                    trace.queries_and_titles.append((q_str, [f"<BACKOFF: {last_err_diag}>"]))
                    return []
                try:
                    self._http_calls += 1
                    resp = sp.search(q=q_str, type="track", limit=_SPOTIFY_SEARCH_LIMIT_CAP)
                    raw = [x for x in (((resp or {}).get("tracks") or {}).get("items")) or [] if isinstance(x, dict)]
                    self._sp_query_cache[cache_k] = (now_t, [dict(x) for x in raw])
                except Exception as exc:
                    if getattr(exc, "http_status", None) == 429:
                        ra = _extract_retry_after(exc) or 3.0
                        self._rate_limit_until = self._time_fn() + ra
                    if _is_connection_error(exc):
                        trace.connection_error = True
                    last_err_diag, last_err_spoken = _format_spotify_error(exc)
                    trace.queries_and_titles.append((q_str, [f"<ERROR: {last_err_diag}>"]))
                    return []

            titles = []
            for idx, it in enumerate(raw):
                copy_it = dict(it)
                copy_it["_search_rank"] = idx
                merged_raw.append(copy_it)
                art_str = ", ".join(str(a.get("name", "")) for a in (it.get("artists") or []) if isinstance(a, dict))
                titles.append(f"{it.get('name', '?')} — {art_str}" if art_str else str(it.get("name", "?")))
            trace.queries_and_titles.append((q_str, titles))
            return raw

        capped_queries = queries[:2]
        for idx_q, q_str in enumerate(capped_queries):
            raw_res = _run_one(q_str)
            # If first search already yielded a strong clean title match, avoid unnecessary 2nd search HTTP call
            if idx_q == 0 and not clean_artist and target_norm and raw_res:
                has_clean_exact = any(
                    normalize_music_text(strip_feat_suffix(str(it.get("name") or ""))) == target_norm
                    or normalize_music_text(str(it.get("name") or "")) == target_norm
                    for it in raw_res
                )
                if has_clean_exact:
                    break

        trace.raw_total = len(merged_raw)
        if not merged_raw:
            return [], trace, (last_err_diag or "no track results found"), (last_err_spoken or "Spotify found no matching tracks")
        return merged_raw, trace, None, None

    def _fetch_artist_metrics_safe(self, sp: Any, raw_items: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
        """Best-effort batched sp.artists() lookup; caches Dev Mode 403 restriction cleanly."""
        if self.store.get_meta("endpoint_artists_batch") == "restricted":
            return {}
        fn = getattr(sp, "artists", None)
        if fn is None or not raw_items:
            return {}
        ids: list[str] = []
        seen: set[str] = set()
        for it in raw_items:
            for a in (it.get("artists") or []):
                if isinstance(a, dict) and a.get("id"):
                    aid = str(a["id"]).strip()
                    if aid and aid not in seen:
                        seen.add(aid)
                        ids.append(aid)
        if not ids:
            return {}
        spotipy_logger = logging.getLogger("spotipy.client")
        prev_level = spotipy_logger.level
        spotipy_logger.setLevel(logging.CRITICAL)
        try:
            if self._time_fn() < self._rate_limit_until:
                return {}
            self._http_calls += 1
            resp = fn(ids[:50])
            out: dict[str, tuple[int, int]] = {}
            for art in ((resp or {}).get("artists") or []):
                if not isinstance(art, dict) or not art.get("id"):
                    continue
                pop = int(art.get("popularity") or 0)
                fol = int(((art.get("followers") or {}).get("total")) or 0)
                if pop > 0 or fol > 0:
                    out[str(art["id"])] = (pop, fol)
            return out
        except Exception as exc:
            status = getattr(exc, "http_status", None)
            if status in {401, 403}:
                self.store.set_meta("endpoint_artists_batch", "restricted")
            return {}
        finally:
            spotipy_logger.setLevel(prev_level)

    def spotify_test(self, song: str) -> tuple[bool, str]:
        """Diagnostic search + desktop playback test for `--spotify-test \"<song>\"`."""
        lines: list[str] = []
        sp, diag, _ = self._get_spotify_client(open_browser=False)
        if sp is None:
            return False, f"spotify_api: {diag}"

        self.sync_user_library(sp, force=False)
        resolved = self.apply_alias(song)
        scored, candidates, trace, err_diag, _ = self._fetch_and_rank_spotify(sp, song, resolved, artist=None)
        if err_diag and not candidates:
            return False, f"Search failed: {err_diag}"

        lines.append(
            f"Query: {song!r} -> {len(trace.queries_and_titles)} searches "
            f"(limit={trace.search_limit_cap}, merged {trace.collapsed_count} duplicates)"
        )
        passing = [sc for sc in scored if sc.title_sim >= self.music_cfg.min_title_score]
        if not passing:
            lines.append(
                f"HARD STOP: top title score ({scored[0].title_sim if scored else 0.0:.1f}) < min_title_score ({self.music_cfg.min_title_score:.1f})."
            )
            return False, "\n".join(lines)

        lines.append("Top 3 ranked results:")
        for idx, sc in enumerate(passing[:3], start=1):
            lines.append(f"  {idx}. {sc.title} — {sc.artist} (score={sc.total_score}, title_sim={sc.title_sim}, {sc.uri})")

        spotify_entry = self.find_spotify_app()
        device_id, dev_diag, _ = self._ensure_spotify_desktop_device(sp, spotify_entry)
        if not device_id:
            lines.append(f"Device error: {dev_diag}")
            return False, "\n".join(lines)

        top = passing[0]
        try:
            sp.start_playback(device_id=device_id, uris=[top.uri])
        except Exception as exc:
            err_diag, _ = _format_spotify_error(exc)
            lines.append(f"start_playback({top.uri}) failed: {err_diag}")
            return False, "\n".join(lines)

        lines.append(f"HTTP 204 No Content: started playback of {top.title} by {top.artist} on device {device_id}")
        return True, "\n".join(lines)

    def spotify_debug(self, phrase: str) -> tuple[bool, str]:
        """Print exact queries, raw titles, merged duplicates, raw rapidfuzz subscores, boosts & pick."""
        lines: list[str] = []
        raw = phrase.strip()
        resolved = self.apply_alias(raw)
        lines.append(
            f"Phrase: {raw!r} | Alias-resolved: {resolved!r} | min_title_score={self.music_cfg.min_title_score:.1f}"
        )

        if is_non_title_phrase(raw):
            lines.append("Guard: NON-TITLE PHRASE -> will NOT auto-play (asks 'Which song?').")

        mem = self.store.get_memory(raw)
        lines.append(f"Song memory hit: {f'{mem.title} by {mem.artist} ({mem.uri})' if mem else 'none'}")

        lib_hits = self.store.search_library(
            resolved, min_title_score=self.music_cfg.min_title_score, limit=5
        )
        if lib_hits:
            lines.append(
                f"Library matches (data/music.db, strict min_title={self.music_cfg.min_title_score:.0f}): "
                + "; ".join(f"{h.title} — {h.artist} [sim={h.match_score}, {h.source_flags}]" for h in lib_hits)
            )
        else:
            lines.append(
                f"Library matches (data/music.db, strict min_title={self.music_cfg.min_title_score:.0f}): none"
            )

        sp, diag, _ = self._get_spotify_client(open_browser=False)
        if sp is None:
            lines.append(f"Spotify API skipped ({diag}); offline debug complete.")
            return False, "\n".join(lines)

        self.sync_user_library(sp, force=False)
        scored, _, trace, err_diag, _ = self._fetch_and_rank_spotify(sp, raw, resolved, artist=None)
        lines.append(f"Search cap per call: limit={trace.search_limit_cap}")
        for q_idx, (q_sent, raw_titles) in enumerate(trace.queries_and_titles, start=1):
            lines.append(f"  Query #{q_idx}: {q_sent!r} -> {len(raw_titles)} items: {raw_titles}")
        lines.append(
            f"Dedupe: {trace.raw_total} raw items -> {trace.deduped_total} unique "
            f"(collapsed {trace.collapsed_count} duplicates, keeping album versions)"
        )

        if err_diag and not scored:
            lines.append(f"Search error: {err_diag}")
            return False, "\n".join(lines)

        lines.append(f"Ranked Candidates ({len(scored)}):")
        for idx, sc in enumerate(scored, start=1):
            sub_str = (
                f"title_sim={sc.title_sim:.1f} [full={sc.full_ratio:.1f}, WRatio={sc.wratio:.1f}, "
                f"token_set={sc.token_set_ratio:.1f}, partial={sc.partial_ratio:.1f}, exact=+{sc.exact_bonus:.0f}]"
            )
            sig_str = (
                f"phon={sc.phonetic_sim:.0f}, rank=+{sc.rank_bonus:.1f}(#{sc.search_rank + 1}), "
                f"alb={sc.album_bonus:+.0f}({sc.album_type or '?'}), pop={sc.popularity}->+{sc.popularity_score:.1f}, "
                f"top_art=+{sc.top_artist_bonus:.0f}, lib=+{sc.library_boost:.0f}, mem=+{sc.memory_boost:.0f}"
            )
            pen_parts: list[str] = []
            if sc.uploader_penalty:
                pen_parts.append(f"up_pen=-{sc.uploader_penalty:.0f}")
            if sc.penalty:
                pen_parts.append(f"var_pen=-{sc.penalty:.0f}{sc.penalty_tags}")
            if sc.merged_count:
                pen_parts.append(f"merged={sc.merged_count}")
            extra = (" | " + ", ".join(pen_parts)) if pen_parts else ""
            lines.append(f"  #{idx} [{sc.total_score:6.1f}] {sc.title} — {sc.artist} ({sc.album}) | {sc.uri}")
            lines.append(f"       {sub_str}")
            lines.append(f"       {sig_str}{extra}")

        passing = [c for c in scored if c.title_sim >= self.music_cfg.min_title_score]
        if not passing:
            lines.append(
                f"Final decision: HARD STOP (best title_sim < {self.music_cfg.min_title_score:.1f}) -> "
                f"\"I couldn't find {raw}, boss. Should I try YouTube?\""
            )
        else:
            tie_cand = self._find_artist_tie_candidate(passing)
            top = passing[0]
            if tie_cand is not None:
                lines.append(
                    f"Final decision: ARTIST TIE (<{self.music_cfg.artist_tie_threshold:.1f} gap) -> "
                    f"\"{top.title} by {top.artist}, or by {tie_cand.artist}?\""
                )
            elif self._is_high_confidence(raw, top):
                lines.append(f"Final decision: AUTO-PLAY -> {top.title} by {top.artist} ({top.uri})")
            else:
                lines.append(f"Final decision: LOW CONFIDENCE -> \"Did you mean {top.title} by {top.artist}?\"")
        return True, "\n".join(lines)

    def _fetch_and_rank_spotify(
        self,
        sp: Any,
        raw_heard: str,
        resolved_query: str,
        artist: str | None = None,
    ) -> tuple[list[CandidateScore], list[TrackCandidate], MultiSearchTrace, str | None, str | None]:
        """Run strict library pre-check, wider multi-search, album dedupe, and strict scoring."""
        min_title = float(self.music_cfg.min_title_score)
        norm_q = normalize_music_text(resolved_query)
        norm_art = normalize_music_text(artist or "")
        cache_key = (id(sp), norm_q, norm_art)
        now_t = self._time_fn()
        cached = self._search_cache.get(cache_key) if norm_q else None
        if cached is not None and (now_t - cached[0]) < _SPOTIFY_QUERY_CACHE_TTL_S:
            _, c_scored, c_cands, c_trace = cached
            return list(c_scored), list(c_cands), c_trace, None, None

        mem = self.store.get_memory(raw_heard)
        lib_hits = self.store.search_library(
            resolved_query, artist=artist, min_title_score=min_title, limit=5
        )

        t_s0 = time.perf_counter()
        merged_raw, trace, err_diag, err_spoken = self._search_multi_spotify(
            sp, resolved_query, artist=artist, lib_hits=lib_hits
        )
        self.last_timing["search_s"] = round(
            float(self.last_timing.get("search_s", 0.0)) + (time.perf_counter() - t_s0),
            3,
        )

        lib_ids, lib_uris, lib_artists = self.store.get_library_track_keys()
        top_art_norm = {norm for _, norm in self.store.get_top_artists()}

        # Ensure strict library hits or memory hits remain eligible if search didn't return them
        seen_uris = {str(it.get("uri") or "") for it in merged_raw}
        for idx, h in enumerate(lib_hits):
            if h.uri not in seen_uris:
                merged_raw.append(
                    {
                        "id": h.track_id,
                        "uri": h.uri,
                        "name": h.title,
                        "artist": h.artist,
                        "popularity": h.popularity,
                        "_search_rank": 9,
                    }
                )
                seen_uris.add(h.uri)
        if mem and mem.uri not in seen_uris:
            merged_raw.append(
                {
                    "id": mem.track_id,
                    "uri": mem.uri,
                    "name": mem.title,
                    "artist": mem.artist,
                    "popularity": 0,
                    "_search_rank": 9,
                }
            )

        if not merged_raw:
            return [], [], trace, err_diag, err_spoken

        t_rank0 = time.perf_counter()
        deduped, collapsed = dedupe_spotify_items(merged_raw, library_track_ids=lib_ids)
        trace.deduped_total = len(deduped)
        trace.collapsed_count = collapsed

        # Only pay an extra sp.artists() HTTP call when popularity=0 ties ambiguous candidates
        art_metrics: dict[str, tuple[int, int]] = {}
        if (
            len(deduped) >= 2
            and all(int(d.get("popularity") or 0) == 0 for d in deduped[:2])
            and normalize_music_text(str(deduped[0].get("name") or ""))
            == normalize_music_text(str(deduped[1].get("name") or ""))
        ):
            art_metrics = self._fetch_artist_metrics_safe(sp, deduped)

        # Always score strictly against the actual query the user asked for (never replace rank_target with another track's title)
        scored = score_and_rank_candidates(
            resolved_query,
            deduped,
            artist=artist,
            library_track_ids=lib_ids,
            library_uris=lib_uris,
            library_artists_norm=lib_artists,
            top_artists_norm=top_art_norm,
            artist_metrics=art_metrics,
            memory_uri=mem.uri if mem else None,
            min_title_score=min_title,
        )
        self.last_timing["rank_s"] = max(
            self.last_timing.get("rank_s", 0.0), time.perf_counter() - t_rank0
        )
        candidates = [
            TrackCandidate(
                title=sc.title,
                artist=sc.artist,
                uri=sc.uri,
                track_id=sc.track_id,
                provider="spotify",
                popularity=sc.popularity,
                score=sc.total_score,
                title_sim=sc.title_sim,
                artist_delta=sc.artist_delta,
                memory_boost=sc.memory_boost,
            )
            for sc in scored
        ]
        if norm_q and not trace.connection_error and not err_diag:
            self._search_cache[cache_key] = (now_t, list(scored), list(candidates), trace)
        return scored, candidates, trace, None, None

    def _find_artist_tie_candidate(self, passing: list[CandidateScore]) -> CandidateScore | None:
        if len(passing) < 2:
            return None
        top1 = passing[0]
        if top1.memory_boost > 0:
            return None
        t1_artist = normalize_music_text(top1.artist)
        tie_gap = float(self.music_cfg.artist_tie_threshold)
        for cand in passing[1:]:
            if normalize_music_text(cand.artist) == t1_artist:
                continue
            if (top1.total_score - cand.total_score) < tie_gap:
                return cand
            break
        return None

    def _is_high_confidence(self, raw_heard: str, top: CandidateScore | TrackCandidate) -> bool:
        min_title = float(self.music_cfg.min_title_score)
        if top.title_sim < min_title:
            return False
        if top.memory_boost > 0:
            return True
        if is_non_title_phrase(raw_heard):
            return False
        if top.artist_delta < -10.0:
            return False
        if top.artist_delta >= 20.0 and top.title_sim >= min_title:
            return True
        has_user_signal = isinstance(top, CandidateScore) and (top.library_boost > 0 or top.top_artist_bonus > 0)
        if has_user_signal and top.title_sim >= max(min_title, 74.0):
            return True
        return top.title_sim >= 82.0

    @staticmethod
    def _pick_desktop_device(devices: list[dict]) -> str | None:
        computers = [d for d in devices if str(d.get("type") or "").lower() == "computer" and d.get("id")]
        for dev in computers:
            if dev.get("is_active"):
                return str(dev["id"])
        if computers:
            return str(computers[0]["id"])
        return None

    def _ensure_spotify_desktop_device(
        self,
        sp: Any,
        spotify_entry: AppEntry | None,
        *,
        force_refresh: bool = False,
        single_poll: bool = False,
    ) -> tuple[str | None, str | None, str | None]:
        """Poll devices every 0.5s up to device_wait_s (respecting 429 Retry-After) with media Play key wake."""
        if not force_refresh and self._cached_device_id:
            return self._cached_device_id, None, None

        t_wait0 = time.perf_counter()
        t_wait_clock0 = self._time_fn()
        wait_ack_sent = False
        last_diag: str | None = None
        last_spoken: str | None = None
        woke_idle = False
        wait_s = min(10.0, max(0.0, float(self.music_cfg.device_wait_s)))
        poll_interval = self._device_poll_interval_s
        deadline = t_wait_clock0 + wait_s

        def _maybe_fire_wait_ack() -> None:
            nonlocal wait_ack_sent
            if (
                not wait_ack_sent
                and bool(getattr(self.music_cfg, "wait_ack", True))
                and self._wait_ack_fn is not None
                and (self._time_fn() - t_wait_clock0) > 2.0
            ):
                wait_ack_sent = True
                self.last_timing["wait_ack_spoken"] = True
                try:
                    self._wait_ack_fn()
                except Exception:
                    pass

        def _poll_once() -> tuple[str | None, float | None, bool]:
            nonlocal last_diag, last_spoken
            now_t = self._time_fn()
            if now_t < self._rate_limit_until:
                rem = max(0.5, self._rate_limit_until - now_t)
                last_diag = f"HTTP 429 rate limit backoff ({rem:.1f}s)"
                last_spoken = "Spotify rate limit reached"
                return None, rem, True
            try:
                self._http_calls += 1
                self.last_timing["device_polls"] = int(self.last_timing.get("device_polls", 0)) + 1
                data = sp.devices() or {}
            except Exception as exc:
                status = getattr(exc, "http_status", None)
                ra = _extract_retry_after(exc) if status == 429 else None
                if status == 429:
                    wait_ra = ra if ra is not None else 3.0
                    self._rate_limit_until = self._time_fn() + wait_ra
                    last_diag, last_spoken = _format_spotify_error(exc)
                    return None, wait_ra, True
                last_diag, last_spoken = _format_spotify_error(exc)
                return None, None, False
            devices = [d for d in (data.get("devices") or []) if isinstance(d, dict) and d.get("id")]
            return self._pick_desktop_device(devices), None, False

        try:
            dev_id, retry_wait, is_rate_limit = _poll_once()
            if dev_id:
                self._cached_device_id = dev_id
                return dev_id, None, None
            if last_diag is not None and not is_rate_limit:
                return None, last_diag, last_spoken
            if single_poll:
                return None, (last_diag or "no desktop device found"), (last_spoken or "Spotify didn't show an active desktop device")

            if spotify_entry is not None and not self._is_spotify_running_fn():
                self._prelaunch_spotify_async(spotify_entry)

            while True:
                _maybe_fire_wait_ack()
                remaining = deadline - self._time_fn()
                if remaining <= 0.0:
                    if is_rate_limit and last_diag is not None:
                        return None, last_diag, last_spoken
                    wait_label = int(round(wait_s))
                    return (
                        None,
                        f"no desktop device after {wait_label} s",
                        "Spotify didn't show an active desktop device",
                    )

                if is_rate_limit and retry_wait is not None:
                    step = max(poll_interval, retry_wait)
                    if step > remaining + 0.05:
                        return None, last_diag, last_spoken
                    self._sleep_fn(step)
                else:
                    if not woke_idle and self._is_spotify_running_fn():
                        woke_idle = True
                        t_wk0 = time.perf_counter()
                        try:
                            self._send_key_fn(_VK_MEDIA_PLAY_PAUSE)
                        except Exception:
                            pass
                        try:
                            self._uri_launch_fn("spotify:")
                        except Exception:
                            pass
                        self.last_timing["wake_key_s"] = round(
                            float(self.last_timing.get("wake_key_s", 0.0)) + (time.perf_counter() - t_wk0),
                            3,
                        )
                    step = min(poll_interval, remaining)
                    if step > 0.0:
                        self._sleep_fn(step)

                _maybe_fire_wait_ack()
                last_diag = None
                last_spoken = None
                dev_id, retry_wait, is_rate_limit = _poll_once()
                if dev_id:
                    self._cached_device_id = dev_id
                    return dev_id, None, None
                if last_diag is not None and not is_rate_limit:
                    return None, last_diag, last_spoken
        finally:
            self.last_timing["device_wait_s"] = round(
                float(self.last_timing.get("device_wait_s", 0.0)) + (time.perf_counter() - t_wait0),
                3,
            )

    def _schedule_device_playback_retry(
        self,
        sp: Any,
        chosen: TrackCandidate,
        spotify_entry: AppEntry | None,
    ) -> None:
        """Open Spotify and retry device lookup once in ~4s in the background; start playback if ready."""
        if spotify_entry is not None and not self._is_spotify_running_fn():
            self._prelaunch_spotify_async(spotify_entry)

        def _worker() -> None:
            try:
                self._sleep_fn(self._bg_retry_delay_s)
                if self._time_fn() < self._rate_limit_until:
                    return
                data = sp.devices() or {}
                devices = [d for d in (data.get("devices") or []) if isinstance(d, dict) and d.get("id")]
                dev_id = self._pick_desktop_device(devices)
                if dev_id:
                    self._cached_device_id = dev_id
                    sp.start_playback(device_id=dev_id, uris=[chosen.uri])
                    self._last_play_success_at = self._time_fn()
            except Exception as exc:
                if getattr(exc, "http_status", None) == 429:
                    ra = _extract_retry_after(exc) or 3.0
                    self._rate_limit_until = self._time_fn() + ra
                logger.debug("Background device retry ended: %s", exc)

        t = threading.Thread(target=_worker, name="JarviceDeviceRetry", daemon=True)
        self._device_retry_thread = t
        t.start()

    def _resume_anything(self, spotify_entry: AppEntry | None) -> ToolResult:
        """For 'anything' / 'surprise me' / 'any song': resume Spotify API playback, else media Play key."""
        sp, diag, _ = self._get_spotify_client(open_browser=False)
        if sp is not None and spotify_entry is not None:
            device_id, dev_diag, _ = self._ensure_spotify_desktop_device(sp, spotify_entry)
            if device_id:
                try:
                    sp.start_playback(device_id=device_id)
                    self.playback_started_count += 1
                    return ToolResult(reply="Resuming playback on Spotify.", success=True, data={"provider": "spotify_api"})
                except Exception as exc:
                    err_diag, _ = _format_spotify_error(exc)
                    self._emit_diag("spotify_api", err_diag)
            elif dev_diag:
                self._emit_diag("spotify_api", dev_diag)
        elif diag:
            self._emit_diag("spotify_api", diag)

        self._send_key_fn(_VK_MEDIA_PLAY_PAUSE)
        self.playback_started_count += 1
        return ToolResult(reply="Resuming playback.", success=True, data={"media_action": "play"})

    def _play_chosen_spotify_candidate(
        self,
        sp: Any,
        spotify_entry: AppEntry,
        candidates: list[TrackCandidate],
        index: int,
        raw_heard: str,
        resolved_query: str,
        artist: str | None,
        *,
        record_memory: bool = True,
        increment_tried: bool = False,
    ) -> tuple[bool, str | None, str | None, str | None]:
        if index >= len(candidates):
            return False, None, "no more candidate tracks", "No more matching tracks on Spotify"

        chosen = candidates[index]
        used_cached_device = bool(self._cached_device_id)
        device_id, dev_diag, dev_spoken = self._ensure_spotify_desktop_device(sp, spotify_entry)
        if not device_id:
            if dev_diag and "no desktop device" in dev_diag:
                self._schedule_device_playback_retry(sp, chosen, spotify_entry)
            return False, None, dev_diag, dev_spoken

        if self._defer_playback and not self.music_cfg.play_before_speak:
            self._deferred_playback = (sp, device_id, [chosen.uri])
        else:
            t_pb0 = time.perf_counter()
            try:
                self._http_calls += 1
                sp.start_playback(device_id=device_id, uris=[chosen.uri])
                self.last_timing["start_playback_s"] = round(time.perf_counter() - t_pb0, 3)
            except Exception as exc:
                status = getattr(exc, "http_status", None)
                combined_err = f"{getattr(exc, 'reason', '') or ''} {exc}".upper()
                if status == 429:
                    ra = _extract_retry_after(exc) or 3.0
                    self._rate_limit_until = self._time_fn() + ra
                if used_cached_device and (status == 404 or "NO_ACTIVE_DEVICE" in combined_err or "DEVICE NOT FOUND" in combined_err):
                    self._cached_device_id = None
                    device_id, dev_diag, dev_spoken = self._ensure_spotify_desktop_device(
                        sp, spotify_entry, force_refresh=True, single_poll=True
                    )
                    if not device_id:
                        if dev_diag and "no desktop device" in dev_diag:
                            self._schedule_device_playback_retry(sp, chosen, spotify_entry)
                        return False, None, dev_diag, dev_spoken
                    t_pb1 = time.perf_counter()
                    try:
                        self._http_calls += 1
                        sp.start_playback(device_id=device_id, uris=[chosen.uri])
                        self.last_timing["start_playback_s"] = round(time.perf_counter() - t_pb1, 3)
                    except Exception as exc2:
                        err_diag, err_spoken = _format_spotify_error(exc2)
                        return False, None, err_diag, err_spoken
                else:
                    if status == 404 or "NO_ACTIVE_DEVICE" in combined_err:
                        self._cached_device_id = None
                    err_diag, err_spoken = _format_spotify_error(exc)
                    return False, None, err_diag, err_spoken

        prev_tried = self._last_music.tried_count if (self._last_music and increment_tried) else 0
        self._last_music = LastMusicState(
            raw_heard=raw_heard,
            query=resolved_query,
            artist=artist,
            provider="spotify_api",
            force_youtube=False,
            candidates=candidates,
            index=index,
            tried_count=(prev_tried + 1) if increment_tried else 1,
        )
        self._last_play_success_at = self._time_fn()
        self.playback_started_count += 1
        if record_memory:
            self.store.save_memory(raw_heard, chosen.uri, chosen.track_id, chosen.title, chosen.artist)
            self._search_cache.clear()

        logger.info("[music] playing full='%s' by '%s'", chosen.title, chosen.artist)
        desc = format_spoken_music_desc(chosen.title, chosen.artist, requested_artist=artist)
        return True, f"Playing {desc}.", None, None

    def _try_spotify_api(
        self,
        raw_heard: str,
        query: str,
        artist: str | None,
        spotify_entry: AppEntry,
        cached_candidates: list[TrackCandidate] | None = None,
        index: int = 0,
    ) -> tuple[bool, ToolResult | None, str | None, str | None, list[TrackCandidate]]:
        """
        Attempt playback via Spotify Web API + hard min_title_score + tie/confidence guards.
        Returns: (handled, tool_result_if_handled, diag_reason, spoken_reason, candidates)
        """
        sp, client_diag, client_spoken = self._get_spotify_client(open_browser=False)
        if sp is None:
            return False, None, client_diag, client_spoken, cached_candidates or []

        min_title = float(self.music_cfg.min_title_score)
        if cached_candidates is not None:
            candidates = cached_candidates
            scored: list[CandidateScore] = []
        else:
            self.sync_user_library(sp, force=False)
            scored, candidates, trace, search_diag, search_spoken = self._fetch_and_rank_spotify(
                sp, raw_heard, query, artist=artist
            )
            if not candidates:
                if trace.connection_error:
                    self.network.mark_network_offline(search_diag or "spotify search connection error")
                    return True, ToolResult(reply="I'm offline, boss", success=False, keep_boss=True), None, None, []
                return False, None, search_diag, search_spoken, []

            # HARD SAFETY RULE: never auto-play any candidate whose strict title_sim < min_title_score
            passing = [sc for sc in scored if sc.title_sim >= min_title]
            if not passing:
                top_score = scored[0].title_sim if scored else 0.0
                self._emit_diag(
                    "spotify_api",
                    f"no candidate met min_title_score={min_title:.0f} (best={top_score:.1f} for {scored[0].title!r})",
                )
                return (
                    True,
                    ToolResult(
                        reply=f"I couldn't find {raw_heard}, boss. Should I try YouTube?",
                        success=False,
                        keep_boss=True,
                        followup=PendingInteraction(
                            kind="confirm_youtube_or_artist",
                            tool_name="confirm_youtube_fallback",
                            missing_param="answer",
                            partial_args={"raw_heard": raw_heard, "query": query},
                            expires_at=time.monotonic() + 20.0,
                            metadata={"listen_timeout_s": 15.0},
                        ),
                    ),
                    None,
                    None,
                    candidates,
                )

            # Filter candidates list down to title-eligible ones for playback/ties
            candidates = [
                c
                for c, sc in zip(candidates, scored)
                if sc.title_sim >= min_title
            ]
            top_sc = passing[0]
            tie_sc = self._find_artist_tie_candidate(passing)
            if tie_sc is not None:
                c1 = candidates[0]
                c2 = next(c for c in candidates[1:] if c.uri == tie_sc.uri)
                self._pending_candidates = [c1, c2]
                self._pending_raw_heard = raw_heard
                self._pending_query = query
                self._pending_artist = artist
                t1 = self._tts_title(c1.title)
                a1 = self._first_artist(c1.artist)
                a2 = self._first_artist(c2.artist)
                has_short_art = any(len(re.sub(r"[^a-zA-Z]", "", ax)) <= 4 for ax in (a1, a2) if ax)
                suffix = " Say first or second." if has_short_art else ""
                prompt = f"{t1} by {a1}, or by {a2}?{suffix}"
                return (
                    True,
                    ToolResult(
                        reply=prompt,
                        success=True,
                        followup=PendingInteraction(
                            kind="disambiguate_artist_pair",
                            tool_name="pick_song_candidate",
                            missing_param="choice",
                            partial_args={"raw_heard": raw_heard},
                            expires_at=time.monotonic() + 20.0,
                            prompt_text=prompt,
                            metadata={
                                "listen_timeout_s": 15.0,
                                "options": [a1, a2],
                                "title": t1,
                            },
                        ),
                    ),
                    None,
                    None,
                    candidates,
                )

            if not self._is_high_confidence(raw_heard, top_sc):
                self._pending_candidates = candidates[:2]
                self._pending_raw_heard = raw_heard
                self._pending_query = query
                self._pending_artist = artist
                self._last_music = LastMusicState(
                    raw_heard=raw_heard,
                    query=query,
                    artist=artist,
                    provider="spotify_api",
                    candidates=candidates,
                    index=0,
                    tried_count=1,
                )
                t0 = self._tts_title(top_sc.title)
                a0 = self._first_artist(top_sc.artist)
                desc = f"{t0} by {a0}" if a0 else t0
                prompt = f"Did you mean {desc}?"
                return (
                    True,
                    ToolResult(
                        reply=prompt,
                        success=True,
                        followup=PendingInteraction(
                            kind="confirm_song",
                            tool_name="confirm_song_choice",
                            missing_param="answer",
                            partial_args={"raw_heard": raw_heard},
                            expires_at=time.monotonic() + 20.0,
                            prompt_text=prompt,
                            metadata={"listen_timeout_s": 15.0},
                        ),
                    ),
                    None,
                    None,
                    candidates,
                )

        played, reply, diag_reason, spoken_reason = self._play_chosen_spotify_candidate(
            sp,
            spotify_entry,
            candidates,
            index,
            raw_heard,
            query,
            artist,
            record_memory=True,
            increment_tried=(cached_candidates is not None),
        )
        if played and reply:
            return True, ToolResult(reply=reply, success=True, data={"provider": "spotify_api"}), None, None, candidates
        return False, None, diag_reason, spoken_reason, candidates

    def confirm_song_choice(
        self,
        answer: str,
        raw_heard: str = "",
        cancel_on_no: str = "",
    ) -> ToolResult:
        """Handle yes/no response to 'Did you mean <track> by <artist>?' or 'Should I play <X> by <Y>?'."""
        candidates = list(self._pending_candidates)
        if not candidates:
            return ToolResult(reply="Cancelled.", end_conversation=True)

        low = normalize_music_text(answer)
        if low in {"yes", "yeah", "yep", "yup", "sure", "correct", "right", "play it", "that one"}:
            sp, diag, spoken = self._get_spotify_client(open_browser=False)
            spotify_entry = self.find_spotify_app()
            if sp is not None and spotify_entry is not None:
                played, reply, err_diag, err_spoken = self._play_chosen_spotify_candidate(
                    sp,
                    spotify_entry,
                    candidates,
                    0,
                    self._pending_raw_heard or raw_heard,
                    self._pending_query,
                    self._pending_artist,
                    record_memory=True,
                )
                if played and reply:
                    return ToolResult(reply=reply, success=True, data={"provider": "spotify_api"})
                if err_diag:
                    self._emit_diag("spotify_api", err_diag)
                spoken = err_spoken or spoken
            uri_res = self._try_spotify_uri(
                self._pending_query or raw_heard,
                artist=self._pending_artist,
                spoken_reason=spoken,
                raw_heard=self._pending_raw_heard or raw_heard,
            )
            return uri_res or ToolResult(reply="I couldn't start playback.", success=False)

        if cancel_on_no:
            return ToolResult(reply="No problem.", end_conversation=True)

        return self._offer_voice_candidates(candidates, self._pending_raw_heard or raw_heard)

    def offer_top_candidate_confirm(self, raw_heard: str = "") -> ToolResult:
        """After one failed disambiguation try, offer the top candidate ('Should I play X by Y?')."""
        candidates = list(self._pending_candidates)
        if not candidates:
            return ToolResult(reply="No problem.", end_conversation=True)
        top = candidates[0]
        t0 = self._tts_title(top.title)
        a0 = self._first_artist(top.artist)
        desc = f"{t0} by {a0}" if a0 else t0
        prompt = f"Should I play {desc}?"
        return ToolResult(
            reply=prompt,
            success=True,
            followup=PendingInteraction(
                kind="confirm_top_candidate",
                tool_name="confirm_song_choice",
                missing_param="answer",
                partial_args={"raw_heard": self._pending_raw_heard or raw_heard, "cancel_on_no": "1"},
                expires_at=time.monotonic() + 20.0,
                prompt_text=prompt,
                metadata={"listen_timeout_s": 15.0},
            ),
        )

    def confirm_youtube_fallback(
        self,
        answer: str,
        raw_heard: str = "",
        query: str = "",
        from_yt_confirm: str = "",
    ) -> ToolResult:
        """Handle 'Should I try YouTube?': clear yes / YouTube -> YouTube with title guard, anything else -> No problem."""
        if self.network.is_currently_offline():
            return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)
        norm = normalize_music_text(answer)
        target = (query or raw_heard).strip()
        if not target:
            return ToolResult(reply="No problem.", end_conversation=True)

        has_no = bool(re.search(r"\b(?:no|nope|nah|dont|do not|cancel)\b", norm))
        says_yt = bool(re.search(r"\b(?:you\s*tube|your\s*tube|u\s*tube)\b", norm))
        clear_yes = norm in {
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
        }
        if clear_yes or (says_yt and not has_no):
            return self._try_youtube(
                target,
                spoken_reason=None,
                limit=3,
                raw_heard=raw_heard or target,
                require_title_match=True,
            )

        return ToolResult(reply="No problem.", end_conversation=True)

    def pick_artist_or_song(self, choice: str, raw_heard: str = "") -> ToolResult:
        """Handle choice ('0'=artist / '1'=song) from 'Do you mean the artist <X> or the song <Y> by <Z>?'."""
        pair = self._pending_artist_or_song
        self._pending_artist_or_song = None
        if pair is None:
            return ToolResult(reply="No problem.", end_conversation=True)
        artist_name, song_cand = pair
        if choice.strip() == "0":
            spotify_entry = self.find_spotify_app()
            return self._play_artist_request(
                artist_name,
                raw_heard=raw_heard or artist_name,
                spotify_entry=spotify_entry,
                force_youtube=False,
            )

        sp, diag, spoken = self._get_spotify_client(open_browser=False)
        spotify_entry = self.find_spotify_app()
        if sp is not None and spotify_entry is not None:
            played, reply, err_diag, err_spoken = self._play_chosen_spotify_candidate(
                sp,
                spotify_entry,
                [song_cand],
                0,
                raw_heard or song_cand.title,
                song_cand.title,
                song_cand.artist,
                record_memory=True,
            )
            if played and reply:
                return ToolResult(reply=reply, success=True, data={"provider": "spotify_api"})
            if err_diag:
                self._emit_diag("spotify_api", err_diag)
            spoken = err_spoken or spoken
        uri_res = self._try_spotify_uri(
            song_cand.title,
            artist=self._first_artist(song_cand.artist),
            spoken_reason=spoken,
            raw_heard=raw_heard or song_cand.title,
        )
        return uri_res or ToolResult(reply="I couldn't start playback.", success=False)

    def _offer_voice_candidates(self, candidates: list[TrackCandidate], raw_heard: str) -> ToolResult:
        pool = candidates[:2]
        if len(pool) == 1:
            return ToolResult(
                reply="What is the artist's name?",
                success=True,
                followup=PendingInteraction(
                    kind="awaiting_artist",
                    tool_name="play_music",
                    missing_param="artist",
                    partial_args={"query": self._pending_query or raw_heard},
                    expires_at=time.monotonic() + 20.0,
                    metadata={"listen_timeout_s": 15.0},
                ),
            )
        t1 = self._tts_title(pool[0].title)
        a1 = self._first_artist(pool[0].artist)
        t2 = self._tts_title(pool[1].title)
        a2 = self._first_artist(pool[1].artist)
        p1 = f"First: {t1}" + (f" by {a1}" if a1 else "")
        p2 = f"second: {t2}" + (f" by {a2}" if a2 else "")
        has_short_art = any(len(re.sub(r"[^a-zA-Z]", "", ax)) <= 4 for ax in (a1, a2) if ax)
        suffix = " Say first or second." if has_short_art else ""
        prompt = f"Which one? {p1}, or {p2}?{suffix}"
        self._pending_candidates = pool
        return ToolResult(
            reply=prompt,
            success=True,
            followup=PendingInteraction(
                kind="disambiguate_song",
                tool_name="pick_song_candidate",
                missing_param="choice",
                partial_args={"raw_heard": raw_heard},
                expires_at=time.monotonic() + 20.0,
                prompt_text=prompt,
                metadata={
                    "listen_timeout_s": 15.0,
                    "options": [f"{self._tts_title(c.title)} {self._first_artist(c.artist)}".strip() for c in pool],
                },
            ),
        )

    def pick_song_candidate(self, choice: str, raw_heard: str = "") -> ToolResult:
        """Play the chosen candidate (index or artist/title text) from voice disambiguation."""
        candidates = list(self._pending_candidates)
        if not candidates:
            return ToolResult(reply="Cancelled.", end_conversation=True)

        idx = 0
        if choice.isdigit():
            idx = max(0, min(len(candidates) - 1, int(choice)))
        else:
            norm_c = normalize_music_text(choice)
            for i, cand in enumerate(candidates):
                hay = normalize_music_text(f"{cand.artist} {cand.title}")
                if norm_c and norm_c in hay:
                    idx = i
                    break

        sp, diag, spoken = self._get_spotify_client(open_browser=False)
        spotify_entry = self.find_spotify_app()
        if sp is not None and spotify_entry is not None:
            played, reply, err_diag, err_spoken = self._play_chosen_spotify_candidate(
                sp,
                spotify_entry,
                candidates,
                idx,
                self._pending_raw_heard or raw_heard,
                self._pending_query,
                self._pending_artist,
                record_memory=True,
            )
            if played and reply:
                return ToolResult(reply=reply, success=True, data={"provider": "spotify_api"})
            if err_diag:
                self._emit_diag("spotify_api", err_diag)
            spoken = err_spoken or spoken

        chosen = candidates[idx]
        uri_res = self._try_spotify_uri(
            chosen.title,
            artist=chosen.artist or None,
            spoken_reason=spoken,
            raw_heard=self._pending_raw_heard or raw_heard,
        )
        return uri_res or ToolResult(reply="I couldn't start playback.", success=False)

    def _try_spotify_uri(
        self,
        query: str,
        artist: str | None = None,
        spoken_reason: str | None = None,
        raw_heard: str | None = None,
    ) -> ToolResult | None:
        """Fallback: open spotify:search:<url-encoded query> via normal user shell and explain why."""
        search_text = f"{query} {artist}".strip() if artist else query
        encoded = urllib.parse.quote(search_text)
        search_uri = f"spotify:search:{encoded}"
        try:
            self._uri_launch_fn(search_uri)
        except Exception as exc:
            diag, _ = _format_spotify_error(exc)
            self._emit_diag("spotify_uri", diag)
            return None

        self._last_music = LastMusicState(
            raw_heard=raw_heard or query,
            query=query,
            artist=artist,
            provider="spotify_uri",
            force_youtube=False,
            candidates=[],
            index=0,
            tried_count=1,
        )
        self._last_play_success_at = self._time_fn()
        self.playback_started_count += 1
        if spoken_reason:
            reply = f"{spoken_reason}, so I opened it in Spotify."
        else:
            reply = "I opened the Spotify search."
        return ToolResult(reply=reply, success=True, data={"provider": "spotify_uri", "uri": search_uri})

    @staticmethod
    def _youtube_title_matches(query: str, cand_title: str, *, min_title_score: float = 70.0) -> bool:
        """Return True only when a YouTube video title clearly matches the requested song/query."""
        q_norm = normalize_music_text(query)
        if not q_norm:
            return False
        stripped_cand = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", cand_title or "")
        cand_segments = [stripped_cand] + re.split(r"\s*[-|:]\s*", stripped_cand)
        if q_norm.endswith(" songs"):
            art_part = q_norm[: -len(" songs")].strip()
            c_all = normalize_music_text(cand_title)
            return bool(art_part and (art_part in c_all or fuzz.token_set_ratio(art_part, c_all) >= min_title_score))
        best = 0.0
        for seg in cand_segments:
            seg_norm = normalize_music_text(seg)
            if not seg_norm:
                continue
            if seg_norm == q_norm:
                return True
            best = max(
                best,
                float(fuzz.ratio(q_norm, seg_norm)),
                float(fuzz.token_sort_ratio(q_norm, seg_norm)),
            )
            if len(q_norm.split()) >= 2 and q_norm in seg_norm:
                best = max(best, min_title_score)
        return best >= min_title_score

    def _try_youtube(
        self,
        query: str,
        artist: str | None = None,
        spoken_reason: str | None = None,
        cached_candidates: list[TrackCandidate] | None = None,
        index: int = 0,
        limit: int = 1,
        raw_heard: str | None = None,
        require_title_match: bool = False,
    ) -> ToolResult:
        if self.network.is_network_offline():
            return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)
        search_text = f"{query} {artist}".strip() if artist else query
        try:
            candidates = cached_candidates if cached_candidates is not None else self._yt_search_fn(search_text, limit)
        except Exception as exc:
            if _is_connection_error(exc):
                self.network.mark_network_offline(str(exc))
                return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)
            diag, _ = _format_spotify_error(exc)
            self._emit_diag("youtube", diag)
            candidates = []

        if require_title_match and candidates:
            min_sc = float(self.music_cfg.min_title_score)
            candidates = [c for c in candidates if self._youtube_title_matches(query, c.title, min_title_score=min_sc)]

        if not candidates or index >= len(candidates):
            prefix = f"{spoken_reason}, and " if spoken_reason else ""
            return ToolResult(
                reply=f"{prefix}I couldn't find {search_text} on YouTube.",
                success=False,
            )

        chosen = candidates[index]
        self._browser_open_fn(chosen.url)
        prev_tried = self._last_music.tried_count if (self._last_music and cached_candidates is not None) else 0
        self._last_music = LastMusicState(
            raw_heard=raw_heard or query,
            query=query,
            artist=artist,
            provider="youtube",
            force_youtube=True,
            candidates=candidates,
            index=index,
            tried_count=max(1, prev_tried + 1) if cached_candidates is not None else 1,
        )
        self._last_play_success_at = self._time_fn()
        self.playback_started_count += 1
        if spoken_reason:
            reply = f"{spoken_reason}, so I'm playing {chosen.title} on YouTube."
        else:
            reply = f"Playing {chosen.title} on YouTube."
        return ToolResult(
            reply=reply,
            success=True,
            data={"provider": "youtube", "url": chosen.url, "title": chosen.title},
        )

    def forget_song_memory(self) -> ToolResult:
        """Clear all learned heard-text -> Spotify URI mappings from data/music.db."""
        deleted = self.store.clear_memory()
        self.clear_search_cache()
        self._last_music = None
        if deleted > 0:
            return ToolResult(reply=f"Cleared {deleted} remembered song choices.")
        return ToolResult(reply="No remembered song choices to clear.")

    def _resolve_artist_phrase(self, raw_artist: str) -> tuple[str, float, bool]:
        """Resolve an artist phrase against artist_aliases and data/music.db (fuzzy + phonetic)."""
        clean = " ".join(raw_artist.strip(" .,!?\"'").split())
        if not clean:
            return "", 0.0, False
        hit = self.store.resolve_artist(clean, artist_aliases=self.music_cfg.artist_aliases)
        if hit is not None:
            return hit[0], hit[1], True
        return clean, 0.0, False

    def split_trailing_artist(self, raw_phrase: str) -> tuple[str, str] | None:
        """Split trailing known artist words from phrases like 'launched in the fire the weekend'."""
        words = raw_phrase.strip(" .,!?\"'").split()
        if len(words) < 2:
            return None
        max_tail = min(3, len(words) - 1)
        for tail_len in range(max_tail, 0, -1):
            prefix = " ".join(words[:-tail_len]).strip()
            suffix = " ".join(words[-tail_len:]).strip()
            p_norm = normalize_music_text(prefix)
            if not p_norm or len(p_norm) < 2 or p_norm in {"any", "some", "the", "a", "my", "this", "that"}:
                continue
            resolved = self.store.resolve_artist(suffix, artist_aliases=self.music_cfg.artist_aliases)
            if resolved is not None and resolved[1] >= 82.0:
                return prefix, resolved[0]
        return None

    @staticmethod
    def _extract_explicit_artist_phrase(raw_clean: str) -> str | None:
        """Extract <artist> from 'any/some <artist> song(s)', 'something by <artist>', 'songs by <artist>'."""
        q = " ".join(raw_clean.strip(" .,!?\"'").split())
        if not q:
            return None
        patterns = (
            r"^(?:any|some|a|the)?\s*(?:song|songs|music|track|tracks|something)\s+(?:by|from|of)\s+(.+)$",
            r"^(?:songs|music|tracks)\s+(?:by|from|of)\s+(.+)$",
            r"^(?:any|some)\s+(.+?)\s+(?:song|songs|music|track|tracks)$",
        )
        for pat in patterns:
            m = re.match(pat, q, flags=re.IGNORECASE)
            if m:
                art = m.group(1).strip(" .,!?\"'")
                if art:
                    return art
        some_only = re.match(r"^(?:any|some)\s+(.+)$", q, flags=re.IGNORECASE)
        if some_only:
            tail = some_only.group(1).strip(" .,!?\"'")
            if tail.lower() not in _VAGUE_PLAY_QUERIES:
                return tail
        return None

    def _play_artist_request(
        self,
        artist_name: str,
        raw_heard: str,
        spotify_entry: AppEntry | None,
        force_youtube: bool,
    ) -> ToolResult:
        """Play a top/liked track by artist_name from music.db (random top 10), else Spotify artist: filter."""
        if force_youtube:
            return self._try_youtube(f"{artist_name} songs", limit=1, raw_heard=raw_heard)

        lib_tracks: list[LibraryTrack] = self.store.get_tracks_by_artist(artist_name, limit=10)
        candidates: list[TrackCandidate] = []
        if lib_tracks:
            picked_idx = self._rng.randrange(len(lib_tracks))
            ordered = [lib_tracks[picked_idx]] + [
                tr for i, tr in enumerate(lib_tracks) if i != picked_idx
            ]
            candidates = [
                TrackCandidate(
                    title=tr.title,
                    artist=tr.artist,
                    uri=tr.uri,
                    track_id=tr.track_id,
                    provider="spotify",
                    popularity=tr.popularity,
                    score=100.0,
                    title_sim=100.0,
                )
                for tr in ordered
            ]
            sp, diag, spoken = self._get_spotify_client(open_browser=False)
            if sp is not None and spotify_entry is not None:
                played, reply, err_diag, err_spoken = self._play_chosen_spotify_candidate(
                    sp,
                    spotify_entry,
                    candidates,
                    0,
                    raw_heard,
                    artist_name,
                    artist_name,
                    record_memory=False,
                )
                if played and reply:
                    return ToolResult(reply=reply, success=True, data={"provider": "spotify_api"})
                if err_diag:
                    self._emit_diag("spotify_api", err_diag)
                spoken = err_spoken or spoken
            uri_res = self._try_spotify_uri(
                candidates[0].title,
                artist=self._first_artist(candidates[0].artist) or artist_name,
                spoken_reason=spoken,
                raw_heard=raw_heard,
            )
            if uri_res is not None:
                return uri_res

        sp, diag, spoken = self._get_spotify_client(open_browser=False)
        if sp is not None and spotify_entry is not None:
            t_sp0 = time.perf_counter()
            merged: list[dict[str, Any]] = []
            conn_err = False
            last_diag: str | None = None
            for q_str in (f'artist:"{artist_name}"', f"artist:{artist_name}"):
                try:
                    self._http_calls += 1
                    resp = sp.search(q=q_str, type="track", limit=_SPOTIFY_SEARCH_LIMIT_CAP)
                    items = [x for x in (((resp or {}).get("tracks") or {}).get("items")) or [] if isinstance(x, dict)]
                    for idx, it in enumerate(items):
                        copy_it = dict(it)
                        copy_it["_search_rank"] = idx
                        merged.append(copy_it)
                except Exception as exc:
                    if _is_connection_error(exc):
                        conn_err = True
                    last_diag, _ = _format_spotify_error(exc)
            self.last_timing["spotify_s"] = max(
                self.last_timing.get("spotify_s", 0.0), time.perf_counter() - t_sp0
            )
            if not merged and conn_err:
                self.network.mark_network_offline(last_diag or "spotify artist search connection error")
                return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)

            deduped, _ = dedupe_spotify_items(merged)
            matching_items: list[dict[str, Any]] = []
            for it in deduped:
                cand_art = ", ".join(_extract_artist_names(it))
                if _compute_artist_delta(artist_name, cand_art) >= 10.0:
                    matching_items.append(it)
            matching_items.sort(
                key=lambda it: (int(it.get("popularity") or 0), -int(it.get("_search_rank", 99))),
                reverse=True,
            )
            pool_items = matching_items[:10]
            if pool_items:
                picked_idx = self._rng.randrange(len(pool_items))
                ordered_items = [pool_items[picked_idx]] + [
                    it for i, it in enumerate(pool_items) if i != picked_idx
                ]
                sp_cands = [
                    TrackCandidate(
                        title=str(it.get("name") or it.get("title") or "").strip(),
                        artist=", ".join(_extract_artist_names(it)) or artist_name,
                        uri=str(it.get("uri") or "").strip(),
                        track_id=str(it.get("id") or "").strip(),
                        provider="spotify",
                        popularity=int(it.get("popularity") or 0),
                        score=100.0,
                        title_sim=100.0,
                    )
                    for it in ordered_items
                ]
                played, reply, err_diag, err_spoken = self._play_chosen_spotify_candidate(
                    sp,
                    spotify_entry,
                    sp_cands,
                    0,
                    raw_heard,
                    artist_name,
                    artist_name,
                    record_memory=False,
                )
                if played and reply:
                    return ToolResult(reply=reply, success=True, data={"provider": "spotify_api"})
                if err_diag:
                    self._emit_diag("spotify_api", err_diag)

        self._pending_query = ""
        self._pending_raw_heard = raw_heard
        self._pending_artist = artist_name
        return ToolResult(
            reply=f"I couldn't find songs by {self._first_artist(artist_name) or artist_name}, boss. Which song?",
            success=False,
            keep_boss=True,
            followup=PendingInteraction(
                kind="awaiting_song",
                tool_name="play_music",
                missing_param="query",
                partial_args={"artist": artist_name, "force_youtube": force_youtube},
                expires_at=time.monotonic() + 20.0,
                prompt_text="Which song?",
                metadata={"listen_timeout_s": 15.0},
            ),
        )

    def score_play_candidate(
        self,
        query: str,
        artist: str | None = None,
        raw_heard: str | None = None,
    ) -> tuple[float, float, float, float]:
        """
        Score a candidate play phrase using the existing Stage 1 ranker.
        Returns (best_title_sim, best_total_score, rank_s, spotify_s).
        """
        clean_q = self.apply_alias(_clean_music_query(query))
        clean_art = (artist or "").strip() or None
        if not clean_q:
            return 0.0, 0.0, 0.0, 0.0

        t_start = time.perf_counter()
        mem = self.store.get_memory(raw_heard or query)
        if mem is not None:
            return 100.0, 150.0, round(time.perf_counter() - t_start, 3), 0.0

        spotify_s = 0.0
        scored: list[CandidateScore] = []
        if not self.network.is_currently_offline():
            t_sp = time.perf_counter()
            sp, _, _ = self._get_spotify_client(open_browser=False)
            if sp is not None:
                scored, _, _, _, _ = self._fetch_and_rank_spotify(
                    sp, raw_heard or query, clean_q, artist=clean_art
                )
            spotify_s = time.perf_counter() - t_sp

        if not scored:
            lib_hits = self.store.search_library(clean_q, artist=clean_art, min_title_score=0.0, limit=10)
            if lib_hits:
                raw_items = [
                    {
                        "id": h.track_id,
                        "uri": h.uri,
                        "name": h.title,
                        "artist": h.artist,
                        "popularity": h.popularity,
                        "_search_rank": idx,
                    }
                    for idx, h in enumerate(lib_hits)
                ]
                lib_ids, lib_uris, lib_artists = self.store.get_library_track_keys()
                top_art = {n for _, n in self.store.get_top_artists()}
                scored = score_and_rank_candidates(
                    clean_q,
                    raw_items,
                    artist=clean_art,
                    library_track_ids=lib_ids,
                    library_uris=lib_uris,
                    library_artists_norm=lib_artists,
                    top_artists_norm=top_art,
                    min_title_score=float(self.music_cfg.min_title_score),
                )

        rank_s = max(0.0, (time.perf_counter() - t_start) - spotify_s)
        if not scored:
            return 0.0, 0.0, rank_s, spotify_s
        return float(scored[0].title_sim), float(scored[0].total_score), rank_s, spotify_s

    def compare_play_transcripts(
        self,
        base_text: str,
        turbo_text: str,
        match_fn: Callable[[str], Any],
    ) -> tuple[str, str, float, float]:
        """
        Rank both base.en and turbo transcripts with the existing Stage 1 ranker
        and return (winning_command_text, winner_label, rank_s, spotify_s).
        """
        m_base = match_fn(base_text)
        q1 = str(m_base.args.get("query") or "")
        art1 = m_base.args.get("artist")
        yt1 = bool(m_base.args.get("force_youtube"))

        turbo_clean = turbo_text.strip(" .,!?")
        m_turbo = match_fn(turbo_clean)
        turbo_cmd = turbo_clean
        if m_turbo.intent != "play_music":
            prefix = f"play {turbo_clean} on youtube" if yt1 else f"play {turbo_clean}"
            m_turbo = match_fn(prefix)
            turbo_cmd = prefix
        elif yt1 and not m_turbo.args.get("force_youtube"):
            turbo_cmd = f"{turbo_clean} on youtube"
            m_turbo = match_fn(turbo_cmd)

        if m_base.intent != "play_music":
            if m_turbo.intent == "play_music":
                return turbo_cmd, "turbo", 0.0, 0.0
            return base_text, "base.en", 0.0, 0.0

        if m_turbo.intent != "play_music":
            return base_text, "base.en", 0.0, 0.0

        q2 = str(m_turbo.args.get("query") or "")
        art2 = m_turbo.args.get("artist")
        if not q2 and not art2:
            return base_text, "base.en", 0.0, 0.0

        if normalize_music_text(q1) == normalize_music_text(q2) and normalize_music_text(
            art1 or ""
        ) == normalize_music_text(art2 or ""):
            return turbo_cmd, "agree", 0.0, 0.0

        sim1, tot1, r1, s1 = self.score_play_candidate(q1, artist=art1, raw_heard=q1) if q1 else (0.0, 0.0, 0.0, 0.0)
        sim2, tot2, r2, s2 = self.score_play_candidate(q2, artist=art2, raw_heard=q2) if q2 else (0.0, 0.0, 0.0, 0.0)
        total_rank_s = r1 + r2
        total_sp_s = s1 + s2

        if art2 and not q2 and sim1 < float(self.music_cfg.min_title_score):
            return turbo_cmd, "turbo", total_rank_s, total_sp_s
        if (sim2 > sim1 + 0.5) or (abs(sim2 - sim1) <= 0.5 and tot2 >= tot1):
            return turbo_cmd, "turbo", total_rank_s, total_sp_s
        return base_text, "base.en", total_rank_s, total_sp_s

    def play_music(
        self,
        query: str | None = None,
        artist: str | None = None,
        force_youtube: bool = False,
        artist_request: bool = False,
    ) -> ToolResult:
        """Play music using Siri-style pre-launch + library-first ranking (spotify_api -> spotify_uri -> youtube)."""
        self._http_calls = 0
        self.last_timing = self._fresh_timing()
        res = self._play_music_impl(
            query=query,
            artist=artist,
            force_youtube=force_youtube,
            artist_request=artist_request,
        )
        self.last_timing["http_calls"] = self._http_calls
        return res

    def _play_music_impl(
        self,
        query: str | None = None,
        artist: str | None = None,
        force_youtube: bool = False,
        artist_request: bool = False,
    ) -> ToolResult:
        if self.network.is_currently_offline():
            return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)

        raw_input = (query or "").strip()
        raw_clean = _clean_music_query(raw_input)
        if re.fullmatch(r"(?:(?:on|in)\s+)?spotify", raw_clean.strip(" .,!?\"'"), flags=re.IGNORECASE):
            raw_input, raw_clean = "", ""  # never search Spotify for the word "spotify" itself
        lowered = raw_clean.lower()

        spotify_entry = self.find_spotify_app()
        if not force_youtube and spotify_entry is not None:
            self._prelaunch_spotify_async(spotify_entry)

        if lowered == "__resume_anything__":
            return self._resume_anything(spotify_entry)

        # Explicit artist request via parser (e.g. "songs by X", "play any weekend song", "play something by X")
        explicit_art_phrase = (
            (artist or raw_clean)
            if artist_request
            else (self._extract_explicit_artist_phrase(raw_input) if not (artist or "").strip() else None)
        )
        if explicit_art_phrase:
            canon_art, _, _ = self._resolve_artist_phrase(explicit_art_phrase)
            return self._play_artist_request(
                canon_art,
                raw_heard=raw_input or explicit_art_phrase,
                spotify_entry=spotify_entry,
                force_youtube=force_youtube,
            )

        if lowered in _VAGUE_PLAY_QUERIES and not (artist or "").strip():
            return ToolResult(
                reply="Which song?",
                success=True,
                followup=PendingInteraction(
                    kind="awaiting_song",
                    tool_name="play_music",
                    missing_param="query",
                    partial_args={"force_youtube": force_youtube},
                    expires_at=time.monotonic() + 20.0,
                    prompt_text="Which song?",
                    metadata={"listen_timeout_s": 15.0},
                ),
            )

        # Split trailing known artist when no explicit 'by <artist>' was spoken (e.g. "launched in the fire the weekend")
        clean_artist = (artist or "").strip() or None
        if clean_artist is None:
            split_hit = self.split_trailing_artist(raw_clean)
            if split_hit is not None:
                title_part, split_artist = split_hit
                raw_clean = _clean_music_query(title_part) or title_part
                clean_artist = split_artist
        else:
            canon_explicit, score_exp, found_exp = self._resolve_artist_phrase(clean_artist)
            if found_exp and score_exp >= 80.0:
                clean_artist = canon_explicit

        mem_direct = self.store.get_memory(raw_input)
        lib_direct = self.store.search_library(
            raw_clean,
            artist=clean_artist,
            min_title_score=float(self.music_cfg.min_title_score),
            limit=1,
        )
        if is_non_title_phrase(raw_clean) and mem_direct is None and not lib_direct:
            return ToolResult(
                reply="Which song?",
                success=True,
                followup=PendingInteraction(
                    kind="awaiting_song",
                    tool_name="play_music",
                    missing_param="query",
                    partial_args={"force_youtube": force_youtube},
                    expires_at=time.monotonic() + 20.0,
                    prompt_text="Which song?",
                    metadata={"listen_timeout_s": 15.0},
                ),
            )

        # Artist vs. song ambiguity: bare "<name>" matching BOTH a library/alias artist and a track title
        if clean_artist is None and mem_direct is None:
            art_hit = self.store.resolve_artist(raw_clean, artist_aliases=self.music_cfg.artist_aliases)
            if art_hit is not None and art_hit[1] >= 78.0:
                canon_artist = art_hit[0]
                canon_art_norm = normalize_music_text(canon_artist)
                art_lib_tracks = self.store.get_tracks_by_artist(canon_artist, limit=10)
                if len(art_lib_tracks) >= 5:
                    return self._play_artist_request(
                        canon_artist,
                        raw_heard=raw_input,
                        spotify_entry=spotify_entry,
                        force_youtube=force_youtube,
                    )

                min_title = float(self.music_cfg.min_title_score)
                competing_song: TrackCandidate | None = None
                for lh in self.store.search_library(raw_clean, min_title_score=min_title, limit=5):
                    if normalize_music_text(self._first_artist(lh.artist)) != canon_art_norm:
                        competing_song = TrackCandidate(
                            title=lh.title,
                            artist=lh.artist,
                            uri=lh.uri,
                            track_id=lh.track_id,
                            provider="spotify",
                            popularity=lh.popularity,
                            title_sim=lh.match_score,
                        )
                        break

                if competing_song is None and not force_youtube:
                    sp, _, _ = self._get_spotify_client(open_browser=False)
                    if sp is not None:
                        scored_probe, cands_probe, _, _, _ = self._fetch_and_rank_spotify(
                            sp, raw_clean, self.apply_alias(raw_clean), artist=None
                        )
                        for sc, cand in zip(scored_probe, cands_probe):
                            if sc.title_sim >= min_title and normalize_music_text(self._first_artist(cand.artist)) != canon_art_norm:
                                competing_song = cand
                                break

                if competing_song is not None:
                    self._pending_artist_or_song = (canon_artist, competing_song)
                    t_tts = self._tts_title(competing_song.title)
                    a_tts = self._first_artist(competing_song.artist)
                    prompt = (
                        f"Do you mean the artist {canon_artist} or the song {t_tts} by {a_tts}? "
                        f"Say first or second."
                    )
                    return ToolResult(
                        reply=prompt,
                        success=True,
                        followup=PendingInteraction(
                            kind="disambiguate_artist_or_song",
                            tool_name="pick_artist_or_song",
                            missing_param="choice",
                            partial_args={"raw_heard": raw_input},
                            expires_at=time.monotonic() + 20.0,
                            prompt_text=prompt,
                            metadata={
                                "listen_timeout_s": 15.0,
                                "options": [canon_artist, a_tts],
                                "title": t_tts,
                            },
                        ),
                    )

                best_title_hits = self.store.search_library(raw_clean, min_title_score=0.0, limit=1)
                best_title_sim = best_title_hits[0].match_score if best_title_hits else 0.0
                if art_hit[1] > best_title_sim or art_lib_tracks:
                    return self._play_artist_request(
                        canon_artist,
                        raw_heard=raw_input,
                        spotify_entry=spotify_entry,
                        force_youtube=force_youtube,
                    )

        resolved_query = self.apply_alias(raw_clean)

        if force_youtube:
            return self._try_youtube(resolved_query, artist=clean_artist, limit=1, raw_heard=raw_clean)

        provider_order = list(self.music_cfg.provider_order or ["spotify_api", "spotify_uri", "youtube"])
        last_spoken_reason: str | None = None

        if spotify_entry is None:
            spotify_providers = {"spotify_api", "spotify_uri"}
            if any(p in spotify_providers for p in provider_order):
                self._emit_diag("spotify_api/spotify_uri", "Spotify is not installed in app index")
                last_spoken_reason = "Spotify isn't installed"
            provider_order = [p for p in provider_order if p not in spotify_providers]

        discovered_spotify: list[TrackCandidate] | None = None
        for provider in provider_order:
            if provider == "spotify_api" and spotify_entry is not None:
                t_sp_call0 = time.perf_counter()
                handled, tool_res, diag_reason, spoken_reason, discovered_spotify = self._try_spotify_api(
                    raw_clean,
                    resolved_query,
                    clean_artist,
                    spotify_entry,
                    cached_candidates=discovered_spotify,
                    index=0,
                )
                self.last_timing["spotify_s"] = max(
                    self.last_timing.get("spotify_s", 0.0),
                    time.perf_counter() - t_sp_call0,
                )
                if handled and tool_res is not None:
                    return tool_res
                if diag_reason:
                    self._emit_diag("spotify_api", diag_reason)
                if spoken_reason:
                    last_spoken_reason = spoken_reason

            elif provider == "spotify_uri" and spotify_entry is not None:
                uri_res = self._try_spotify_uri(
                    resolved_query,
                    artist=clean_artist,
                    spoken_reason=last_spoken_reason,
                    raw_heard=raw_clean,
                )
                if uri_res is not None:
                    return uri_res

            elif provider == "youtube":
                return self._try_youtube(
                    resolved_query,
                    artist=clean_artist,
                    spoken_reason=last_spoken_reason,
                    limit=3,
                    raw_heard=raw_clean,
                    require_title_match=True,
                )

        return ToolResult(reply=f"I couldn't play {resolved_query}.", success=False)

    def search_spotify(self, query: str | None = None) -> ToolResult:
        """Open Spotify's in-app search for a query (never falls back to Google search)."""
        if self.network.is_currently_offline():
            return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)
        clean = self.apply_alias(query or "")
        if not clean or clean.lower() in _VAGUE_PLAY_QUERIES:
            return ToolResult(
                reply="What should I search for in Spotify?",
                success=True,
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="search_spotify",
                    missing_param="query",
                    partial_args={},
                    expires_at=time.monotonic() + 15.0,
                ),
            )

        spotify_entry = self.find_spotify_app()
        if spotify_entry is None:
            self._emit_diag("spotify_uri", "Spotify is not installed in app index")
            return self._try_youtube(clean, spoken_reason="Spotify isn't installed", limit=1)

        uri = f"spotify:search:{urllib.parse.quote(clean)}"
        self._uri_launch_fn(uri)
        return ToolResult(
            reply=f"Searching Spotify for {clean}.",
            success=True,
            data={"provider": "spotify_search", "uri": uri, "query": clean},
        )

    def next_music_result(self) -> ToolResult:
        """Cycle to the next candidate ('not that one', 'wrong song', 'next one') and save memory."""
        state = self._last_music
        if state is None:
            return ToolResult(reply="Nothing was playing yet.", success=False)

        if state.tried_count >= 3:
            return ToolResult(
                reply="What is the artist's name?",
                success=True,
                followup=PendingInteraction(
                    kind="awaiting_artist",
                    tool_name="play_music",
                    missing_param="artist",
                    partial_args={"query": state.query, "force_youtube": state.force_youtube},
                    expires_at=time.monotonic() + 20.0,
                    prompt_text="What is the artist's name?",
                    metadata={"listen_timeout_s": 15.0},
                ),
            )

        next_idx = state.index + 1

        if state.provider in {"spotify_api", "spotify_uri"} and not state.force_youtube:
            spotify_entry = self.find_spotify_app()
            if spotify_entry is not None and state.candidates and next_idx < len(state.candidates):
                handled, tool_res, diag_reason, spoken_reason, _ = self._try_spotify_api(
                    state.raw_heard,
                    state.query,
                    state.artist,
                    spotify_entry,
                    cached_candidates=state.candidates,
                    index=next_idx,
                )
                if handled and tool_res is not None:
                    return tool_res
                if diag_reason:
                    self._emit_diag("spotify_api", diag_reason)
                uri_res = self._try_spotify_uri(
                    state.query,
                    artist=state.artist,
                    spoken_reason=spoken_reason,
                    raw_heard=state.raw_heard,
                )
                if uri_res is not None:
                    return uri_res

            return self._try_youtube(
                state.query,
                artist=state.artist,
                spoken_reason="No other Spotify matches",
                index=0,
                limit=5,
                raw_heard=state.raw_heard,
            )

        # YouTube next-result cycling
        candidates = state.candidates
        if len(candidates) <= next_idx:
            try:
                search_text = f"{state.query} {state.artist}".strip() if state.artist else state.query
                candidates = self._yt_search_fn(search_text, 5)
            except Exception as exc:
                diag, _ = _format_spotify_error(exc)
                self._emit_diag("youtube", diag)
        if next_idx < len(candidates):
            return self._try_youtube(
                state.query,
                artist=state.artist,
                cached_candidates=candidates,
                index=next_idx,
                limit=5,
                raw_heard=state.raw_heard,
            )
        return ToolResult(reply=f"No more results for {state.query}.", success=False)


    def is_music_context_active(self) -> bool:
        """Return True within 120s of a successful music playback."""
        return (
            self._last_music is not None
            and self._last_play_success_at > 0.0
            and (self._time_fn() - self._last_play_success_at) <= 120.0
        )

    def match_music_context(self, raw_text: str) -> TrackCandidate | None:
        """Within 120s of a successful play, check unmatched utterances against library tracks/artists (85+)."""
        if not self.is_music_context_active():
            return None
        cleaned = " ".join(re.sub(r"[^a-zA-Z0-9\s'-]", " ", raw_text).split()).strip()
        if not cleaned:
            return None

        # Check "<title_part> by/from <artist_part>" (e.g. "after our by the weekend", "or boy, from the weekend")
        rel_m = re.match(r"^(.+?)\s+(?:by|from)\s+(.+)$", cleaned, flags=re.IGNORECASE)
        if rel_m:
            title_part = rel_m.group(1).strip()
            art_part = rel_m.group(2).strip()
            art_hit = self.store.resolve_artist(art_part, artist_aliases=self.music_cfg.artist_aliases)
            if art_hit is not None and art_hit[1] >= 85.0:
                tracks = self.store.get_tracks_by_artist(art_hit[0], limit=50)
                if tracks:
                    t_norm_q = normalize_music_text(title_part)
                    t_tight_q = t_norm_q.replace(" ", "")
                    best_tr: LibraryTrack | None = None
                    best_score = -1.0
                    for tr in tracks:
                        t_base = normalize_music_text(strip_feat_suffix(tr.title))
                        t_tight = t_base.replace(" ", "")
                        r_full = float(fuzz.ratio(t_norm_q, t_base)) if t_norm_q and t_base else 0.0
                        r_tight = float(fuzz.ratio(t_tight_q, t_tight)) if t_tight_q and t_tight else 0.0
                        r_part = float(fuzz.partial_ratio(t_tight_q, t_tight)) * 0.90 if t_tight_q and t_tight else 0.0
                        score = max(r_full, r_tight, r_part)
                        if t_tight_q and t_tight and t_tight_q in t_tight and len(t_tight_q) >= 4:
                            score = max(score, 80.0)
                        if score > best_score:
                            best_score = score
                            best_tr = tr
                    if best_tr is not None and best_score >= 45.0:
                        return TrackCandidate(
                            title=best_tr.title,
                            artist=best_tr.artist,
                            uri=best_tr.uri,
                            track_id=best_tr.track_id,
                            provider="spotify",
                            popularity=best_tr.popularity,
                            score=best_score,
                            title_sim=best_score,
                        )

        # Otherwise check direct library title (85+) or artist (85+)
        lib_hits = self.store.search_library(cleaned, min_title_score=85.0, limit=1)
        if lib_hits:
            lh = lib_hits[0]
            return TrackCandidate(
                title=lh.title,
                artist=lh.artist,
                uri=lh.uri,
                track_id=lh.track_id,
                provider="spotify",
                popularity=lh.popularity,
                score=lh.match_score,
                title_sim=lh.match_score,
            )

        art_direct = self.store.resolve_artist(cleaned, artist_aliases=self.music_cfg.artist_aliases)
        if art_direct is not None and art_direct[1] >= 85.0:
            tracks = self.store.get_tracks_by_artist(art_direct[0], limit=1)
            if tracks:
                tr = tracks[0]
                return TrackCandidate(
                    title=tr.title,
                    artist=tr.artist,
                    uri=tr.uri,
                    track_id=tr.track_id,
                    provider="spotify",
                    popularity=tr.popularity,
                    score=art_direct[1],
                    title_sim=art_direct[1],
                )
        return None

    def propose_music_context(self, raw_text: str) -> ToolResult:
        """Ask 'Play <track> by <artist>?' for a 120s music-context match ('yes' plays, 'no'/silence cancels)."""
        cand = self.match_music_context(raw_text)
        if cand is None:
            return ToolResult(reply="Sorry boss, say that again?", success=False, is_unmatched=True)
        self._pending_candidates = [cand]
        self._pending_raw_heard = raw_text
        self._pending_query = cand.title
        self._pending_artist = self._first_artist(cand.artist)
        t_tts = self._tts_title(cand.title)
        a_tts = self._first_artist(cand.artist)
        desc = f"{t_tts} by {a_tts}" if a_tts else t_tts
        prompt = f"Play {desc}?"
        return ToolResult(
            reply=prompt,
            success=True,
            followup=PendingInteraction(
                kind="confirm_top_candidate",
                tool_name="confirm_song_choice",
                missing_param="answer",
                partial_args={"raw_heard": raw_text, "cancel_on_no": "1"},
                expires_at=time.monotonic() + 20.0,
                prompt_text=prompt,
                metadata={"listen_timeout_s": 15.0},
            ),
        )


def register_media_tools(registry: ToolRegistry, manager: MediaManager) -> None:
    """Register all Phase 3b music & media tools on the ToolRegistry."""
    registry.register(
        ToolSpec(
            name="play_music",
            description="Play music via Spotify API, Spotify URI, or YouTube fallback.",
            handler=manager.play_music,
            param_types={"query": str, "artist": str, "force_youtube": bool, "artist_request": bool},
        )
    )
    registry.register(
        ToolSpec(
            name="confirm_song_choice",
            description="Confirm or reject a low-confidence song match.",
            handler=manager.confirm_song_choice,
            param_types={"answer": str, "raw_heard": str, "cancel_on_no": str},
            required=("answer",),
        )
    )
    registry.register(
        ToolSpec(
            name="offer_top_candidate_confirm",
            description="Offer the top candidate ('Should I play X by Y?') after one failed disambiguation try.",
            handler=manager.offer_top_candidate_confirm,
            param_types={"raw_heard": str},
        )
    )
    registry.register(
        ToolSpec(
            name="confirm_youtube_fallback",
            description="Try YouTube fallback or re-search Spotify with an artist name.",
            handler=manager.confirm_youtube_fallback,
            param_types={"answer": str, "raw_heard": str, "query": str, "from_yt_confirm": str},
            required=("answer",),
        )
    )
    registry.register(
        ToolSpec(
            name="pick_artist_or_song",
            description="Choose artist ('0') or song ('1') from 'Do you mean the artist <X> or the song <Y>?'",
            handler=manager.pick_artist_or_song,
            param_types={"choice": str, "raw_heard": str},
            required=("choice",),
        )
    )
    registry.register(
        ToolSpec(
            name="propose_music_context",
            description="Ask 'Play <track> by <artist>?' within 120s of a successful play.",
            handler=manager.propose_music_context,
            param_types={"raw_text": str},
            required=("raw_text",),
        )
    )
    registry.register(
        ToolSpec(
            name="pick_song_candidate",
            description="Select one of the offered track candidates by ordinal or artist/title.",
            handler=manager.pick_song_candidate,
            param_types={"choice": str, "raw_heard": str},
            required=("choice",),
        )
    )
    registry.register(
        ToolSpec(
            name="search_spotify",
            description="Open Spotify in-app search for a song or artist.",
            handler=manager.search_spotify,
            param_types={"query": str},
        )
    )
    registry.register(
        ToolSpec(
            name="next_music_result",
            description="Skip to the next search result from the previous music query.",
            handler=manager.next_music_result,
        )
    )
    registry.register(
        ToolSpec(
            name="media_control",
            description="Send a global Windows hardware media key (play/pause/stop/next/previous).",
            handler=manager.media_control,
            param_types={"action": str},
            required=("action",),
        )
    )
    registry.register(
        ToolSpec(
            name="forget_song_memory",
            description="Clear all learned song choice memory mappings.",
            handler=manager.forget_song_memory,
        )
    )
