"""Connectivity & TTS health tracker separating tts_degraded from confirmed network_offline."""

from __future__ import annotations

import socket
import threading
import time
from typing import Callable

DEFAULT_PROBE_HOSTS: tuple[tuple[str, int], ...] = (
    ("1.1.1.1", 443),
    ("8.8.8.8", 443),
)


def default_connectivity_probe(
    timeout_s: float = 1.5,
    hosts: tuple[tuple[str, int], ...] = DEFAULT_PROBE_HOSTS,
    connect_fn: Callable[[tuple[str, int], float], object] | None = None,
) -> bool:
    """
    Check two distinct well-known hosts via quick TCP connects (~1.5 s timeout each).
    Returns True if at least one host is reachable; False (offline) ONLY if BOTH fail.
    """
    opener = connect_fn or (lambda addr, t: socket.create_connection(addr, timeout=t))
    for host, port in hosts:
        try:
            sock = opener((host, port), timeout_s)
            close_fn = getattr(sock, "close", None)
            if callable(close_fn):
                close_fn()
            return True
        except OSError:
            continue
    return False


class ConnectivityTracker:
    """
    Tracks two independent 60-second degraded/offline caches:
    - tts_degraded: edge-tts is unavailable; speak with pyttsx3 immediately for ttl_s, tools unaffected.
    - network_offline: confirmed by 2-host connectivity probe (or real tool socket failure);
      blocks network tools with 'I'm offline, boss' and switches TTS to pyttsx3 immediately.
    """

    def __init__(
        self,
        ttl_s: float = 60.0,
        probe_fn: Callable[[], bool] | None = None,
        time_fn: Callable[[], float] = time.monotonic,
        print_fn: Callable[[str], None] = print,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self._probe_fn = probe_fn or default_connectivity_probe
        self._time_fn = time_fn
        self._print_fn = print_fn
        self._lock = threading.Lock()
        self._network_offline: bool = False
        self._network_offline_since: float = 0.0
        self._last_probe_at: float = 0.0
        self._tts_degraded: bool = False
        self._tts_degraded_since: float = 0.0

    def mark_network_offline(self, reason: str = "") -> None:
        """Confirm internet offline for ttl_s seconds and print '[offline mode]'."""
        del reason
        with self._lock:
            was_offline = self._network_offline
            now = self._time_fn()
            self._network_offline = True
            self._network_offline_since = now
            self._last_probe_at = now
        if not was_offline:
            self._print_fn("[offline mode]")

    def mark_offline(self, reason: str = "") -> None:
        """Alias for mark_network_offline."""
        self.mark_network_offline(reason)

    def mark_online(self) -> None:
        """Clear both network_offline and tts_degraded caches."""
        with self._lock:
            self._network_offline = False
            self._network_offline_since = 0.0
            self._last_probe_at = 0.0
            self._tts_degraded = False
            self._tts_degraded_since = 0.0

    def mark_tts_degraded(self, reason: str = "") -> None:
        """Remember edge-tts degradation for ttl_s without setting network_offline."""
        del reason
        with self._lock:
            was_degraded = self._tts_degraded
            self._tts_degraded = True
            self._tts_degraded_since = self._time_fn()
        if not was_degraded:
            self._print_fn("[tts degraded: using pyttsx3 for 60s]")

    def mark_tts_healthy(self) -> None:
        """Clear tts_degraded state after a successful edge-tts reply."""
        with self._lock:
            self._tts_degraded = False
            self._tts_degraded_since = 0.0

    def is_tts_degraded(self) -> bool:
        """Return True while edge-tts is within its 60s degraded cooldown (expires automatically)."""
        with self._lock:
            if not self._tts_degraded:
                return False
            if (self._time_fn() - self._tts_degraded_since) < self.ttl_s:
                return True
            self._tts_degraded = False
            self._tts_degraded_since = 0.0
            return False

    def probe_network_online(self) -> bool:
        """Run the 2-host connectivity probe now and update network_offline accordingly."""
        online = False
        try:
            online = bool(self._probe_fn())
        except Exception:
            online = False

        now = self._time_fn()
        if online:
            with self._lock:
                self._network_offline = False
                self._network_offline_since = 0.0
                self._last_probe_at = now
            return True

        self.mark_network_offline("connectivity probe failed")
        return False

    def is_network_offline(self, reprobe_after_s: float | None = None) -> bool:
        """Return True when network_offline is confirmed (rechecking on ttl_s or optional reprobe_after_s)."""
        with self._lock:
            if not self._network_offline:
                return False
            now = self._time_fn()
            ttl_expired = (now - self._network_offline_since) >= self.ttl_s
            last_checked = max(self._network_offline_since, self._last_probe_at)
            reprobe_due = reprobe_after_s is not None and (now - last_checked) >= float(reprobe_after_s)
            if not ttl_expired and not reprobe_due:
                return True
        return not self.probe_network_online()

    def is_currently_offline(self) -> bool:
        """Backwards-compatible alias for is_network_offline (never triggered by tts_degraded alone)."""
        return self.is_network_offline()

    def probe_startup(self) -> bool:
        """Run one quick startup check and mark network_offline only if both hosts fail."""
        return self.probe_network_online()


default_network = ConnectivityTracker()
