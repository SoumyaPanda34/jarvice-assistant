"""Phase 6 floating "liquid glass" island overlay using pure Win32 + numpy + PIL."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from functools import lru_cache
import inspect
import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Protocol

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from jarvice.brain.context import sanitize_tts_text
from jarvice.config import OverlayConfig

logger = logging.getLogger("jarvice.overlay")

OVERLAY_CLASS_NAME = "JarviceOverlay"
OVERLAY_STATES: tuple[str, ...] = ("idle", "listening", "thinking", "speaking")

# Base logical dimensions (px at 1.0x DPI, excluding outer shadow padding)
_BASE_SIZES: dict[str, tuple[int, int]] = {
    "idle": (160, 36),
    "listening": (200, 170),
    "thinking": (176, 44),
    "speaking": (440, 96),
}

# Shape corner geometry (corner_rx, corner_ry, superellipse exponent n)
_CORNER_PARAMS: dict[str, tuple[float, float, float]] = {
    "idle": (18.0, 18.0, 2.0),
    "listening": (100.0, 85.0, 4.4),
    "thinking": (22.0, 22.0, 2.0),
    "speaking": (36.0, 36.0, 4.2),
}

_TOP_MARGIN_PX = 12
_SHADOW_PAD_PX = 20
_SHADOW_OFFSET_Y_PX = 5
_SHADOW_MAX_ALPHA = 90.0

# Critically-damped / slightly underdamped 2nd-order spring (zeta=0.86, omega=18 -> ~0.5% overshoot, settles <= 340 ms)
_SPRING_ZETA = 0.86
_SPRING_OMEGA = 18.0
_SPRING_SETTLE_S = 0.35

_THINKING_PERIOD_S = 1.1
_CARD_MIN_W = 440
_CARD_MAX_W = 520
_CARD_PAD_X = 26
_CARD_LINE_HEIGHTS = (96, 114, 132)

_SEGOE_SEMIBOLD_PATH = Path(r"C:\Windows\Fonts\seguisb.ttf")
_SEGOE_UI_FONT_PATH = Path(r"C:\Windows\Fonts\segoeui.ttf")

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)

# Fullscreen states where overlay must hide (SHQueryUserNotificationState)
_QUNS_BUSY = 2
_QUNS_RUNNING_D3D_FULL_SCREEN = 3
_QUNS_PRESENTATION_MODE = 4
_FULLSCREEN_HIDE_STATES = frozenset({_QUNS_BUSY, _QUNS_RUNNING_D3D_FULL_SCREEN, _QUNS_PRESENTATION_MODE})

# Win32 constants
_WS_POPUP = 0x80000000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000
_OVERLAY_EX_STYLE = _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE

_SW_HIDE = 0
_SW_SHOWNOACTIVATE = 4
_WM_DESTROY = 0x0002
_WM_CLOSE = 0x0010
_WM_MOUSEACTIVATE = 0x0021
_WM_NCHITTEST = 0x0084
_WM_TIMER = 0x0113
_BACKDROP_REFRESH_S = 4.0
_BACKDROP_CROSSFADE_S = 0.18
_WM_QUIT = 0x0012
_PM_REMOVE = 0x0001
_QS_ALLINPUT = 0x04FF
_WM_APP_WAKE = 0x8001

_HTTRANSPARENT = -1
_MA_NOACTIVATE = 3
_ULW_ALPHA = 0x00000002
_AC_SRC_OVER = 0x00
_AC_SRC_ALPHA = 0x01
_DIB_RGB_COLORS = 0
_BI_RGB = 0
_SRCCOPY = 0x00CC0020  # Intentionally omits CAPTUREBLT so layered windows are excluded from self-capture
_MONITOR_DEFAULTTOPRIMARY = 1
_MDT_EFFECTIVE_DPI = 0
_TIMER_ANIM_ID = 1
_TIMER_FS_ID = 2
_TIMER_DOT_ID = 3
_ERROR_CLASS_ALREADY_EXISTS = 1410
_DOT_BREATHE_INTERVAL_MS = 350  # ~2.86 fps (<= 4 fps)


def _q2(val: float) -> int:
    """Quantize logical pixel size to even 2 px steps for hot LRU cache reuse."""
    return max(8, int(round(float(val) / 2.0) * 2))


def _q8(val: float) -> int:
    """Quantize corner radii during morphs to 8 px steps to minimize cache churn."""
    return max(4, int(round(float(val) / 8.0) * 8))


def _q16(val: float) -> int:
    """Quantize transitional morph sizes to 16 px steps to keep morph CPU peaks low."""
    return max(8, int(round(float(val) / 16.0) * 16))


def _q32(val: float) -> int:
    """Quantize morph height steps to 32 px during transitions."""
    return max(8, int(round(float(val) / 32.0) * 32))


def _q64(val: float) -> int:
    """Quantize wide morph width transitions to 64 px steps to keep peak CPU low."""
    return max(8, int(round(float(val) / 64.0) * 64))


def _smoothstep(x: float) -> float:
    c = max(0.0, min(1.0, float(x)))
    return c * c * (3.0 - 2.0 * c)


class OverlayProtocol(Protocol):
    """Non-blocking runtime interface for driving the desktop overlay."""

    def start(self) -> None: ...
    def stop(self, timeout_s: float = 1.0) -> None: ...
    def set_state(self, state: str) -> None: ...
    def push_level(self, level: float) -> None: ...
    def show_reply(self, text: str) -> None: ...
    def set_suspended(self, suspended: bool) -> None: ...


class NullOverlay:
    """Zero-overhead O(1) no-op overlay used in non-voice modes, --no-overlay, and failure fallback."""

    def start(self) -> None:
        return None

    def stop(self, timeout_s: float = 1.0) -> None:
        del timeout_s
        return None

    def set_state(self, state: str) -> None:
        del state
        return None

    def push_level(self, level: float) -> None:
        del level
        return None

    def show_reply(self, text: str) -> None:
        del text
        return None

    def set_suspended(self, suspended: bool) -> None:
        del suspended
        return None


def _clamp_level(value: float) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return max(0.0, min(1.0, num))


class LevelSmoother:
    """Exponential audio level smoother with optional slew-rate limit (per second), clamped to [0, 1]."""

    def __init__(
        self,
        attack_s: float = 0.04,
        release_s: float = 0.25,
        max_rate_per_s: float | None = None,
    ) -> None:
        self.attack_s = max(1e-3, float(attack_s))
        self.release_s = max(1e-3, float(release_s))
        self.max_rate_per_s: float | None = (
            max(1e-6, float(max_rate_per_s)) if max_rate_per_s is not None else None
        )
        self.value: float = 0.0

    def update(self, target: float, dt: float) -> float:
        tgt = _clamp_level(target)
        if not math.isfinite(dt) or dt <= 0.0:
            return self.value
        tau = self.attack_s if tgt > self.value else self.release_s
        alpha = 1.0 - math.exp(-float(dt) / tau)
        next_val = self.value + (tgt - self.value) * alpha
        if self.max_rate_per_s is not None:
            max_delta = self.max_rate_per_s * float(dt)
            delta = next_val - self.value
            if delta > max_delta:
                next_val = self.value + max_delta
            elif delta < -max_delta:
                next_val = self.value - max_delta
        self.value = _clamp_level(next_val)
        return self.value

    def reset(self) -> None:
        self.value = 0.0


class _SpringValue:
    """2nd-order spring integrated in <=4 ms substeps for frame-rate independence."""

    def __init__(self, value: float) -> None:
        self.value: float = float(value)
        self.vel: float = 0.0
        self.target: float = float(value)

    def reset(self, value: float) -> None:
        self.value = float(value)
        self.target = float(value)
        self.vel = 0.0

    def set_target(self, target: float) -> None:
        self.target = float(target)

    def step(self, dt: float, *, settled: bool = False) -> None:
        if settled:
            self.value = self.target
            self.vel = 0.0
            return
        if dt <= 0.0:
            return
        rem = min(0.15, float(dt))
        w2 = _SPRING_OMEGA * _SPRING_OMEGA
        c = 2.0 * _SPRING_ZETA * _SPRING_OMEGA
        while rem > 1e-6:
            h = min(0.004, rem)
            acc = -w2 * (self.value - self.target) - c * self.vel
            self.vel += acc * h
            self.value += self.vel * h
            rem -= h
        if abs(self.value - self.target) < 0.2 and abs(self.vel) < 0.8:
            self.value = self.target
            self.vel = 0.0

    @property
    def is_settled(self) -> bool:
        return abs(self.value - self.target) < 0.25 and abs(self.vel) < 0.8


@dataclass(slots=True)
class OverlaySnapshot:
    state: str
    t: float
    size: tuple[int, int]
    reply_text: str
    visible: bool
    animating: bool
    corner_rx: float = 18.0
    corner_ry: float = 18.0
    corner_n: float = 2.0
    lens_reveal: float = 1.0
    streak_reveal: float = 1.0


def _strip_markdown(text: str) -> str:
    cleaned = _MD_LINK_RE.sub(r"\1", text or "")
    cleaned = _URL_RE.sub(" ", cleaned)
    lines = [re.sub(r"^\s*(?:[-*•]+|\d+[.)]|#+|>+)\s*", "", ln) for ln in cleaned.splitlines()]
    cleaned = " ".join(lines)
    return re.sub(r"[`*#_~]+", "", cleaned)


@lru_cache(maxsize=16)
def _load_ui_font(font_size: int, *, semibold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (_SEGOE_SEMIBOLD_PATH, _SEGOE_UI_FONT_PATH) if semibold else (_SEGOE_UI_FONT_PATH,)
    for path in candidates:
        try:
            if path.is_file():
                return ImageFont.truetype(str(path), size=max(10, int(font_size)))
        except Exception:
            pass
    for name in (("seguisb.ttf", "segoeui.ttf") if semibold else ("segoeui.ttf",)):
        try:
            return ImageFont.truetype(name, size=max(10, int(font_size)))
        except Exception:
            pass
    return ImageFont.load_default()


def format_overlay_text(
    text: str,
    max_width_px: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
    *,
    max_lines: int = 3,
) -> list[str]:
    """Sanitize reply text (no markdown/URL/emoji) and wrap up to max_lines with ellipsis if clipped."""
    clean = sanitize_tts_text(_strip_markdown(text or "")).strip()
    if not clean or max_width_px <= 16 or max_lines < 1:
        return []
    use_font = font or _load_ui_font(18, semibold=True)
    dummy = Image.new("L", (4, 4), 0)
    draw = ImageDraw.Draw(dummy)

    def _w(s: str) -> float:
        return float(draw.textlength(s, font=use_font))

    words = clean.split()
    lines: list[str] = []
    idx = 0
    while idx < len(words) and len(lines) < max_lines:
        word = words[idx]
        cur = word
        if _w(cur) > max_width_px:
            while len(cur) > 1 and _w(cur + "...") > max_width_px:
                cur = cur[:-1]
            lines.append(cur + "..." if idx < len(words) - 1 or _w(word) > max_width_px else cur)
            idx += 1
            continue
        idx += 1
        while idx < len(words):
            cand = f"{cur} {words[idx]}"
            if _w(cand) <= max_width_px:
                cur = cand
                idx += 1
            else:
                break
        lines.append(cur)

    if idx < len(words) and lines:
        last = lines[-1].rstrip(" .,;:-")
        while last and _w(f"{last}...") > max_width_px:
            if " " in last:
                last = last.rsplit(" ", 1)[0].rstrip(" .,;:-")
            else:
                last = last[:-1]
        lines[-1] = f"{last}..." if last else "..."
    return lines[:max_lines]


@lru_cache(maxsize=32)
def card_size_for_text(text: str, *, dpi_scale: float = 1.0, show_text: bool = True) -> tuple[int, int]:
    """Compute quantized reply card (width, height) in 440..520 x 96..132 (DPI-scaled)."""
    scale = max(1.0, float(dpi_scale))
    if not show_text or not (text or "").strip():
        return _q2(_CARD_MIN_W * scale), _q2(_CARD_LINE_HEIGHTS[0] * scale)

    font_sz = max(12, round(18 * scale))
    font = _load_ui_font(font_sz, semibold=True)
    pad_x = round(_CARD_PAD_X * scale)

    # Try narrowest width (440) first for compact 1-line replies; expand up to 520 if multi-line
    for cand_w in (_CARD_MIN_W, 480, _CARD_MAX_W):
        scaled_w = _q2(cand_w * scale)
        max_text_w = scaled_w - 2 * pad_x
        lines = format_overlay_text(text, max_text_w, font=font, max_lines=3)
        n_lines = max(1, min(3, len(lines)))
        if n_lines == 1 and cand_w == _CARD_MIN_W:
            return scaled_w, _q2(_CARD_LINE_HEIGHTS[0] * scale)
        if n_lines <= 2 and cand_w >= 480:
            # Measure actual line widths to size snugly in [440, 520]
            dummy = Image.new("L", (4, 4), 0)
            draw = ImageDraw.Draw(dummy)
            longest = max((draw.textlength(ln, font=font) for ln in lines), default=0.0)
            snug_logical = max(_CARD_MIN_W, min(_CARD_MAX_W, int(math.ceil((longest + 2 * pad_x + 8) / scale))))
            return _q2(snug_logical * scale), _q2(_CARD_LINE_HEIGHTS[n_lines - 1] * scale)

    scaled_w = _q2(_CARD_MAX_W * scale)
    max_text_w = scaled_w - 2 * pad_x
    lines = format_overlay_text(text, max_text_w, font=font, max_lines=3)
    n_lines = max(1, min(3, len(lines)))
    return scaled_w, _q2(_CARD_LINE_HEIGHTS[n_lines - 1] * scale)


class OverlayStateMachine:
    """Clock-injectable spring state machine driving morphs, ordered dome reveal, and reply text."""

    def __init__(
        self,
        *,
        idle_visible: bool = True,
        dpi_scale: float = 1.0,
        clock_fn: Callable[[], float] = time.perf_counter,  # 0.1 us; time.monotonic is 15.6 ms on Windows
    ) -> None:
        self.idle_visible = bool(idle_visible)
        self.dpi_scale = max(1.0, float(dpi_scale))
        self._clock_fn = clock_fn
        self._started_at = float(clock_fn())
        self.state: str = "idle"
        self.prev_state: str = "idle"
        self.reply_text: str = ""

        bw, bh = _BASE_SIZES["idle"]
        brx, bry, bn = _CORNER_PARAMS["idle"]
        self._w = _SpringValue(round(bw * self.dpi_scale))
        self._h = _SpringValue(round(bh * self.dpi_scale))
        self._rx = _SpringValue(brx * self.dpi_scale)
        self._ry = _SpringValue(bry * self.dpi_scale)
        self._n = _SpringValue(bn)

        self._morph_start = self._started_at - (_SPRING_SETTLE_S + 0.01)
        self._last_step_at = self._started_at
        self._idle_frame_rendered = False
        self._voice_level = 0.0

    def _target_geometry(self, state: str) -> tuple[float, float, float, float, float]:
        if state == "speaking":
            w, h = card_size_for_text(self.reply_text, dpi_scale=self.dpi_scale, show_text=True)
            rx, ry, n = _CORNER_PARAMS["speaking"]
            return float(w), float(h), rx * self.dpi_scale, ry * self.dpi_scale, n
        bw, bh = _BASE_SIZES.get(state, _BASE_SIZES["idle"])
        rx, ry, n = _CORNER_PARAMS.get(state, _CORNER_PARAMS["idle"])
        return (
            float(round(bw * self.dpi_scale)),
            float(round(bh * self.dpi_scale)),
            rx * self.dpi_scale,
            ry * self.dpi_scale,
            n,
        )

    def set_dpi_scale(self, dpi_scale: float) -> None:
        scale = max(1.0, float(dpi_scale))
        if abs(scale - self.dpi_scale) < 1e-3:
            return
        self.dpi_scale = scale
        tw, th, trx, try_, tn = self._target_geometry(self.state)
        self._w.reset(tw)
        self._h.reset(th)
        self._rx.reset(trx)
        self._ry.reset(try_)
        self._n.reset(tn)
        self._idle_frame_rendered = False

    def set_voice_level(self, level: float) -> None:
        self._voice_level = _clamp_level(level)

    def set_state(self, state: str, now: float | None = None) -> None:
        norm = str(state or "").strip().lower()
        if norm not in OVERLAY_STATES:
            return
        ts = self._clock_fn() if now is None else float(now)
        self._advance(ts)
        if norm == self.state:
            return
        self.prev_state = self.state
        self.state = norm
        if norm == "idle":
            self.reply_text = ""
            self._idle_frame_rendered = False
        tw, th, trx, try_, tn = self._target_geometry(norm)
        self._w.set_target(tw)
        self._h.set_target(th)
        self._rx.set_target(trx)
        self._ry.set_target(try_)
        self._n.set_target(tn)
        self._morph_start = ts

    def show_reply(self, text: str, now: float | None = None) -> None:
        ts = self._clock_fn() if now is None else float(now)
        if self.state == "idle":
            return  # ignore late replies arriving after returning to idle
        self.reply_text = str(text or "")
        if self.state == "speaking":
            self._advance(ts)
            tw, th, trx, try_, tn = self._target_geometry("speaking")
            self._w.set_target(tw)
            self._h.set_target(th)
            self._rx.set_target(trx)
            self._ry.set_target(try_)
            self._n.set_target(tn)
            self._morph_start = ts

    def _advance(self, ts: float) -> bool:
        dt = max(0.0, ts - self._last_step_at)
        self._last_step_at = ts
        elapsed = max(0.0, ts - self._morph_start)
        settled_time = elapsed >= (_SPRING_SETTLE_S - 1e-6)
        for spr in (self._w, self._h, self._rx, self._ry, self._n):
            spr.step(dt, settled=settled_time)
        return not (
            settled_time
            and self._w.is_settled
            and self._h.is_settled
            and self._rx.is_settled
            and self._ry.is_settled
            and self._n.is_settled
        )

    def mark_idle_rendered(self, now: float | None = None) -> None:
        ts = self._clock_fn() if now is None else float(now)
        settled_time = max(0.0, ts - self._morph_start) >= (_SPRING_SETTLE_S - 1e-6)
        if self.state == "idle" and settled_time and self._w.is_settled and self._h.is_settled:
            self._idle_frame_rendered = True

    def should_tick(self, now: float | None = None) -> bool:
        ts = self._clock_fn() if now is None else float(now)
        elapsed = max(0.0, ts - self._morph_start)
        morphing = (
            elapsed < (_SPRING_SETTLE_S - 1e-6)
            or not self._w.is_settled
            or not self._h.is_settled
            or not self._rx.is_settled
            or not self._ry.is_settled
            or not self._n.is_settled
        )
        if self.state != "idle":
            return True
        if morphing:
            return True
        return not self._idle_frame_rendered

    def snapshot(self, now: float | None = None) -> OverlaySnapshot:
        ts = self._clock_fn() if now is None else float(now)
        morphing = self._advance(ts)
        elapsed = max(0.0, ts - self._morph_start)
        t_anim = max(0.0, ts - self._started_at)

        w = self._w.value
        h = self._h.value
        # Smoothness: sizes move in fine 2 px steps every frame. (Task 7 snapped morphs to 64x32 px buckets and the
        # breathing to 3 discrete sizes to keep caches hot, which made every transition visibly jump.)
        if self.state == "listening" and not morphing:
            raw_s = math.sin(t_anim * 2.2) * (0.45 + 0.55 * self._voice_level)
            breath = 1.0 + 0.03 * raw_s  # continuous +-3% breathing
            size = (_q2(w * breath), _q2(h * breath))
        else:
            size = (_q2(w), _q2(h))

        # Ordered dome entry (0-120 ms black top expands -> 80-300 ms lens opens -> 140-320 ms streak fades in)
        # Reverse ordering when returning to idle (lens & streak retract first)
        if self.state == "listening":
            lens_reveal = _smoothstep((elapsed - 0.08) / 0.22)
            streak_reveal = _smoothstep((elapsed - 0.14) / 0.18)
        elif self.state == "speaking":
            lens_reveal = _smoothstep((elapsed - 0.04) / 0.18)
            streak_reveal = _smoothstep((elapsed - 0.08) / 0.16)
        elif self.state == "idle" and morphing and self.prev_state in {"listening", "speaking"}:
            lens_reveal = max(0.0, 1.0 - _smoothstep(elapsed / 0.18))
            streak_reveal = max(0.0, 1.0 - _smoothstep(elapsed / 0.12))
        else:
            lens_reveal = 0.0
            streak_reveal = 0.0

        visible = self.state != "idle" or self.idle_visible or morphing
        animating = self.state != "idle" or morphing or not self._idle_frame_rendered
        # Corner radius and superellipse exponent interpolate continuously through morphs (no 16 px radius steps and
        # no snap to n=2 during the morph followed by a pop back to the squircle at the end).
        rx_out = float(_q2(self._rx.value)) if morphing else max(4.0, self._rx.value)
        ry_out = float(_q2(self._ry.value)) if morphing else max(4.0, self._ry.value)
        n_clamped = max(2.0, min(5.2, self._n.value))
        n_out = round(n_clamped * 10.0) / 10.0 if morphing else n_clamped
        return OverlaySnapshot(
            state=self.state,
            t=t_anim,
            size=size,
            reply_text=self.reply_text,
            visible=visible,
            animating=animating,
            corner_rx=rx_out,
            corner_ry=ry_out,
            corner_n=n_out,
            lens_reveal=lens_reveal,
            streak_reveal=streak_reveal,
        )


def _compute_sdf_distance(
    w: int,
    h: int,
    rx: float,
    ry: float,
    n: float,
) -> np.ndarray:
    """Analytic signed distance in pixels using 4-way quadrant symmetry (~4x faster)."""
    hx = 0.5 * w
    hy = 0.5 * h
    crx = max(2.0, min(float(rx), hx))
    cry = max(2.0, min(float(ry), hy))
    bx = max(0.0, hx - crx)
    by = max(0.0, hy - cry)

    qw_h = (h + 1) // 2
    qw_w = (w + 1) // 2
    ax = np.abs(np.arange(qw_w, dtype=np.float32) + 0.5 - hx)[None, :]
    ay = np.abs(np.arange(qw_h, dtype=np.float32) + 0.5 - hy)[:, None]

    qx = np.maximum(ax - bx, 0.0)
    qy = np.maximum(ay - by, 0.0)

    u = qx / crx
    v = qy / cry
    if abs(n - 2.0) < 0.05:
        s = np.sqrt(np.maximum(u * u + v * v, 1e-12))
        s_inv = 1.0 / np.maximum(s, 1e-6)
        du = u / crx
        dv = v / cry
    else:
        s_pow = np.power(u, n) + np.power(v, n)
        s = np.power(np.maximum(s_pow, 1e-12), 1.0 / n)
        s_inv = np.power(np.maximum(s, 1e-6), 1.0 - n)
        du = np.power(np.maximum(u, 1e-6), n - 1.0) / crx
        dv = np.power(np.maximum(v, 1e-6), n - 1.0) / cry

    grad = np.maximum(s_inv * np.sqrt(du * du + dv * dv), 1e-6)
    corner_dist = (s - 1.0) / grad
    in_core = (qx <= 0.0) & (qy <= 0.0)
    box_dist = np.maximum(ax - hx, ay - hy)
    tl = np.where(in_core, box_dist, corner_dist).astype(np.float32)

    out = np.empty((h, w), dtype=np.float32)
    out[:qw_h, :qw_w] = tl
    rem_w = w - qw_w
    rem_h = h - qw_h
    if rem_w > 0:
        out[:qw_h, qw_w:] = tl[:, rem_w - 1 :: -1]
    if rem_h > 0:
        out[qw_h:, :] = out[rem_h - 1 :: -1, :]
    return out


@lru_cache(maxsize=64)
def _shape_bundle(
    w: int,
    h: int,
    qrx: int,
    qry: int,
    qn_half: int,
    pad: int,
    dpi_q: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Cached SDF masks, AA edge coordinates, specular rim mask, and half-res blurred shadow."""
    dpi_scale = max(1.0, dpi_q / 100.0)
    n = max(2.0, qn_half / 2.0)
    dist = _compute_sdf_distance(w, h, float(qrx), float(qry), n)
    aa_px = 1.5
    outer = np.clip(0.5 - dist / aa_px, 0.0, 1.0).astype(np.float32)

    interior_mask = dist <= -0.75
    outside_mask = outer <= 0.002
    aa_ys, aa_xs = np.nonzero((outer > 0.002) & (outer < 0.998))
    aa_vals = outer[aa_ys, aa_xs]

    # Specular lower rim (1-1.5 px crisp edge highlight + 3-4 px inner dark Fresnel band)
    spec_band = np.clip(1.0 - np.abs(dist + 0.65) / (0.85 * dpi_scale), 0.0, 1.0) * outer
    fresnel_band = np.clip(1.0 - np.abs(dist + 2.8 * dpi_scale) / (1.8 * dpi_scale), 0.0, 1.0) * outer

    shadow_u8: np.ndarray | None = None
    if pad > 0:
        cw = w + 2 * pad
        ch = h + 2 * pad
        sw = max(16, cw // 2)
        sh = max(16, ch // 2)
        sh_src = np.zeros((ch, cw), dtype=np.uint8)
        dy_off = min(pad + round(_SHADOW_OFFSET_Y_PX * dpi_scale), max(0, ch - h))
        sh_src[dy_off : dy_off + h, pad : pad + w] = (outer * 255.0).astype(np.uint8)
        small = Image.fromarray(sh_src, mode="L").resize((sw, sh), Image.Resampling.BILINEAR)
        blurred = small.filter(ImageFilter.BoxBlur(radius=max(2.0, 4.0 * dpi_scale)))
        full_sh = blurred.resize((cw, ch), Image.Resampling.BILINEAR)
        sh_f = np.asarray(full_sh, dtype=np.float32) * (_SHADOW_MAX_ALPHA / 255.0)
        shadow_u8 = np.clip(sh_f + 0.5, 0.0, _SHADOW_MAX_ALPHA).astype(np.uint8)

    return outer, dist, interior_mask, outside_mask, aa_ys, aa_xs, aa_vals, spec_band, fresnel_band, shadow_u8


@lru_cache(maxsize=32)
def _lens_refraction_map(
    w: int,
    h: int,
    lens_y0: int,
    k_lens_q: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Cached displacement index maps for center ~1.14x magnification + inward rim bend + RGB split."""
    lens_h = max(2, h - lens_y0)
    k_lens = k_lens_q / 100.0
    xs_grid = np.arange(w, dtype=np.float32)[None, :] + 0.5
    ys_grid = np.arange(lens_y0, h, dtype=np.float32)[:, None] + 0.5

    lx_c = 0.5 * w
    ly_c = lens_y0 + 0.5 * lens_h
    nx = (xs_grid - lx_c) / max(1.0, 0.5 * w)
    ny = (ys_grid - ly_c) / max(1.0, 0.5 * lens_h)

    r2 = np.clip(nx * nx + 0.85 * (ny * ny), 0.0, 1.0)
    r = np.sqrt(r2)
    bend = k_lens * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - r2)))
    mag_inv = 1.0 / 1.14  # ~1.14x center magnification

    pull = mag_inv * (1.0 - bend)
    src_x = lx_c + (xs_grid - lx_c) * pull
    src_y = ly_c + (ys_grid - ly_c) * pull

    # Subtle radial chromatic dispersion (±1 px outward/inward toward rim)
    disp = np.round(nx * (0.6 + 0.8 * r)).astype(np.int32)
    xs_g = np.clip(np.round(src_x).astype(np.int32), 0, w - 1)
    ys_g = np.clip(np.round(src_y - lens_y0).astype(np.int32), 0, lens_h - 1)
    xs_r = np.clip(xs_g + disp, 0, w - 1)
    xs_b = np.clip(xs_g - disp, 0, w - 1)
    ys_rb = np.broadcast_to(ys_g, xs_g.shape)

    # Procedural glass depth gradient & inner cool vignette
    fresnel_dark = 1.0 - 0.34 * np.power(r, 1.8)
    return xs_b, ys_rb, xs_g, ys_g, xs_r, ys_rb, fresnel_dark.astype(np.float32)


@lru_cache(maxsize=32)
def _render_text_layer(
    w: int,
    h: int,
    text: str,
    font_size: int,
    pad_x: int,
    zone_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Rasterize left-aligned crisp white reply text strictly inside opaque card top zone."""
    max_w = w - 2 * pad_x
    if max_w <= 20 or zone_h <= 16:
        return None
    font = _load_ui_font(font_size, semibold=True)
    lines = format_overlay_text(text, max_w, font=font, max_lines=3)
    if not lines:
        return None

    img = Image.new("L", (w, zone_h), 0)
    draw = ImageDraw.Draw(img)
    line_heights: list[int] = []
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        line_heights.append(max(14, bbox[3] - bbox[1]))
    gap = max(4, round(font_size * 0.24))
    total_h = sum(line_heights) + gap * (len(lines) - 1)
    y = max(6, (zone_h - total_h) // 2 - 1)
    for ln, lh in zip(lines, line_heights):
        draw.text((pad_x, y), ln, fill=255, font=font)
        y += lh + gap

    arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    tys, txs = np.nonzero(arr > 0.01)
    if tys.size == 0:
        return None
    return tys, txs, arr[tys, txs]


@lru_cache(maxsize=32)
def _pill_inner_silhouette(w: int, h: int, dpi_q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Faint darker/lighter capsule silhouette inside opaque dome top suggesting origin island."""
    scale = max(1.0, dpi_q / 100.0)
    pw = min(w - 16, round(156 * scale))
    ph = min(h // 2 - 8, round(34 * scale))
    if pw < 40 or ph < 16:
        return None
    d = _compute_sdf_distance(pw, ph, ph * 0.5, ph * 0.5, 2.0)
    m = np.clip(0.5 - d / 1.5, 0.0, 1.0)
    sy, sx = np.nonzero(m > 0.02)
    if sy.size == 0:
        return None
    x0 = (w - pw) // 2
    y0 = max(2, round(2 * scale))
    return sy + y0, sx + x0, (m[sy, sx] * 0.07).astype(np.float32)


def _upsample_u8(small_bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    u8 = np.clip(small_bgr, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB").resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _lens_split_row(state: str, h: int, lens_reveal: float = 1.0) -> int:
    if state == "listening":
        base_split = int(round(h * 0.55))
        return min(h, int(round(h - (h - base_split) * max(0.0, min(1.0, lens_reveal)))))
    if state == "speaking":
        base_split = int(round(h * 0.78))
        return min(h, int(round(h - (h - base_split) * max(0.0, min(1.0, lens_reveal)))))
    return h


@lru_cache(maxsize=16)
def _streak_static(
    w: int,
    h: int,
    y_split: int,
    dpi_q: int,
    curved: bool,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute static coordinates, arch profile, edge fade, and chromatic fringe RGB for streak."""
    dpi_scale = max(1.0, dpi_q / 100.0)
    half_margin = max(14, round(18 * dpi_scale))
    y0 = max(0, y_split - half_margin)
    y1 = min(h, y_split + half_margin + (6 if curved else 4))
    bh = max(4, y1 - y0)
    hw = max(16, w // 4)
    hh = max(4, bh // 2)

    nx = np.linspace(-1.0, 1.0, num=hw, dtype=np.float32)[None, :]
    ys = np.linspace(float(y0), float(y1 - 1), num=hh, dtype=np.float32)[:, None]

    arch_prof = (1.0 - nx * nx).astype(np.float32)
    x_fade = np.clip(1.0 - np.power(np.abs(nx), 4.0), 0.12, 1.0).astype(np.float32)

    warm_w = np.clip((-nx - 0.05) * 1.45, 0.0, 1.0)
    cool_w = np.clip((nx - 0.05) * 1.45, 0.0, 1.0)
    neutral_w = np.clip(1.0 - warm_w - cool_w, 0.0, 1.0)
    blue_shift = np.clip((nx - 0.35) * 1.5, 0.0, 1.0)
    cool_b = 255.0
    cool_g = 225.0 * (1.0 - blue_shift) + 140.0 * blue_shift
    cool_r = 92.0 * (1.0 - blue_shift) + 90.0 * blue_shift

    fringe_b = (warm_w * 71.0 + cool_w * cool_b + neutral_w * 235.0).astype(np.float32)
    fringe_g = (warm_w * 179.0 + cool_w * cool_g + neutral_w * 242.0).astype(np.float32)
    fringe_r = (warm_w * 255.0 + cool_w * cool_r + neutral_w * 255.0).astype(np.float32)

    # Precompute phase vectors for nx so wave evaluation needs only 3 vector calls
    kx1 = (3.0 * nx).astype(np.float32)
    kx2 = (5.8 * nx).astype(np.float32)
    kx3 = (8.6 * nx).astype(np.float32)
    return y0, y1, bh, hw, ys, arch_prof, x_fade, fringe_b, fringe_g, fringe_r, (kx1, kx2, kx3)


def _render_caustic_streak(
    w: int,
    h: int,
    y_split: int,
    t: float,
    lvl: float,
    streak_reveal: float,
    *,
    dpi_scale: float,
    curved: bool,
    geo_level: float | None = None,
    glow_level: float | None = None,
) -> tuple[int, int, np.ndarray]:
    """Compute caustic horizontal streak + warm/cool chromatic fringes on coarse grid, upsampled."""
    y0, y1, bh, _hw, ys, arch_prof, x_fade, fringe_b, fringe_g, fringe_r, (kx1, kx2, kx3) = _streak_static(
        w, h, y_split, round(dpi_scale * 100), curved
    )
    geo_lvl = _clamp_level(lvl if geo_level is None else geo_level)
    glow_lvl = _clamp_level(lvl if glow_level is None else glow_level)

    arch_px = ((5.0 + 2.2 * geo_lvl) if curved else (1.5 + 0.6 * geo_lvl)) * dpi_scale
    y_curve = float(y_split) - arch_px * arch_prof
    amp_px = (0.7 + 3.2 * geo_lvl) * dpi_scale
    wave = amp_px * (
        0.55 * np.sin(kx1 + 3.4 * t)
        + 0.30 * np.sin(kx2 - 2.3 * t)
        + 0.15 * np.cos(kx3 + 4.5 * t)
    )
    dy = ys - (y_curve + wave)

    gain = (1.0 + 0.42 * glow_lvl) * max(0.0, min(1.0, streak_reveal))
    sigma_core = (1.15 + 0.85 * glow_lvl) * dpi_scale
    sigma_bloom = (4.8 + 2.2 * glow_lvl) * dpi_scale
    inv_c2 = -0.5 / (sigma_core * sigma_core)
    inv_b2 = -0.5 / (sigma_bloom * sigma_bloom)
    dy2 = dy * dy
    core = np.exp(dy2 * inv_c2) * ((0.82 * gain) * x_fade)
    bloom = np.exp(dy2 * inv_b2) * ((0.44 * gain) * x_fade)

    core_245 = core * 245.0
    small = np.empty((ys.shape[0], kx1.shape[1], 3), dtype=np.uint8)
    small[:, :, 0] = np.clip(bloom * fringe_b + core_245, 0.0, 255.0).astype(np.uint8)
    small[:, :, 1] = np.clip(bloom * fringe_g + core_245, 0.0, 255.0).astype(np.uint8)
    small[:, :, 2] = np.clip(bloom * fringe_r + core_245, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(small, mode="RGB").resize((w, bh), Image.Resampling.BILINEAR)
    return y0, y1, np.asarray(img, dtype=np.uint8)


@lru_cache(maxsize=64)
def _static_base_canvas(
    norm_state: str,
    w: int,
    h: int,
    qrx: int,
    qry: int,
    qn_half: int,
    pad_px: int,
    dpi_q: int,
    master_op_q: int,
    show_text: bool,
    text: str,
) -> np.ndarray:
    """Pre-render static shadow + opaque black + gloss + inner silhouette + speaking text once per geometry/text."""
    scale = max(1.0, dpi_q / 100.0)
    master_op = max(0.05, min(1.0, master_op_q / 100.0))
    outer, dist, _im, outside_mask, aa_ys, aa_xs, aa_vals, _sb, _fb, shadow_u8 = _shape_bundle(
        w, h, qrx, qry, qn_half, pad_px, dpi_q
    )

    shape = np.zeros((h, w, 4), dtype=np.uint8)
    shape[:, :, 3] = 255
    shape[:, :, 0] = 3
    shape[:, :, 1] = 2
    shape[:, :, 2] = 2

    top_zone_h = max(8, min(h, round(h * 0.42)))
    inner_fade = np.clip((-dist[:top_zone_h, :] - 2.5 * scale) / (10.0 * scale), 0.0, 1.0)
    y_norm = np.linspace(0.0, 1.0, num=top_zone_h, dtype=np.float32)[:, None]
    x_abs = np.abs(np.linspace(-1.0, 1.0, num=w, dtype=np.float32))[None, :]
    gloss = inner_fade * (1.0 - y_norm) * np.clip(0.35 + 0.65 * x_abs, 0.0, 1.0)
    if top_zone_h > 0:
        g_add = np.clip(gloss * 10.0, 0.0, 12.0).astype(np.uint8)
        shape[:top_zone_h, :, 0] = np.clip(shape[:top_zone_h, :, 0].astype(np.int16) + g_add, 0, 255).astype(np.uint8)
        shape[:top_zone_h, :, 1] = np.clip(shape[:top_zone_h, :, 1].astype(np.int16) + g_add, 0, 255).astype(np.uint8)
        shape[:top_zone_h, :, 2] = np.clip(shape[:top_zone_h, :, 2].astype(np.int16) + g_add, 0, 255).astype(np.uint8)

    if norm_state == "listening":
        sil = _pill_inner_silhouette(w, h, dpi_q)
        if sil is not None:
            sy, sx, sa = sil
            shape[sy, sx, 0] = np.clip(shape[sy, sx, 0] + np.round(sa * 210.0), 0, 255).astype(np.uint8)
            shape[sy, sx, 1] = np.clip(shape[sy, sx, 1] + np.round(sa * 220.0), 0, 255).astype(np.uint8)
            shape[sy, sx, 2] = np.clip(shape[sy, sx, 2] + np.round(sa * 235.0), 0, 255).astype(np.uint8)

    if norm_state == "speaking" and show_text and text:
        font_sz = max(12, round(18 * scale))
        pad_x = round(_CARD_PAD_X * scale)
        # Lay the text out ONCE for the card's final size (lru-cached) and clip it into the current, possibly still
        # morphing, card. Re-wrapping for every in-between width cost ~6 ms per frame (dropped frames) and made the
        # words jump between lines during the morph.
        final_w, final_h = card_size_for_text(text, dpi_scale=scale, show_text=True)
        lay_w, lay_h = max(w, final_w), max(h, final_h)
        txt_zone_h = max(16, _lens_split_row("speaking", lay_h, 1.0) - 4)
        txt_layer = _render_text_layer(lay_w, lay_h, text, font_sz, pad_x, txt_zone_h)
        if txt_layer is not None:
            tys, txs, ta = txt_layer
            cur_zone_h = max(16, _lens_split_row("speaking", h, 1.0) - 4)
            keep = (txs < w - max(2, pad_x // 2)) & (tys < min(cur_zone_h, h))
            if not bool(keep.all()):
                tys, txs, ta = tys[keep], txs[keep], ta[keep]
            shape[tys, txs, 0] = np.clip(shape[tys, txs, 0] * (1.0 - ta) + 250.0 * ta, 0, 255).astype(np.uint8)
            shape[tys, txs, 1] = np.clip(shape[tys, txs, 1] * (1.0 - ta) + 247.0 * ta, 0, 255).astype(np.uint8)
            shape[tys, txs, 2] = np.clip(shape[tys, txs, 2] * (1.0 - ta) + 245.0 * ta, 0, 255).astype(np.uint8)

    shape[outside_mask] = 0
    if master_op < 0.999:
        shape[:, :, :4] = np.round(shape[:, :, :4].astype(np.float32) * master_op).astype(np.uint8)
    if aa_ys.size:
        av = (aa_vals * master_op)[:, None]
        shape[aa_ys, aa_xs] = np.clip(np.round(shape[aa_ys, aa_xs].astype(np.float32) * av), 0, 255).astype(np.uint8)
        a_edge = shape[aa_ys, aa_xs, 3]
        for ch in range(3):
            shape[aa_ys, aa_xs, ch] = np.minimum(shape[aa_ys, aa_xs, ch], a_edge)

    if pad_px == 0 or shadow_u8 is None:
        return shape

    cw = w + 2 * pad_px
    ch = h + 2 * pad_px
    out = np.zeros((ch, cw, 4), dtype=np.uint8)
    sh_a = np.round(shadow_u8.astype(np.float32) * master_op).astype(np.uint8)
    out[:, :, 3] = sh_a
    sa_box = sh_a[pad_px : pad_px + h, pad_px : pad_px + w]
    inv_a = 1.0 - (shape[:, :, 3].astype(np.float32) * (1.0 / 255.0))
    out_a = np.clip(shape[:, :, 3].astype(np.float32) + sa_box.astype(np.float32) * inv_a, 0, 255).astype(np.uint8)
    out[pad_px : pad_px + h, pad_px : pad_px + w, :3] = shape[:, :, :3]
    out[pad_px : pad_px + h, pad_px : pad_px + w, 3] = out_a
    for ch_idx in range(3):
        out[pad_px : pad_px + h, pad_px : pad_px + w, ch_idx] = np.minimum(
            out[pad_px : pad_px + h, pad_px : pad_px + w, ch_idx], out_a
        )
    return out


@lru_cache(maxsize=64)
def _lens_refract_arrays(
    w: int,
    h: int,
    y_split: int,
    k_q: int,
    qrx: int,
    qry: int,
    qn_half: int,
    pad_px: int,
    dpi_q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precomputed flat 1D channel indices and uint16 fixed-point lens factors (computed only when refracting)."""
    _outer, _dist, _im, _om, _ays, _axs, _av, spec_band, fresnel_band, _sh = _shape_bundle(
        w, h, qrx, qry, qn_half, pad_px, dpi_q
    )
    xs_b, ys_rb, xs_g, ys_g, xs_r, ys_rr, fresnel_dark = _lens_refraction_map(w, h, y_split, k_q)
    lens_h = h - y_split

    cool_mix = 0.12
    f_rim = 1.0 - 0.36 * fresnel_band[y_split:h, :]
    total_f = fresnel_dark * f_rim
    src_scale = ((1.0 - cool_mix) * total_f).astype(np.float32)
    cool_b = (255.0 * cool_mix * total_f).astype(np.float32)
    cool_g = (236.0 * cool_mix * total_f).astype(np.float32)
    cool_r = (225.0 * cool_mix * total_f).astype(np.float32)

    scale_u16 = np.clip(np.round(src_scale * 256.0), 0, 256).astype(np.uint16)[:, :, None]
    cool_u16 = np.empty((lens_h, w, 3), dtype=np.uint16)
    cool_u16[:, :, 0] = np.clip(np.round(cool_b * 256.0), 0, 65535).astype(np.uint16)
    cool_u16[:, :, 1] = np.clip(np.round(cool_g * 256.0), 0, 65535).astype(np.uint16)
    cool_u16[:, :, 2] = np.clip(np.round(cool_r * 256.0), 0, 65535).astype(np.uint16)

    y_wt = np.clip(np.linspace(0.05, 1.0, num=lens_h, dtype=np.float32), 0.0, 1.0)[:, None] ** 1.15
    spec_slice = spec_band[y_split:h, :] * y_wt * 0.78
    spec_u32 = np.empty((lens_h, w, 3), dtype=np.uint32)
    spec_u32[:, :, 0] = np.clip(spec_slice * 245.0, 0, 255).astype(np.uint32) << 8
    spec_u32[:, :, 1] = np.clip(spec_slice * 242.0, 0, 255).astype(np.uint32) << 8
    spec_u32[:, :, 2] = np.clip(spec_slice * 240.0, 0, 255).astype(np.uint32) << 8
    cool_spec_u16 = np.minimum(65535, cool_u16.astype(np.uint32) + spec_u32).astype(np.uint16)

    flat_b = ((ys_rb * w + xs_b) * 3).ravel().astype(np.int32)
    flat_g = ((ys_g * w + xs_g) * 3 + 1).ravel().astype(np.int32)
    flat_r = ((ys_rr * w + xs_r) * 3 + 2).ravel().astype(np.int32)
    return flat_b, flat_g, flat_r, scale_u16, cool_u16, cool_spec_u16


@lru_cache(maxsize=64)
def _lens_composite_factors(
    norm_state: str,
    w: int,
    h: int,
    y_split: int,
    k_q: int,
    qrx: int,
    qry: int,
    qn_half: int,
    pad_px: int,
    dpi_q: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    """Precomputed procedural glass, specular rim, and lens-only AA masks (no refraction map until needed)."""
    del norm_state, k_q
    outer, _dist, _im, outside_mask, _ays, _axs, _av, spec_band, fresnel_band, shadow_u8 = _shape_bundle(
        w, h, qrx, qry, qn_half, pad_px, dpi_q
    )
    lens_h = h - y_split
    cool_mix = 0.12
    f_rim = 1.0 - 0.36 * fresnel_band[y_split:h, :]

    nx_l = np.linspace(-1.0, 1.0, num=w, dtype=np.float32)[None, :]
    ny_l = np.linspace(0.0, 1.0, num=lens_h, dtype=np.float32)[:, None]
    r = np.sqrt(np.clip(nx_l * nx_l + 0.85 * ((ny_l * 2.0 - 1.0) ** 2), 0.0, 1.0))
    fresnel_dark = 1.0 - 0.34 * np.power(r, 1.8)
    total_f = fresnel_dark * f_rim
    src_scale = (1.0 - cool_mix) * total_f
    curve_h = np.exp(-1.6 * nx_l * nx_l) * (0.45 + 0.55 * (1.0 - ny_l))
    pb = 24.0 + 38.0 * curve_h + 18.0 * (1.0 - ny_l)
    pg = 20.0 + 30.0 * curve_h + 14.0 * (1.0 - ny_l)
    pr = 18.0 + 24.0 * curve_h + 11.0 * (1.0 - ny_l)
    proc_bgr = np.empty((lens_h, w, 3), dtype=np.uint8)
    proc_bgr[:, :, 0] = np.clip(pb * src_scale + 255.0 * cool_mix * total_f, 0, 255).astype(np.uint8)
    proc_bgr[:, :, 1] = np.clip(pg * src_scale + 236.0 * cool_mix * total_f, 0, 255).astype(np.uint8)
    proc_bgr[:, :, 2] = np.clip(pr * src_scale + 225.0 * cool_mix * total_f, 0, 255).astype(np.uint8)

    y_wt = np.clip(np.linspace(0.05, 1.0, num=lens_h, dtype=np.float32), 0.0, 1.0)[:, None] ** 1.15
    spec_slice = spec_band[y_split:h, :] * y_wt * 0.78
    spec_bgr = np.empty((lens_h, w, 3), dtype=np.uint8)
    spec_bgr[:, :, 0] = np.clip(spec_slice * 245.0, 0, 255).astype(np.uint8)
    spec_bgr[:, :, 1] = np.clip(spec_slice * 242.0, 0, 255).astype(np.uint8)
    spec_bgr[:, :, 2] = np.clip(spec_slice * 240.0, 0, 255).astype(np.uint8)
    proc_spec_bgr = np.minimum(255, proc_bgr.astype(np.uint16) + spec_bgr).astype(np.uint8)

    dpi_scale = max(1.0, dpi_q / 100.0)
    band_y0 = max(0, y_split - max(14, round(18 * dpi_scale)))
    band_out_mask = outside_mask[band_y0:h, :]
    sub_outer = outer[band_y0:h, :]
    aa_y, aa_x = np.nonzero((sub_outer > 0.002) & (sub_outer < 0.998))
    aa_v = sub_outer[aa_y, aa_x]
    if pad_px > 0 and shadow_u8 is not None:
        sh_band = shadow_u8[pad_px + band_y0 : pad_px + h, pad_px : pad_px + w]
        band_a_full = np.where(band_out_mask, sh_band, np.uint8(255))
        if aa_y.size:
            sh_aa = sh_band[aa_y, aa_x].astype(np.float32)
            band_a_full[aa_y, aa_x] = np.clip(aa_v * 255.0 + sh_aa * (1.0 - aa_v), 0, 255).astype(np.uint8)
    else:
        band_a_full = np.where(band_out_mask, np.uint8(0), np.uint8(255))
        if aa_y.size:
            band_a_full[aa_y, aa_x] = np.clip(np.round(aa_v * 255.0), 0, 255).astype(np.uint8)

    return (
        proc_bgr, proc_spec_bgr, spec_bgr,
        (band_y0, band_out_mask, aa_y, aa_x, aa_v, band_a_full),
    )


@lru_cache(maxsize=8)
def _idle_dot_mask(w: int, h: int, dpi_q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = max(1.0, dpi_q / 100.0)
    dot_r = max(2.2, 3.0 * scale)
    cx = max(dot_r + 6.0, round(20.0 * scale))
    cy = 0.5 * h
    dx = (np.arange(w, dtype=np.float32) + 0.5 - cx)[None, :]
    dy = (np.arange(h, dtype=np.float32) + 0.5 - cy)[:, None]
    dd = np.sqrt(dx * dx + dy * dy)
    d_alpha = np.clip(0.5 - (dd - dot_r) / 1.2, 0.0, 1.0)
    ys, xs = np.nonzero(d_alpha > 0.01)
    return ys, xs, d_alpha[ys, xs].astype(np.float32)


def render_frame(
    state: str,
    t: float,
    level: float,
    text: str,
    size: tuple[int, int],
    *,
    dpi_scale: float = 1.0,
    opacity: float = 0.92,
    show_text: bool = True,
    pad: int | None = None,
    backdrop: np.ndarray | None = None,
    refraction: bool = True,
    idle_dot: bool = True,
    dot_phase: float = 1.0,
    lens_reveal: float = 1.0,
    streak_reveal: float = 1.0,
    corner_n: float | None = None,
    corner_rx: float | None = None,
    corner_ry: float | None = None,
    geo_level: float | None = None,
    glow_level: float | None = None,
) -> np.ndarray:
    """Render one premultiplied uint8 BGRA frame with SDF squircle, opaque top, and refracted lens."""
    scale = max(1.0, float(dpi_scale))
    w = _q2(size[0])
    h = _q2(size[1])
    norm_state = state if state in OVERLAY_STATES else "idle"
    lvl = _clamp_level(level)
    geo_lvl = _clamp_level(lvl if geo_level is None else geo_level)
    glow_lvl = _clamp_level(lvl if glow_level is None else glow_level)
    op = max(0.05, min(1.0, float(opacity)))
    master_op = 1.0 if op >= 0.919 else max(0.05, op / 0.92)
    master_op_q = round(master_op * 100)
    pad_px = round(_SHADOW_PAD_PX * scale) if pad is None else max(0, int(pad))

    def_rx, def_ry, def_n = _CORNER_PARAMS[norm_state]
    use_rx = def_rx * scale if corner_rx is None else float(corner_rx)
    use_ry = def_ry * scale if corner_ry is None else float(corner_ry)
    use_n = def_n if corner_n is None else float(corner_n)

    qrx = max(2, int(round(use_rx / 2.0) * 2))
    qry = max(2, int(round(use_ry / 2.0) * 2))
    qn_half = max(4, min(11, int(round(use_n * 2.0))))
    dpi_q = round(scale * 100)

    # Always obtain shape bundle & static canvas from hot LRU caches
    _outer, dist, _im, _om, _ays, _axs, _av, _sb, _fb, shadow_u8 = _shape_bundle(
        w, h, qrx, qry, qn_half, pad_px, dpi_q
    )
    static_text = text if norm_state == "speaking" else ""
    base = _static_base_canvas(
        norm_state, w, h, qrx, qry, qn_half, pad_px, dpi_q, master_op_q, bool(show_text), static_text
    )
    out = base.copy()
    shape_view = out[pad_px : pad_px + h, pad_px : pad_px + w] if pad_px > 0 else out

    if norm_state == "idle":
        if idle_dot:
            dy_i, dx_i, d_vals = _idle_dot_mask(w, h, dpi_q)
            if dy_i.size:
                da = d_vals * (0.70 * max(0.35, min(1.0, dot_phase)))
                shape_view[dy_i, dx_i, 0] = np.round(shape_view[dy_i, dx_i, 0] * (1.0 - da) + 151.0 * da * master_op).astype(np.uint8)
                shape_view[dy_i, dx_i, 1] = np.round(shape_view[dy_i, dx_i, 1] * (1.0 - da) + 220.0 * da * master_op).astype(np.uint8)
                shape_view[dy_i, dx_i, 2] = np.round(shape_view[dy_i, dx_i, 2] * (1.0 - da) + 61.0 * da * master_op).astype(np.uint8)
        return out

    if norm_state == "thinking":
        phase = (float(t) / _THINKING_PERIOD_S) % 1.0
        sweep_x = -1.18 + 2.36 * phase
        nx = np.linspace(-1.0, 1.0, num=max(16, w // 2), dtype=np.float32)[None, :]
        dx = nx - sweep_x
        band_w = 0.045
        core = np.exp(-0.5 * (dx / (band_w * 0.55)) ** 2)
        halo = np.exp(-0.5 * (dx / (band_w * 1.9)) ** 2) * 0.55
        lead = np.clip(dx / 0.14, 0.0, 1.0)
        trail = np.clip(-dx / 0.14, 0.0, 1.0)
        sb = halo * (lead * 255.0 + trail * 235.0) + core * 250.0
        sg = halo * (lead * 225.0 + trail * 115.0) + core * 252.0
        sr = halo * (lead * 95.0 + trail * 185.0) + core * 255.0
        strip = _upsample_u8(np.stack((sb, sg, sr), axis=-1), w, 2)
        # Apply inside safe vertical margin (keep 2px edges black)
        y_fade = np.clip((-dist[2 : h - 2, :] - 1.5 * scale) / (6.0 * scale), 0.0, 1.0)
        shape_view[2 : h - 2, :, :3] = np.clip(
            shape_view[2 : h - 2, :, :3].astype(np.float32) + strip[:1, :, :].astype(np.float32) * (y_fade[:, :, None] * master_op),
            0,
            255,
        ).astype(np.uint8)
        return out

    # listening or speaking: update ONLY the dynamic glass lens + streak band [band_y0 : h]
    y_split = _lens_split_row(norm_state, h, lens_reveal)
    lens_h = h - y_split
    if lens_h < 2:
        return out

    k_q = 34 if norm_state == "listening" else 24
    (
        proc_bgr, proc_spec_bgr, spec_bgr,
        (band_y0, band_out_mask, aa_y, aa_x, aa_v, band_a_full),
    ) = _lens_composite_factors(norm_state, w, h, y_split, k_q, qrx, qry, qn_half, pad_px, dpi_q)

    use_backdrop = False
    bg_src: np.ndarray | None = None
    if refraction and backdrop is not None and isinstance(backdrop, np.ndarray) and backdrop.ndim == 3 and backdrop.shape[2] >= 3:
        bw, bh = backdrop.shape[1], backdrop.shape[0]
        if bh == h and bw == w:
            bg_src = np.ascontiguousarray(backdrop[y_split:h, :w, :3])
            use_backdrop = True
        elif bh >= 2 and bw >= 2:
            if bw != w or bh != lens_h:
                bg_img = Image.fromarray(backdrop[:, :, :3], mode="RGB").resize((w, lens_h), Image.Resampling.BILINEAR)
                bg_src = np.asarray(bg_img, dtype=np.uint8)
            elif backdrop.shape[2] == 3 and backdrop.flags["C_CONTIGUOUS"]:
                bg_src = backdrop
            else:
                bg_src = np.ascontiguousarray(backdrop[:, :, :3])
            use_backdrop = True

    settled_spec = lens_reveal >= 0.98
    if use_backdrop and bg_src is not None:
        flat_b, flat_g, flat_r, scale_u16, cool_u16, cool_spec_u16 = _lens_refract_arrays(
            w, h, y_split, k_q, qrx, qry, qn_half, pad_px, dpi_q
        )
        bg_flat = bg_src.ravel()
        raw_refract = np.empty((lens_h, w, 3), dtype=np.uint16)
        raw_refract[:, :, 0] = bg_flat[flat_b].reshape((lens_h, w))
        raw_refract[:, :, 1] = bg_flat[flat_g].reshape((lens_h, w))
        raw_refract[:, :, 2] = bg_flat[flat_r].reshape((lens_h, w))
        raw_refract *= scale_u16
        raw_refract += cool_spec_u16 if settled_spec else cool_u16
        raw_refract >>= 8
        if settled_spec:
            np.clip(raw_refract, 0, 255, out=raw_refract)
        elif lens_reveal > 0.05:
            raw_refract += np.round(spec_bgr * max(0.15, lens_reveal)).astype(np.uint16)
            np.clip(raw_refract, 0, 255, out=raw_refract)
        shape_view[y_split:h, :, :3] = raw_refract.astype(np.uint8)
    else:
        if settled_spec:
            shape_view[y_split:h, :, :3] = proc_spec_bgr
        elif lens_reveal > 0.05:
            shape_view[y_split:h, :, :3] = np.clip(
                proc_bgr.astype(np.uint16) + np.round(spec_bgr * max(0.15, lens_reveal)).astype(np.uint16), 0, 255
            ).astype(np.uint8)
        else:
            shape_view[y_split:h, :, :3] = proc_bgr

    # Composite caustic streak using fast contiguous NumPy u16 add
    if streak_reveal > 0.01:
        sy0, sy1, streak_rgb = _render_caustic_streak(
            w,
            h,
            y_split,
            float(t),
            lvl,
            streak_reveal,
            dpi_scale=scale,
            curved=(norm_state == "listening"),
            geo_level=geo_lvl,
            glow_level=glow_lvl,
        )
        shape_view[sy0:sy1, :, :3] = np.minimum(
            255, shape_view[sy0:sy1, :, :3].astype(np.uint16) + streak_rgb
        ).astype(np.uint8)

    # Re-enforce shape mask + AA over shadow strictly on dynamic band [band_y0:h]
    band = shape_view[band_y0:h, :]
    band[band_out_mask, :3] = 0
    if master_op >= 0.999:
        band[:, :, 3] = band_a_full
        if aa_y.size:
            ae = band[aa_y, aa_x, 3]
            av = aa_v[:, None]
            band[aa_y, aa_x, :3] = np.minimum(np.round(band[aa_y, aa_x, :3] * av).astype(np.uint8), ae[:, None])
    elif pad_px > 0 and shadow_u8 is not None:
        sh_band = shadow_u8[pad_px + band_y0 : pad_px + h, pad_px : pad_px + w]
        band_a = np.where(band_out_mask, np.round(sh_band * master_op).astype(np.uint8), round(255 * master_op))
        if aa_y.size:
            av = aa_v * master_op
            sh_aa = sh_band[aa_y, aa_x].astype(np.float32) * master_op
            out_aa = np.clip(av * 255.0 + sh_aa * (1.0 - av), 0, 255).astype(np.uint8)
            band[aa_y, aa_x, :3] = np.minimum(np.round(band[aa_y, aa_x, :3] * av[:, None]).astype(np.uint8), out_aa[:, None])
            band_a[aa_y, aa_x] = out_aa
        band[:, :, 3] = band_a
        band[~band_out_mask, :3] = np.round(band[~band_out_mask, :3] * master_op).astype(np.uint8)
    else:
        band[band_out_mask, 3] = 0
        band[~band_out_mask, 3] = round(255 * master_op)
        if aa_y.size:
            av = (aa_v * master_op)[:, None]
            band[aa_y, aa_x] = np.clip(np.round(band[aa_y, aa_x].astype(np.float32) * av), 0, 255).astype(np.uint8)
            ae = band[aa_y, aa_x, 3]
            band[aa_y, aa_x, :3] = np.minimum(band[aa_y, aa_x, :3], ae[:, None])
    return out


_CAP_APIS: tuple[Any, Any, Any] | None = None


def _get_capture_apis() -> tuple[Any, Any, Any]:
    """Lazily bind and cache Win32 capture function prototypes once per process."""
    global _CAP_APIS
    if _CAP_APIS is not None:
        return _CAP_APIS
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    dwm = ctypes.WinDLL("dwmapi")
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = wintypes.LONG
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL
    gdi32.SetViewportOrgEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    gdi32.SetViewportOrgEx.restype = wintypes.BOOL
    dwm.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    dwm.DwmGetWindowAttribute.restype = ctypes.c_long
    _CAP_APIS = (user32, gdi32, dwm)
    return _CAP_APIS


def _find_overlapping_overlay_hwnd(x: int, y: int, w: int, h: int) -> int:
    """Return a visible JarviceOverlay HWND intersecting (x, y, x+w, y+h), else 0."""
    user32, _, _ = _get_capture_apis()
    hwnd = int(user32.FindWindowW(OVERLAY_CLASS_NAME, None) or 0)
    if not hwnd or not user32.IsWindowVisible(hwnd):
        return 0
    rc = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rc)):
        return 0
    if rc.right <= x or rc.left >= x + w or rc.bottom <= y or rc.top >= y + h:
        return 0
    return hwnd


def _capture_below_overlay_hwnd(
    overlay_hwnd: int,
    x: int,
    y: int,
    cw: int,
    ch: int,
    hdc_mem: int,
    bits_ptr: int,
) -> np.ndarray | None:
    """Render visible non-cloaked windows strictly below overlay_hwnd into hdc_mem without self-capture."""
    user32, gdi32, dwm = _get_capture_apis()

    stack: list[tuple[int, int, int]] = []
    cur = int(overlay_hwnd)
    x2, y2 = x + cw, y + ch
    while len(stack) < 2:
        cur = int(user32.GetWindow(cur, 2) or 0)  # GW_HWNDNEXT
        if not cur:
            break
        if not user32.IsWindowVisible(cur) or user32.IsIconic(cur):
            continue
        cloaked = ctypes.c_int(0)
        if dwm.DwmGetWindowAttribute(cur, 14, ctypes.byref(cloaked), 4) == 0 and cloaked.value:
            continue
        rc = wintypes.RECT()
        if not user32.GetWindowRect(cur, ctypes.byref(rc)):
            continue
        if rc.right <= x or rc.left >= x2 or rc.bottom <= y or rc.top >= y2:
            continue
        exstyle = int(user32.GetWindowLongW(cur, -20))
        stack.append((cur, int(rc.left), int(rc.top)))
        # Stop once we reach a full-covering non-layered opaque window
        if (exstyle & _WS_EX_LAYERED) == 0 and rc.left <= x and rc.top <= y and rc.right >= x2 and rc.bottom >= y2:
            break

    if not stack:
        return None

    # Paint bottom-up so top-most window below overlay wins
    rendered_any = False
    for target_hwnd, rl, rt in reversed(stack):
        gdi32.SetViewportOrgEx(hdc_mem, rl - x, rt - y, None)
        if user32.PrintWindow(target_hwnd, hdc_mem, 2):  # PW_RENDERFULLCONTENT = 2
            rendered_any = True
    gdi32.SetViewportOrgEx(hdc_mem, 0, 0, None)
    if not rendered_any:
        return None

    buf = (ctypes.c_uint8 * (cw * ch * 4)).from_address(int(bits_ptr))
    bgra = np.frombuffer(buf, dtype=np.uint8).reshape((ch, cw, 4))
    return np.ascontiguousarray(bgra[:, :, :3])


def capture_screen_region(x: int, y: int, w: int, h: int) -> np.ndarray | None:
    """Capture desktop pixels under (x, y, w, h) via BitBlt(SRCCOPY) without CAPTUREBLT.

    If a visible JarviceOverlay overlaps (x, y, w, h) on DWM desktops, renders the underlying
    non-cloaked Z-order windows via clipped PrintWindow so JarviceOverlay never self-captures,
    while keeping WDA_EXCLUDEFROMCAPTURE unused so screen recordings still show the overlay.
    """
    cw = int(w)
    ch = int(h)
    if cw <= 0 or ch <= 0:
        return None
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    hdc_screen = 0
    hdc_mem = 0
    hbmp = 0
    old_bmp = 0
    try:
        hdc_screen = user32.GetDC(None)
        if not hdc_screen:
            return None
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            return None

        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = cw
        bmi.biHeight = -ch  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = _BI_RGB
        bits = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(
            hdc_mem, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0
        )
        if not hbmp or not bits.value:
            return None
        old_bmp = gdi32.SelectObject(hdc_mem, hbmp)

        ov_hwnd = _find_overlapping_overlay_hwnd(int(x), int(y), cw, ch)
        if ov_hwnd:
            return _capture_below_overlay_hwnd(ov_hwnd, int(x), int(y), cw, ch, hdc_mem, int(bits.value))

        ok = gdi32.BitBlt(hdc_mem, 0, 0, cw, ch, hdc_screen, int(x), int(y), _SRCCOPY)
        if not ok:
            return None
        buf = (ctypes.c_uint8 * (cw * ch * 4)).from_address(int(bits.value))
        bgra = np.frombuffer(buf, dtype=np.uint8).reshape((ch, cw, 4))
        return np.ascontiguousarray(bgra[:, :, :3])
    except Exception:
        return None
    finally:
        try:
            if old_bmp and hdc_mem:
                gdi32.SelectObject(hdc_mem, old_bmp)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            if hdc_screen:
                user32.ReleaseDC(None, hdc_screen)
        except Exception:
            pass


def query_user_notification_state() -> int:
    """Query Windows fullscreen/busy notification state (SHQueryUserNotificationState)."""
    try:
        shell32 = ctypes.windll.shell32
        state = ctypes.c_int(0)
        hr = shell32.SHQueryUserNotificationState(ctypes.byref(state))
        return int(state.value) if hr == 0 else 0
    except Exception:
        return 0


def should_hide_for_fullscreen(
    hide_in_fullscreen: bool,
    notification_state_fn: Callable[[], int] = query_user_notification_state,
) -> bool:
    """Return True when hide_in_fullscreen is enabled and Windows reports fullscreen/D3D/presentation mode."""
    if not hide_in_fullscreen:
        return False
    try:
        return int(notification_state_fn()) in _FULLSCREEN_HIDE_STATES
    except Exception:
        return False


def _ensure_per_monitor_dpi() -> None:
    """Enable per-monitor DPI awareness without altering an already-aware process."""
    try:
        shcore = ctypes.windll.shcore
        awareness = ctypes.c_int(0)
        hr = shcore.GetProcessDpiAwareness(0, ctypes.byref(awareness))
        if hr == 0 and awareness.value == 0:
            shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _primary_monitor_geometry() -> tuple[int, int, int, int, float]:
    """Return primary monitor (left, top, width, height, dpi_scale)."""
    class _MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    user32 = ctypes.windll.user32
    pt = wintypes.POINT(0, 0)
    hmon = user32.MonitorFromPoint(pt, _MONITOR_DEFAULTTOPRIMARY)
    mi = _MONITORINFO()
    mi.cbSize = ctypes.sizeof(_MONITORINFO)
    if hmon and user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
        rc = mi.rcMonitor
        left, top = int(rc.left), int(rc.top)
        mon_w = max(320, int(rc.right - rc.left))
        mon_h = max(240, int(rc.bottom - rc.top))
    else:
        left, top = 0, 0
        mon_w = max(320, int(user32.GetSystemMetrics(0) or 1920))
        mon_h = max(240, int(user32.GetSystemMetrics(1) or 1080))

    dpi_scale = 1.0
    try:
        if hmon:
            dpi_x = wintypes.UINT(96)
            dpi_y = wintypes.UINT(96)
            if ctypes.windll.shcore.GetDpiForMonitor(hmon, _MDT_EFFECTIVE_DPI, ctypes.byref(dpi_x), ctypes.byref(dpi_y)) == 0:
                dpi_scale = max(1.0, float(dpi_x.value) / 96.0)
    except Exception:
        pass
    return left, top, mon_w, mon_h, dpi_scale


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_byte),
        ("BlendFlags", ctypes.c_byte),
        ("SourceConstantAlpha", ctypes.c_byte),
        ("AlphaFormat", ctypes.c_byte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _Win32LayeredWindow:
    """Thin Win32 layered-window wrapper using a reusable 32bpp DIB section and UpdateLayeredWindow."""

    def __init__(self, on_timer: Callable[[int], None], on_wake: Callable[[], None]) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._configure_prototypes()

        self._on_timer = on_timer
        self._on_wake = on_wake
        # Vsync-paced animation loop state (see pump_messages / _wait_for_next_frame).
        self._frame_active: bool = False
        self._frame_interval_s: float = 1.0 / 60.0
        self._dwm_flush_misses = 0
        self._dwm_flush: Callable[[], int] | None
        try:
            dwm_flush = ctypes.WinDLL("dwmapi").DwmFlush
            dwm_flush.argtypes = []
            dwm_flush.restype = ctypes.c_long
            self._dwm_flush = dwm_flush
        except (OSError, AttributeError):
            self._dwm_flush = None
        self._user32.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT
        ]
        self._user32.PeekMessageW.restype = wintypes.BOOL
        self._user32.MsgWaitForMultipleObjects.argtypes = [
            wintypes.DWORD, ctypes.c_void_p, wintypes.BOOL, wintypes.DWORD, wintypes.DWORD
        ]
        self._user32.MsgWaitForMultipleObjects.restype = wintypes.DWORD
        self._wndproc_type = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
        )
        self._wndproc_ref = self._wndproc_type(self._wndproc)
        self._hinst = self._kernel32.GetModuleHandleW(None)
        self._class_atom = 0
        self.hwnd: int = 0
        self._visible: bool = False

        self._hdc_screen = self._user32.GetDC(None)
        self._hdc_mem = self._gdi32.CreateCompatibleDC(self._hdc_screen)
        self._hbmp: int = 0
        self._old_bmp: int = 0
        self._bits_ptr: int = 0
        self._buf_w: int = 0
        self._buf_h: int = 0

        self._register_class()
        self._create_window()

    def _configure_prototypes(self) -> None:
        self._kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        self._kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        self._user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        self._user32.UnregisterClassW.restype = wintypes.BOOL
        self._user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        self._user32.GetMessageW.restype = wintypes.BOOL
        self._user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        self._user32.TranslateMessage.restype = wintypes.BOOL
        self._user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        self._user32.DispatchMessageW.restype = ctypes.c_ssize_t
        self._user32.PostQuitMessage.argtypes = [ctypes.c_int]
        self._user32.PostQuitMessage.restype = None
        self._user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self._user32.DefWindowProcW.restype = ctypes.c_ssize_t
        self._user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self._user32.PostMessageW.restype = wintypes.BOOL
        self._user32.GetDC.argtypes = [wintypes.HWND]
        self._user32.GetDC.restype = wintypes.HDC
        self._user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        self._user32.ReleaseDC.restype = ctypes.c_int
        self._user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        self._user32.CreateWindowExW.restype = wintypes.HWND
        self._user32.DestroyWindow.argtypes = [wintypes.HWND]
        self._user32.DestroyWindow.restype = wintypes.BOOL
        self._user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        self._user32.ShowWindow.restype = wintypes.BOOL
        self._user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
        self._user32.SetTimer.restype = ctypes.c_size_t
        self._user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
        self._user32.KillTimer.restype = wintypes.BOOL
        self._user32.UpdateLayeredWindow.argtypes = [
            wintypes.HWND, wintypes.HDC, ctypes.POINTER(_POINT), ctypes.POINTER(_SIZE),
            wintypes.HDC, ctypes.POINTER(_POINT), wintypes.COLORREF,
            ctypes.POINTER(_BLENDFUNCTION), wintypes.DWORD,
        ]
        self._user32.UpdateLayeredWindow.restype = wintypes.BOOL
        self._gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        self._gdi32.CreateCompatibleDC.restype = wintypes.HDC
        self._gdi32.DeleteDC.argtypes = [wintypes.HDC]
        self._gdi32.DeleteDC.restype = wintypes.BOOL
        self._gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        self._gdi32.SelectObject.restype = wintypes.HGDIOBJ
        self._gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        self._gdi32.DeleteObject.restype = wintypes.BOOL
        self._gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC, ctypes.POINTER(_BITMAPINFOHEADER), wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
        ]
        self._gdi32.CreateDIBSection.restype = wintypes.HBITMAP

    def _register_class(self) -> None:
        class _WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.UINT),
                ("style", wintypes.UINT),
                ("lpfnWndProc", self._wndproc_type),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HICON),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
                ("hIconSm", wintypes.HICON),
            ]

        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = self._hinst
        wc.lpszClassName = OVERLAY_CLASS_NAME
        atom = self._user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            err = ctypes.get_last_error()
            if err != _ERROR_CLASS_ALREADY_EXISTS:
                raise ctypes.WinError(err)
        self._class_atom = int(atom)

    def _create_window(self) -> None:
        hwnd = self._user32.CreateWindowExW(
            _OVERLAY_EX_STYLE,
            OVERLAY_CLASS_NAME,
            "Jarvice Overlay",
            _WS_POPUP,
            0,
            0,
            200,
            76,
            None,
            None,
            self._hinst,
            None,
        )
        if not hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        self.hwnd = int(hwnd)

    def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == _WM_NCHITTEST:
            return _HTTRANSPARENT
        if msg == _WM_MOUSEACTIVATE:
            return _MA_NOACTIVATE
        if msg == _WM_TIMER:
            self._on_timer(int(wparam))
            return 0
        if msg == _WM_APP_WAKE:
            self._on_wake()
            return 0
        if msg == _WM_CLOSE:
            self._user32.DestroyWindow(hwnd)
            return 0
        if msg == _WM_DESTROY:
            self.hwnd = 0
            self._user32.PostQuitMessage(0)
            return 0
        return int(self._user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _ensure_dib(self, w: int, h: int) -> None:
        if self._hbmp and self._buf_w == w and self._buf_h == h:
            return
        if self._hbmp:
            if self._old_bmp:
                self._gdi32.SelectObject(self._hdc_mem, self._old_bmp)
                self._old_bmp = 0
            self._gdi32.DeleteObject(self._hbmp)
            self._hbmp = 0
        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = _BI_RGB
        bits = ctypes.c_void_p()
        hbmp = self._gdi32.CreateDIBSection(
            self._hdc_mem, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0
        )
        if not hbmp or not bits.value:
            raise ctypes.WinError(ctypes.get_last_error())
        self._hbmp = int(hbmp)
        self._bits_ptr = int(bits.value)
        self._old_bmp = int(self._gdi32.SelectObject(self._hdc_mem, self._hbmp) or 0)
        self._buf_w = w
        self._buf_h = h

    def push_frame(self, bgra: np.ndarray, x: int, y: int) -> None:
        if not self.hwnd:
            return
        h, w = int(bgra.shape[0]), int(bgra.shape[1])
        self._ensure_dib(w, h)
        contig = np.ascontiguousarray(bgra, dtype=np.uint8)
        ctypes.memmove(self._bits_ptr, contig.ctypes.data, contig.nbytes)
        pt_dst = _POINT(int(x), int(y))
        sz = _SIZE(w, h)
        pt_src = _POINT(0, 0)
        blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, -1, _AC_SRC_ALPHA)
        self._user32.UpdateLayeredWindow(
            self.hwnd,
            self._hdc_screen,
            ctypes.byref(pt_dst),
            ctypes.byref(sz),
            self._hdc_mem,
            ctypes.byref(pt_src),
            0,
            ctypes.byref(blend),
            _ULW_ALPHA,
        )

    def set_visible(self, visible: bool) -> None:
        if not self.hwnd or visible == self._visible:
            return
        self._user32.ShowWindow(self.hwnd, _SW_SHOWNOACTIVATE if visible else _SW_HIDE)
        self._visible = visible

    def set_timer(self, timer_id: int, interval_ms: int) -> None:
        if not self.hwnd:
            return
        if timer_id == _TIMER_ANIM_ID:
            # Animation frames are paced by pump_messages() against the display refresh (DwmFlush), not WM_TIMER:
            # WM_TIMER ticks on the ~15.6 ms system clock, so "16 ms" alternates 15.6/31.2 ms and looks choppy.
            self._frame_interval_s = max(1.0 / 240.0, int(interval_ms) / 1000.0)
            self._frame_active = True
            return
        self._user32.SetTimer(self.hwnd, timer_id, max(10, int(interval_ms)), None)

    def kill_timer(self, timer_id: int) -> None:
        if not self.hwnd:
            return
        if timer_id == _TIMER_ANIM_ID:
            self._frame_active = False
            return
        self._user32.KillTimer(self.hwnd, timer_id)

    def wake(self) -> None:
        if self.hwnd:
            self._user32.PostMessageW(self.hwnd, _WM_APP_WAKE, 0, 0)

    def close(self) -> None:
        if self.hwnd:
            self._user32.PostMessageW(self.hwnd, _WM_CLOSE, 0, 0)

    def _wait_for_next_frame(self, due: float) -> None:
        """Block until the next display refresh (DwmFlush) or, without DWM, until `due` with ~1 ms precision."""
        if self._dwm_flush is not None:
            t0 = time.perf_counter()
            try:
                ok = self._dwm_flush() == 0  # S_OK
            except Exception:
                ok = False
            if ok and time.perf_counter() - t0 > 0.002:
                return
            self._dwm_flush_misses += 1
            if self._dwm_flush_misses >= 30:  # DwmFlush returns instantly (no composition/vsync): stop using it
                self._dwm_flush = None
        remaining = due - time.perf_counter()
        if remaining > 0:
            # Wakes early for any new message (state change, close) so the loop stays responsive.
            self._user32.MsgWaitForMultipleObjects(0, None, False, max(1, int(remaining * 1000)), _QS_ALLINPUT)

    def pump_messages(self) -> None:
        msg = wintypes.MSG()
        user32 = self._user32
        next_due = 0.0
        while True:
            if not self._frame_active:
                # Idle: block until a message arrives (0% CPU).
                if user32.GetMessageW(ctypes.byref(msg), None, 0, 0) <= 0:
                    return
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
                next_due = time.perf_counter()
                continue
            # Animating: drain pending messages, render when due, then wait for the next vsync.
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
                if msg.message == _WM_QUIT:
                    return
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            if not self._frame_active or not self.hwnd:
                continue
            now = time.perf_counter()
            # With DWM vsync pacing and a target at/above ~60 fps, draw on every refresh (no drift, no skipped
            # frames). Lower targets (e.g. fps: 30) render on the first refresh after each due time.
            every_vsync = self._dwm_flush is not None and self._frame_interval_s <= 0.0185
            if every_vsync or now >= next_due - 0.004:
                self._on_timer(_TIMER_ANIM_ID)
                next_due = max(next_due + self._frame_interval_s, now + self._frame_interval_s * 0.5)
            self._wait_for_next_frame(next_due)

    def cleanup(self) -> None:
        if self.hwnd:
            try:
                self._user32.DestroyWindow(self.hwnd)
            except Exception:
                pass
            self.hwnd = 0
        if self._hbmp:
            if self._old_bmp:
                self._gdi32.SelectObject(self._hdc_mem, self._old_bmp)
                self._old_bmp = 0
            self._gdi32.DeleteObject(self._hbmp)
            self._hbmp = 0
        if self._hdc_mem:
            self._gdi32.DeleteDC(self._hdc_mem)
            self._hdc_mem = 0
        if self._hdc_screen:
            self._user32.ReleaseDC(None, self._hdc_screen)
            self._hdc_screen = 0
        try:
            self._user32.UnregisterClassW(OVERLAY_CLASS_NAME, self._hinst)
        except Exception:
            pass


class OverlayController:
    """Thread-isolated floating liquid-glass overlay driven via O(1) non-blocking calls."""

    def __init__(
        self,
        cfg: OverlayConfig | None = None,
        *,
        window_factory: Callable[..., Any] | None = None,
        render_fn: Callable[..., np.ndarray] = render_frame,
        capture_fn: Callable[[int, int, int, int], np.ndarray | None] = capture_screen_region,
        notification_state_fn: Callable[[], int] = query_user_notification_state,
        clock_fn: Callable[[], float] = time.perf_counter,  # 0.1 us; time.monotonic is 15.6 ms on Windows
        print_fn: Callable[[str], None] = print,
    ) -> None:
        self.cfg = cfg or OverlayConfig()
        self._window_factory = window_factory or _Win32LayeredWindow
        self._render_fn = render_fn
        try:
            _sig_params = inspect.signature(render_fn).parameters
            self._render_accepts_full_kwargs = (
                render_fn is render_frame
                or "geo_level" in _sig_params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values())
            )
        except (TypeError, ValueError):
            self._render_accepts_full_kwargs = render_fn is render_frame
        self._capture_fn = capture_fn
        self._notification_state_fn = notification_state_fn
        self._clock_fn = clock_fn
        self._print_fn = print_fn

        self._disabled: bool = not bool(self.cfg.enabled)
        self._raw_level: float = 0.0
        # Dual smoothed voice channels: calm geometry (breathing/curvature/wave) + livelier glow/streak
        self._smoother = LevelSmoother(attack_s=0.12, release_s=0.38, max_rate_per_s=0.05 * 60.0)
        self._geo_smoother = self._smoother
        self._glow_smoother = LevelSmoother(attack_s=0.08, release_s=0.25, max_rate_per_s=0.08 * 60.0)
        self._sm = OverlayStateMachine(idle_visible=self.cfg.idle_visible, dpi_scale=1.0, clock_fn=clock_fn)
        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._win: Any = None
        self._ready = threading.Event()
        self._stop_requested = False
        self._fullscreen_hidden = False
        self._suspended = False  # Phase 7: hidden on demand (game mode / paused / tray toggle)
        self._anim_running = False
        self._anim_interval_ms = 0
        self._dot_running = False
        self._last_tick = clock_fn()
        self._mon_left = 0
        self._mon_top = 0
        self._mon_w = 1920
        self._dpi_scale = 1.0

        self._cached_backdrop: np.ndarray | None = None
        self._prev_backdrop: np.ndarray | None = None
        self._backdrop_blend_start: float = -1e9
        self._backdrop_state: str | None = None
        self._cap_pending: bool = False
        self._last_capture_at: float = -1e9
        self._last_capture_w: int = 0
        self._capture_warned: bool = False
        self._cap_event = threading.Event()
        self._cap_thread: threading.Thread | None = None
        self._cap_req: tuple[int, int, int, int] | None = None

    @property
    def is_disabled(self) -> bool:
        return self._disabled

    def _disable(self, exc: BaseException | str) -> None:
        if self._disabled:
            return
        self._disabled = True
        self._cached_backdrop = None
        msg = f"[overlay] disabled: {exc}" if isinstance(exc, str) else f"[overlay] disabled: {type(exc).__name__}: {exc}"
        logger.warning(msg)
        self._print_fn(msg)

    def start(self) -> None:
        if self._disabled or self._thread is not None:
            return
        self._stop_requested = False
        self._ready.clear()
        self._thread = threading.Thread(target=self._run_loop, name="jarvice-overlay", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop_requested = True
        self._cached_backdrop = None
        self._cap_event.set()
        win = self._win
        if win is not None:
            try:
                win.close()
            except Exception:
                pass
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=max(0.05, float(timeout_s)))
        self._thread = None
        ct = self._cap_thread
        if ct is not None and ct.is_alive():
            ct.join(timeout=0.3)
        self._cap_thread = None

    def set_state(self, state: str) -> None:
        if self._disabled:
            return
        with self._lock:
            self._sm.set_state(state)
        win = self._win
        if win is not None:
            try:
                win.wake()
            except Exception:
                pass

    def push_level(self, level: float) -> None:
        """O(1), lock-free, allocation-free update called from MicRecorder/TTSEngine callbacks."""
        self._raw_level = _clamp_level(level)

    def show_reply(self, text: str) -> None:
        if self._disabled:
            return
        with self._lock:
            self._sm.show_reply(text)
        win = self._win
        if win is not None:
            try:
                win.wake()
            except Exception:
                pass

    def set_suspended(self, suspended: bool) -> None:
        """Hide (True) or restore (False) the overlay on demand, e.g. in game mode. Thread-safe and non-blocking."""
        self._suspended = bool(suspended)
        if self._suspended:
            self._cached_backdrop = None
        win = self._win
        if win is not None and not self._disabled:
            try:
                win.wake()  # the overlay thread re-renders: hides while suspended, shows again afterwards
            except Exception:
                pass

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    def _update_fullscreen_state(self) -> None:
        hidden_now = should_hide_for_fullscreen(self.cfg.hide_in_fullscreen, self._notification_state_fn)
        if hidden_now != self._fullscreen_hidden:
            self._fullscreen_hidden = hidden_now
            if self._win is not None:
                if hidden_now:
                    self._win.set_visible(False)
                    self._stop_anim_timer()
                    self._stop_dot_timer()
                    self._cached_backdrop = None
                else:
                    self._on_wake_event()

    def _start_anim_timer(self, *, steady: bool = False) -> None:
        if self._win is None:
            return
        # Honour overlay.fps (default 60) in every animated state; frames are vsync-paced by the window's pump.
        del steady  # kept for call-site compatibility; no hidden frame-rate cap
        target_fps = max(1, min(240, int(self.cfg.fps)))
        interval_ms = max(4, int(round(1000.0 / target_fps)))
        if not self._anim_running or self._anim_interval_ms != interval_ms:
            self._win.set_timer(_TIMER_ANIM_ID, interval_ms)
            self._anim_running = True
            self._anim_interval_ms = interval_ms

    def _stop_anim_timer(self) -> None:
        if self._anim_running and self._win is not None:
            self._win.kill_timer(_TIMER_ANIM_ID)
            self._anim_running = False
            self._anim_interval_ms = 0

    def _start_dot_timer(self) -> None:
        if not self._dot_running and self._win is not None:
            self._win.set_timer(_TIMER_DOT_ID, _DOT_BREATHE_INTERVAL_MS)
            self._dot_running = True

    def _stop_dot_timer(self) -> None:
        if self._dot_running and self._win is not None:
            self._win.kill_timer(_TIMER_DOT_ID)
            self._dot_running = False

    def _prewarm_morph_cache(self) -> None:
        """Warm SDF/shadow/refraction/base caches for primary states and breathing sizes."""
        scale = self._dpi_scale
        pad = round(_SHADOW_PAD_PX * scale)
        dpi_q = round(scale * 100)
        op = max(0.05, min(1.0, float(self.cfg.opacity)))
        master_op_q = round((1.0 if op >= 0.919 else max(0.05, op / 0.92)) * 100)
        for st in ("idle", "thinking"):
            bw, bh = _BASE_SIZES[st]
            rx, ry, n = _CORNER_PARAMS[st]
            w = _q2(bw * scale)
            h = _q2(bh * scale)
            qrx = _q2(rx * scale)
            qry = _q2(ry * scale)
            qn = max(4, min(11, int(round(n * 2.0))))
            _static_base_canvas(st, w, h, qrx, qry, qn, pad, dpi_q, master_op_q, bool(self.cfg.show_text), "")

        bw, bh = _BASE_SIZES["listening"]
        rx, ry, n = _CORNER_PARAMS["listening"]
        qrx = _q2(rx * scale)
        qry = _q2(ry * scale)
        qn = max(4, min(11, int(round(n * 2.0))))
        # Breathing is continuous (+-3%, 2 px steps). Warm EVERY size it can reach, including the refraction maps, so a
        # voice-reactive breath never hits an unbuilt size mid-animation (each miss used to cost a dropped frame).
        seen: set[tuple[int, int]] = set()
        for i in range(81):
            breath = 1.0 + 0.03 * (-1.0 + i / 40.0)
            w = _q2(bw * scale * breath)
            h = _q2(bh * scale * breath)
            if (w, h) in seen:
                continue
            seen.add((w, h))
            _static_base_canvas("listening", w, h, qrx, qry, qn, pad, dpi_q, master_op_q, False, "")
            ys_l = _lens_split_row("listening", h, 1.0)
            _lens_composite_factors("listening", w, h, ys_l, 34, qrx, qry, qn, pad, dpi_q)
            _lens_refract_arrays(w, h, ys_l, 34, qrx, qry, qn, pad, dpi_q)

    def _handle_capture_result(self, cap: np.ndarray | None) -> None:
        self._cap_pending = False
        if cap is None or not isinstance(cap, np.ndarray) or cap.size == 0:
            if not self._capture_warned:
                self._capture_warned = True
                msg = "[overlay] backdrop capture unavailable, using procedural glass."
                logger.info(msg)
                self._print_fn(msg)
            with self._cap_lock:
                self._cached_backdrop = None
                self._prev_backdrop = None
                self._backdrop_blend_start = -1e9
        else:
            now_ts = self._clock_fn()
            with self._cap_lock:
                if self._cached_backdrop is not None:
                    self._prev_backdrop = self._cached_backdrop
                    self._backdrop_blend_start = now_ts
                else:
                    self._prev_backdrop = None
                    self._backdrop_blend_start = -1e9
                self._cached_backdrop = cap

    def _cap_worker_loop(self) -> None:
        while not self._stop_requested and not self._disabled:
            signalled = self._cap_event.wait(timeout=0.5)
            self._cap_event.clear()
            if self._stop_requested or self._disabled:
                break
            # Only capture when a request was actually posted. Before, the 0.5 s wait timeout re-captured the stale
            # request every ~0.5 s, and each PrintWindow stall cost a dropped frame (visible as stutter).
            req = self._cap_req if signalled else None
            self._cap_req = None
            if req is None:
                continue
            cx, cy, cw, ch = req
            try:
                cap = self._capture_fn(cx, cy, cw, ch)
            except Exception:
                cap = None
            if not self._stop_requested and not self._disabled:
                self._handle_capture_result(cap)

    def _obtain_lens_backdrop(
        self,
        snap: OverlaySnapshot,
        win_x: int,
        win_y: int,
        pad: int,
        now: float,
    ) -> np.ndarray | None:
        if not getattr(self.cfg, "refraction", True):
            with self._cap_lock:
                self._cached_backdrop = None
                self._prev_backdrop = None
                self._backdrop_blend_start = -1e9
            return None
        if snap.state not in {"listening", "speaking"}:
            with self._cap_lock:
                self._cached_backdrop = None
                self._prev_backdrop = None
                self._backdrop_blend_start = -1e9
            self._backdrop_state = None
            return None

        sw, sh = snap.size
        # PrintWindow(PW_RENDERFULLCONTENT) stalls DWM composition for ~1-2 refreshes per capture. To keep that out
        # of the visible animation: capture ONCE per state, for the shape's FINAL size, right when the state
        # changes (the shape is still a small pill then), never re-request while a capture is in flight, and only
        # refresh every _BACKDROP_REFRESH_S or on a large (>25%) width change. Small size differences (breathing)
        # are handled by the renderer's resize of the captured image.
        if snap.lens_reveal < 0.98:
            if self._backdrop_state != snap.state and not self._cap_pending:
                tw, th = self._target_shape_size(snap.state, sw, sh)
                t_split = _lens_split_row(snap.state, th, 1.0)
                if th - t_split >= 2:
                    self._request_capture(win_x + pad + (sw - tw) // 2, win_y + pad + t_split, tw, th - t_split, now)
                    self._backdrop_state = snap.state
            return None  # procedural glass while the lens is still opening

        y_split = _lens_split_row(snap.state, sh, snap.lens_reveal)
        lens_h = sh - y_split
        if lens_h < 2:
            return None

        if not self._cap_pending and (
            self._cached_backdrop is None
            or self._backdrop_state != snap.state
            or abs(sw - self._last_capture_w) > max(16, int(0.25 * max(1, self._last_capture_w)))
            or (now - self._last_capture_at) >= _BACKDROP_REFRESH_S
        ):
            self._request_capture(win_x + pad, win_y + pad + y_split, sw, lens_h, now)
            self._backdrop_state = snap.state

        with self._cap_lock:
            cur = self._cached_backdrop
            prev = self._prev_backdrop
            blend_start = self._backdrop_blend_start
        if cur is None:
            return None
        if prev is None:
            return cur
        elapsed = max(0.0, now - blend_start)
        if elapsed >= _BACKDROP_CROSSFADE_S:
            with self._cap_lock:
                if self._cached_backdrop is cur:
                    self._prev_backdrop = None
            return cur
        # Crossfade smoothly from previous to new backdrop over ~180 ms without popping
        alpha = max(0.08, min(1.0, elapsed / _BACKDROP_CROSSFADE_S))
        if prev.shape[:2] != cur.shape[:2]:
            prev_use = np.asarray(
                Image.fromarray(prev[:, :, :3], mode="RGB").resize(
                    (cur.shape[1], cur.shape[0]), Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
        else:
            prev_use = prev[:, :, :3]
        w_new = round(alpha * 256.0)
        w_old = 256 - w_new
        return ((prev_use.astype(np.uint16) * w_old + cur[:, :, :3].astype(np.uint16) * w_new) >> 8).astype(
            np.uint8
        )

    def _target_shape_size(self, state: str, sw: int, sh: int) -> tuple[int, int]:
        """Final (settled) shape size for `state`, falling back to the current size."""
        try:
            with self._lock:
                tw, th = self._sm._target_geometry(state)[:2]
            return _q2(tw), _q2(th)
        except Exception:
            return sw, sh

    def _request_capture(self, cap_x: int, cap_y: int, cw: int, ch: int, now: float) -> None:
        self._last_capture_at = now
        self._last_capture_w = cw
        if self._capture_fn is capture_screen_region:
            self._cap_pending = True
            self._cap_req = (cap_x, cap_y, cw, ch)
            if self._cap_thread is None:
                self._cap_thread = threading.Thread(target=self._cap_worker_loop, name="jarvice-overlay-cap", daemon=True)
                self._cap_thread.start()
            self._cap_event.set()
        else:
            try:
                cap = self._capture_fn(cap_x, cap_y, cw, ch)
            except Exception:
                cap = None
            self._handle_capture_result(cap)

    def _render_and_push(self) -> None:
        win = self._win
        if win is None or self._disabled or self._stop_requested:
            return
        now = self._clock_fn()
        dt = max(0.0, min(0.1, now - self._last_tick))
        self._last_tick = now

        geo_level = self._geo_smoother.update(self._raw_level, dt)
        glow_level = self._glow_smoother.update(self._raw_level, dt)
        with self._lock:
            self._sm.set_voice_level(geo_level)
            snap = self._sm.snapshot(now=now)
            should_tick = self._sm.should_tick(now=now)

        if self._fullscreen_hidden or self._suspended or not snap.visible:
            win.set_visible(False)
            with self._lock:
                self._sm.mark_idle_rendered()
            self._stop_anim_timer()
            self._stop_dot_timer()
            with self._cap_lock:
                self._cached_backdrop = None
                self._prev_backdrop = None
                self._backdrop_blend_start = -1e9
            return

        pad = round(_SHADOW_PAD_PX * self._dpi_scale)
        sw, sh = snap.size
        cw = sw + 2 * pad
        ch = sh + 2 * pad
        # Anchor shape top edge at constant mon_top + 12 px (DPI-scaled) by offsetting window_y by -pad
        win_x = self._mon_left + (self._mon_w - cw) // 2
        win_y = self._mon_top + max(4, round(_TOP_MARGIN_PX * self._dpi_scale)) - pad

        backdrop = self._obtain_lens_backdrop(snap, win_x, win_y, pad, now)
        dot_phase = 1.0
        if snap.state == "idle" and getattr(self.cfg, "idle_dot_breathe", False):
            dot_phase = 0.68 + 0.32 * math.sin(snap.t * 2.2)

        active_geo = geo_level if snap.state in {"listening", "speaking"} else 0.0
        active_glow = glow_level if snap.state in {"listening", "speaking"} else 0.0
        if self._render_accepts_full_kwargs:
            show_card_text = bool(self.cfg.show_text) and (snap.state != "speaking" or snap.streak_reveal >= 0.65)
            bgra = self._render_fn(
                snap.state,
                snap.t,
                active_geo,
                snap.reply_text,
                snap.size,
                dpi_scale=self._dpi_scale,
                opacity=self.cfg.opacity,
                show_text=show_card_text,
                pad=pad,
                backdrop=backdrop,
                refraction=bool(getattr(self.cfg, "refraction", True) and snap.lens_reveal >= 0.98),
                idle_dot=getattr(self.cfg, "idle_dot", True),
                dot_phase=dot_phase,
                lens_reveal=snap.lens_reveal,
                streak_reveal=snap.streak_reveal,
                corner_n=snap.corner_n,
                corner_rx=snap.corner_rx,
                corner_ry=snap.corner_ry,
                geo_level=active_geo,
                glow_level=active_glow,
            )
        else:
            bgra = self._render_fn(
                snap.state,
                snap.t,
                active_geo,
                snap.reply_text,
                snap.size,
                dpi_scale=self._dpi_scale,
                opacity=self.cfg.opacity,
                show_text=self.cfg.show_text,
            )

        win.push_frame(bgra, win_x, win_y)
        win.set_visible(True)

        if snap.state == "idle":
            with self._lock:
                self._sm.mark_idle_rendered(now=now)
                still_ticking = self._sm.should_tick(now=now)
            if not still_ticking:
                self._stop_anim_timer()
                if getattr(self.cfg, "idle_dot", True) and getattr(self.cfg, "idle_dot_breathe", False) and self.cfg.idle_visible:
                    self._start_dot_timer()
                else:
                    self._stop_dot_timer()
            else:
                self._stop_dot_timer()
                self._start_anim_timer(steady=False)
        else:
            self._stop_dot_timer()
            is_steady = snap.state == "thinking" or snap.lens_reveal >= 0.98
            self._start_anim_timer(steady=is_steady)

    def _on_timer_event(self, timer_id: int) -> None:
        try:
            if timer_id == _TIMER_FS_ID:
                self._update_fullscreen_state()
            elif timer_id in (_TIMER_ANIM_ID, _TIMER_DOT_ID):
                self._render_and_push()
        except Exception as exc:
            self._disable(exc)
            if self._win is not None:
                try:
                    self._win.close()
                except Exception:
                    pass

    def _on_wake_event(self) -> None:
        try:
            self._last_tick = self._clock_fn()
            if not self._fullscreen_hidden and not self._suspended:
                self._start_anim_timer()
            self._render_and_push()
        except Exception as exc:
            self._disable(exc)
            if self._win is not None:
                try:
                    self._win.close()
                except Exception:
                    pass

    def _run_loop(self) -> None:
        win: Any = None
        try:
            _ensure_per_monitor_dpi()
            left, top, mon_w, _mon_h, dpi_scale = _primary_monitor_geometry()
            self._mon_left, self._mon_top, self._mon_w, self._dpi_scale = left, top, mon_w, dpi_scale
            with self._lock:
                self._sm.set_dpi_scale(dpi_scale)
            self._prewarm_morph_cache()

            win = self._window_factory(self._on_timer_event, self._on_wake_event)
            self._win = win
            self._last_tick = self._clock_fn()
            self._fullscreen_hidden = should_hide_for_fullscreen(
                self.cfg.hide_in_fullscreen, self._notification_state_fn
            )
            if self.cfg.hide_in_fullscreen:
                win.set_timer(_TIMER_FS_ID, 2000)
            self._render_and_push()
        except Exception as exc:
            self._disable(exc)
            self._ready.set()
            if win is not None:
                try:
                    win.cleanup()
                except Exception:
                    pass
            self._win = None
            return

        self._ready.set()
        try:
            win.pump_messages()
        except Exception as exc:
            self._disable(exc)
        finally:
            try:
                win.cleanup()
            except Exception:
                pass
            self._win = None
