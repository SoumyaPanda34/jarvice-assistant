"""Tests for Phase 6 liquid-glass island overlay (mocks for unit tests + Win32 capture-safety check)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import time

import numpy as np
import pytest
import yaml

from jarvice.audio.capture import CaptureResult
from jarvice.audio.stt import STTResult
from jarvice.audio.tts import TTSResult
from jarvice.brain.context import ConversationContext
from jarvice.brain.intents import IntentRouter
from jarvice.brain.registry import ToolRegistry, ToolResult, ToolSpec
from jarvice.brain.session import run_voice_session
from jarvice.config import JarviceConfig, OverlayConfig, load_config
from jarvice.main import (
    build_voice_callbacks,
    create_overlay,
    main as cli_main,
    parse_args,
    run_overlay_demo,
    run_wake_turn,
)
from jarvice.paths import resolve_paths
from jarvice.ui.overlay import (
    OVERLAY_STATES,
    LevelSmoother,
    NullOverlay,
    OverlayController,
    OverlayStateMachine,
    _Win32LayeredWindow,
    _lens_composite_factors,
    _lens_refraction_map,
    _lens_split_row,
    _render_text_layer,
    _shape_bundle,
    _static_base_canvas,
    capture_screen_region,
    card_size_for_text,
    format_overlay_text,
    render_frame,
    should_hide_for_fullscreen,
)


ROOT = Path(__file__).resolve().parent.parent
KOLKATA_SENTENCE = "Kolkata's Victoria Memorial is a great first stop. Then visit Howrah Bridge."


class _FakeWindow:
    """Thread-safe fake Win32 window avoiding all ctypes/HWND calls in pytest."""

    def __init__(self, on_timer, on_wake, *, fail_push: Exception | None = None) -> None:
        self.on_timer = on_timer
        self.on_wake = on_wake
        self.fail_push = fail_push
        self.frames: list[tuple[tuple[int, ...], int, int]] = []
        self.last_bgra: np.ndarray | None = None
        self.visible_history: list[bool] = []
        self.timers: dict[int, int] = {}
        self.killed_timers: list[int] = []
        self.cleaned_up = False
        self.closed = False
        self._wake_pending = False
        self._stop = False

    def set_timer(self, timer_id: int, interval_ms: int) -> None:
        self.timers[timer_id] = interval_ms

    def kill_timer(self, timer_id: int) -> None:
        self.timers.pop(timer_id, None)
        self.killed_timers.append(timer_id)

    def push_frame(self, bgra: np.ndarray, x: int, y: int) -> None:
        if self.fail_push is not None:
            raise self.fail_push
        self.last_bgra = bgra.copy()
        self.frames.append((tuple(bgra.shape), int(x), int(y)))

    def set_visible(self, visible: bool) -> None:
        self.visible_history.append(bool(visible))

    def wake(self) -> None:
        self._wake_pending = True

    def close(self) -> None:
        self.closed = True
        self._stop = True

    def pump_messages(self) -> None:
        while not self._stop:
            if self._wake_pending:
                self._wake_pending = False
                self.on_wake()
            time.sleep(0.005)

    def cleanup(self) -> None:
        self.cleaned_up = True


def _make_fake_router() -> IntentRouter:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="get_time",
            description="Get current time",
            handler=lambda **_: ToolResult(reply="It is 10:00 AM."),
        )
    )
    return IntentRouter(registry=reg, context=ConversationContext(), user_title="boss")


def test_render_frame_shapes_and_premultiplied_alpha() -> None:
    sizes = {"idle": (160, 36), "listening": (200, 170), "thinking": (176, 44), "speaking": (440, 96)}
    for state in OVERLAY_STATES:
        w, h = sizes[state]
        text = "It is 10:00 AM, boss. All systems nominal." if state == "speaking" else ""
        # Padded render_frame adds 20 px ambient shadow padding on each side
        frame = render_frame(state, 0.35, 0.55, text, (w, h), dpi_scale=1.0, opacity=0.92, show_text=True)
        assert frame.shape == (h + 40, w + 40, 4)
        assert frame.dtype == np.uint8
        a = frame[:, :, 3]
        assert np.all(frame[:, :, 0] <= a)
        assert np.all(frame[:, :, 1] <= a)
        assert np.all(frame[:, :, 2] <= a)
        # Unpadded check verifies transparent rounded corners
        unpadded = render_frame(state, 0.35, 0.55, text, (w, h), dpi_scale=1.0, opacity=0.92, show_text=True, pad=0)
        assert unpadded.shape == (h, w, 4)
        au = unpadded[:, :, 3]
        assert np.all(unpadded[:, :, 0] <= au)
        assert au[0, 0] == 0 and au[0, w - 1] == 0 and au[h - 1, 0] == 0 and au[h - 1, w - 1] == 0
        assert int(au[h // 2, w // 2]) == 255

    # Audio level modulates listening streak/lens and speaking lip
    low = render_frame("listening", 0.5, 0.05, "", (200, 170), pad=0)
    high = render_frame("listening", 0.5, 0.95, "", (200, 170), pad=0)
    assert not np.array_equal(low, high)

    sp_notext = render_frame("speaking", 0.2, 0.4, "Hello boss", (440, 96), show_text=False, pad=0)
    sp_text = render_frame("speaking", 0.2, 0.4, "Hello boss", (440, 96), show_text=True, pad=0)
    assert not np.array_equal(sp_notext, sp_text)


def test_opaque_zones_alpha_255() -> None:
    # Idle pill interior (excluding 2 px AA band)
    idle = render_frame("idle", 0.0, 0.0, "", (160, 36), pad=0)
    assert np.all(idle[6:30, 22:138, 3] == 255)

    # Listening dome opaque top zone (~55% = rows 0..93 -> check safe interior away from squircle corner)
    dome = render_frame("listening", 0.3, 0.6, "", (200, 170), pad=0)
    assert np.all(dome[14:84, 34:166, 3] == 255)
    # Lens interior also has full composited alpha 255
    assert np.all(dome[100:154, 34:166, 3] == 255)

    # Reply card opaque text zone
    cw, ch = card_size_for_text(KOLKATA_SENTENCE, dpi_scale=1.0, show_text=True)
    card = render_frame("speaking", 0.4, 0.5, KOLKATA_SENTENCE, (cw, ch), pad=0)
    y_split = _lens_split_row("speaking", ch, 1.0)
    assert np.all(card[8 : y_split - 4, 24 : cw - 24, 3] == 255)


def test_no_outline_and_no_ghost_pill() -> None:
    dome = render_frame("listening", 0.5, 0.3, "", (200, 170), pad=0)
    outer, dist, *_ = _shape_bundle(200, 170, 100, 84, 9, 0, 100)
    # Outside dome mask must be strictly transparent (no ghost idle-pill outline)
    outside = outer <= 0.002
    assert np.all(dome[outside] == 0)

    # Top edge band (2-3 px inside top curve) matches dark interior black (no bright grey stroke)
    top_edge_band = (dist >= -3.0) & (dist <= -1.2)
    top_ys, top_xs = np.nonzero(top_edge_band[:40, :])
    assert top_ys.size > 0
    edge_rgb = dome[top_ys, top_xs, :3]
    assert int(edge_rgb.max()) <= 18


def test_squircle_dome_geometry_and_analytic_sdf() -> None:
    w, h = 200, 170
    ratio = w / h
    assert 1.1 <= ratio <= 1.3

    dome = render_frame("listening", 0.2, 0.2, "", (w, h), pad=0)
    hx, hy = 0.5 * w, 0.5 * h
    n = 4.4
    # Compare analytic superellipse points strictly inside vs strictly outside
    # Inside point at ~85% along diagonal corner: (0.75^4.4 + 0.75^4.4)^(1/4.4) = 0.878 < 1
    ix, iy = int(hx + 0.75 * hx), int(hy - 0.75 * hy)
    assert dome[iy, ix, 3] == 255
    # Outside corner point: (0.94^4.4 + 0.94^4.4)^(1/4.4) = 1.100 > 1
    ox, oy = int(hx + 0.94 * hx), int(hy - 0.94 * hy)
    assert dome[oy, ox, 3] == 0
    # Verify superellipse fullness vs a plain ellipse at (0.75, 0.75): 0.75^2 + 0.75^2 = 1.125 > 1 (circle would be 0!)
    assert (0.75 ** 2 + 0.75 ** 2) > 1.0 and dome[iy, ix, 3] == 255


def test_top_anchor_constant_across_states_and_morph() -> None:
    now = [100.0]
    created: list[_FakeWindow] = []
    ctrl = OverlayController(
        OverlayConfig(enabled=True, idle_visible=True, refraction=False),
        window_factory=lambda ot, ow: (w := _FakeWindow(ot, ow), created.append(w))[0],
        notification_state_fn=lambda: 5,
        clock_fn=lambda: now[0],
        print_fn=lambda *_: None,
    )
    ctrl.start()
    try:
        win = created[0]
        pad = round(20 * ctrl._dpi_scale)
        expected_shape_top = ctrl._mon_top + max(4, round(12 * ctrl._dpi_scale))

        for target_state, msg in (
            ("listening", None),
            ("thinking", None),
            ("speaking", KOLKATA_SENTENCE),
            ("idle", None),
        ):
            ctrl.set_state(target_state)
            if msg:
                ctrl.show_reply(msg)
            # Sample intermediate morph steps and settled step
            for step_dt in (0.04, 0.08, 0.12, 0.16):
                now[0] += step_dt
                ctrl._render_and_push()

        assert len(win.frames) >= 10
        for _shape, _wx, wy in win.frames:
            assert (wy + pad) == expected_shape_top
    finally:
        ctrl.stop(timeout_s=1.0)


def test_refraction_displacement_magnification_and_fallback() -> None:
    w, h = 200, 170
    y_split = _lens_split_row("listening", h, 1.0)

    # Synthetic vertical stripes (period = 8 px: 4 px bright cyan/white, 4 px dark navy)
    stripes = np.zeros((h, w, 3), dtype=np.uint8)
    for x in range(w):
        if (x % 8) < 4:
            stripes[:, x] = (220, 210, 200)
        else:
            stripes[:, x] = (20, 25, 30)

    frame_ref = render_frame("listening", 0.3, 0.0, "", (w, h), pad=0, backdrop=stripes, refraction=True)
    # Check displacement map center magnification: spacing near center row of lens exceeds 8 px
    center_y = y_split + (h - y_split) // 2
    row_g = frame_ref[center_y, 70:130, 1].astype(np.float32)
    # Count bright->dark transitions across 60 center px: unmagnified 60/8 = 7.5 transitions; magnified (< 7)
    high = row_g > (row_g.mean())
    transitions = int(np.sum(high[1:] != high[:-1]))
    unmag_transitions = int(np.sum((stripes[center_y, 70:130, 1] > 100)[1:] != (stripes[center_y, 70:130, 1] > 100)[:-1]))
    assert transitions < unmag_transitions

    # Verify lens pixels outside streak follow the displacement map lookup exactly
    xs_b, ys_rb, xs_g, ys_g, xs_r, ys_rr, _fresnel = _lens_refraction_map(w, h, y_split, 34)
    bg_slice = stripes[y_split:h, :w, :3]
    sampled_g = bg_slice[ys_g, xs_g, 1]
    # Pick lens region well below streak (rows +26..+36 from y_split, center cols 60..140)
    sub_y0, sub_y1 = 26, 36
    corr = np.corrcoef(
        frame_ref[y_split + sub_y0 : y_split + sub_y1, 60:140, 1].ravel().astype(np.float32),
        sampled_g[sub_y0:sub_y1, 60:140].ravel().astype(np.float32),
    )[0, 1]
    assert corr > 0.96

    # refraction=False uses procedural lens even if backdrop is given
    proc_only = render_frame("listening", 0.3, 0.0, "", (w, h), pad=0, backdrop=stripes, refraction=False)
    proc_none = render_frame("listening", 0.3, 0.0, "", (w, h), pad=0, backdrop=None, refraction=True)
    assert np.array_equal(proc_only, proc_none)

    # Controller logs fallback message once when capture returns None
    now = [50.0]
    logs: list[str] = []
    ctrl = OverlayController(
        OverlayConfig(enabled=True, refraction=True),
        window_factory=lambda ot, ow: _FakeWindow(ot, ow),
        capture_fn=lambda x, y, cw, ch: None,
        notification_state_fn=lambda: 5,
        clock_fn=lambda: now[0],
        print_fn=logs.append,
    )
    ctrl.start()
    try:
        ctrl.set_state("listening")
        now[0] += 0.35  # settled open lens triggers backdrop capture
        ctrl._render_and_push()
        now[0] += 0.05
        ctrl._render_and_push()
    finally:
        ctrl.stop(timeout_s=1.0)
    warn_msgs = [ln for ln in logs if "backdrop capture unavailable" in ln]
    assert len(warn_msgs) == 1


def test_caustic_streak_properties() -> None:
    w, h = 200, 170
    y_split = _lens_split_row("listening", h, 1.0)
    quiet = render_frame("listening", 0.4, 0.0, "", (w, h), pad=0, refraction=False)
    loud = render_frame("listening", 0.4, 1.0, "", (w, h), pad=0, refraction=False)

    # Boundary band is significantly brighter than interior black top
    band_q = quiet[y_split - 8 : y_split + 8, 40:160, :3].astype(np.float32)
    band_l = loud[y_split - 8 : y_split + 8, 40:160, :3].astype(np.float32)
    top_black = quiet[10:26, 60:140, :3].astype(np.float32)
    assert band_q.max() > 180.0
    assert band_q.mean() > top_black.mean() + 30.0
    # Loud voice is brighter and thicker than quiet voice
    assert band_l.sum() > band_q.sum() * 1.15

    # Chromatic split: warm (R > B) on left third, cool (B > R) on right third in bloom around split
    left_bloom = loud[y_split - 10 : y_split + 10, 20:55, :3].astype(np.float32)
    right_bloom = loud[y_split - 10 : y_split + 10, 145:180, :3].astype(np.float32)
    assert left_bloom[:, :, 2].mean() > left_bloom[:, :, 0].mean() + 15.0
    assert right_bloom[:, :, 0].mean() > right_bloom[:, :, 2].mean() + 15.0


def test_reply_card_kolkata_ellipsis_alpha_and_show_text_false() -> None:
    cw, ch = card_size_for_text(KOLKATA_SENTENCE, dpi_scale=1.0, show_text=True)
    assert 440 <= cw <= 520
    assert 96 <= ch <= 132

    lines = format_overlay_text(KOLKATA_SENTENCE, cw - 52, max_lines=3)
    assert 1 <= len(lines) <= 3
    joined = " ".join(lines)
    assert "Victoria Memorial" in joined
    assert "Howrah Bridge" in joined
    assert "..." not in joined

    # 400 characters truncates cleanly with ellipsis within <= 3 lines
    long_text = " ".join(["Jarvice renders crisp text cleanly on the card."] * 10)
    assert len(long_text) > 400
    lw, lh = card_size_for_text(long_text, dpi_scale=1.0, show_text=True)
    wrapped = format_overlay_text(long_text, lw - 52, max_lines=3)
    assert len(wrapped) == 3
    assert wrapped[-1].endswith("...")

    # Text-zone alpha == 255 and show_text=False renders no text glyphs
    card_text = render_frame("speaking", 0.3, 0.3, KOLKATA_SENTENCE, (cw, ch), show_text=True, pad=0)
    card_notext = render_frame("speaking", 0.3, 0.3, KOLKATA_SENTENCE, (cw, ch), show_text=False, pad=0)
    y_split = _lens_split_row("speaking", ch, 1.0)
    assert np.all(card_text[6 : y_split - 4, 24 : cw - 24, 3] == 255)
    assert np.any(card_text[:y_split, :, :3] > 200)
    assert int(card_notext[6 : y_split - 16, 24 : cw - 24, :3].max()) < 40


def test_spring_overshoot_settle_and_ordered_entry() -> None:
    now = [10.0]
    sm = OverlayStateMachine(idle_visible=True, dpi_scale=1.0, clock_fn=lambda: now[0])
    sm.set_state("listening")

    # Early (40 ms): black top expanding first, lens still closed (lens_reveal == 0.0)
    now[0] += 0.04
    s_early = sm.snapshot()
    assert s_early.size[0] > 160 or s_early.size[1] > 36
    assert s_early.lens_reveal == 0.0

    # Sample full transition through 380 ms to verify <= 5% overshoot and settled <= 380 ms
    heights: list[int] = [s_early.size[1]]
    widths: list[int] = [s_early.size[0]]
    seen_opening = False
    for _ in range(34):
        now[0] += 0.01
        snap = sm.snapshot()
        widths.append(snap.size[0])
        heights.append(snap.size[1])
        if 0.05 < snap.lens_reveal < 0.95:
            seen_opening = True
    assert seen_opening is True
    assert max(widths) <= 200 * 1.05 + 2
    assert max(heights) <= 170 * 1.05 + 2

    # At 380 ms settled
    assert sm.should_tick() is True  # listening still animates streak
    now[0] = 10.38
    settled = sm.snapshot()
    assert abs(settled.size[0] - 200) <= 6  # allowing <=3% subtle breath when settled
    assert settled.lens_reveal == 1.0
    assert settled.streak_reveal == 1.0

    # Exit reverse ordering: returning to idle drops streak/lens first
    sm.set_state("idle")
    now[0] += 0.14
    exit_mid = sm.snapshot()
    assert exit_mid.streak_reveal < 0.2
    now[0] += 0.25
    sm.snapshot()
    sm.mark_idle_rendered()
    assert sm.should_tick() is False


def test_caches_reuse_masks_and_text() -> None:
    _shape_bundle.cache_clear()
    _lens_refraction_map.cache_clear()
    _lens_composite_factors.cache_clear()
    _static_base_canvas.cache_clear()
    _render_text_layer.cache_clear()

    cw, ch = card_size_for_text(KOLKATA_SENTENCE, dpi_scale=1.0, show_text=True)
    render_frame("speaking", 0.1, 0.2, KOLKATA_SENTENCE, (cw, ch), pad=20)
    assert _render_text_layer.cache_info().misses == 1
    h1_shape = _shape_bundle.cache_info().hits
    h1_lens = _lens_composite_factors.cache_info().hits
    h1_base = _static_base_canvas.cache_info().hits

    render_frame("speaking", 0.4, 0.7, KOLKATA_SENTENCE, (cw, ch), pad=20)
    assert _shape_bundle.cache_info().hits > h1_shape
    assert _lens_composite_factors.cache_info().hits == h1_lens + 1
    assert _static_base_canvas.cache_info().hits == h1_base + 1
    assert _render_text_layer.cache_info().misses == 1  # text rasterized only once


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 desktop capture test requires Windows")
def test_capture_screen_region_no_self_capture() -> None:
    win: _Win32LayeredWindow | None = None
    try:
        win = _Win32LayeredWindow(lambda *_: None, lambda: None)
    except Exception as exc:
        pytest.skip(f"No Win32 desktop session available: {exc}")
    try:
        # Solid unmistakable BGR(17, 233, 211) painted onto the layered window at (40, 40)
        test_bgr = (17, 233, 211)
        patch = np.zeros((48, 80, 4), dtype=np.uint8)
        patch[:, :, 0] = test_bgr[0]
        patch[:, :, 1] = test_bgr[1]
        patch[:, :, 2] = test_bgr[2]
        patch[:, :, 3] = 255
        win.push_frame(patch, 40, 40)
        win.set_visible(True)
        time.sleep(0.05)

        cap = capture_screen_region(40, 40, 80, 48)
        if cap is None:
            pytest.skip("Screen capture unavailable in current session")
        matches = np.all(np.abs(cap.astype(np.int16) - np.array(test_bgr, dtype=np.int16)) <= 4, axis=-1)
        assert not np.any(matches), "Layered JarviceOverlay window leaked into BitBlt capture!"
    finally:
        if win is not None:
            win.cleanup()


def test_level_smoother_clamping_and_attack_release() -> None:
    sm = LevelSmoother(attack_s=0.04, release_s=0.25)
    for bad in (float("nan"), float("inf"), float("-inf"), -5.0, True, "bad"):
        val = sm.update(bad, 0.02)  # type: ignore[arg-type]
        assert 0.0 <= val <= 1.0 and math.isfinite(val)

    sm.reset()
    v_attack = sm.update(9.9, 0.04)
    assert 0.55 <= v_attack <= 0.70

    sm.value = 1.0
    v_release = sm.update(0.0, 0.04)
    assert v_release > 0.80
    assert (1.0 - v_release) < v_attack


def test_state_machine_morph_idle_timer_stop_and_late_reply() -> None:
    now = [10.0]
    sm = OverlayStateMachine(idle_visible=True, dpi_scale=1.5, clock_fn=lambda: now[0])

    snap0 = sm.snapshot()
    assert snap0.state == "idle"
    assert snap0.size == (240, 54)  # 160x36 * 1.5
    assert snap0.visible is True
    assert sm.should_tick() is True
    sm.mark_idle_rendered()
    assert sm.should_tick() is False

    sm.set_state("listening")
    now[0] += 0.12
    mid = sm.snapshot()
    assert mid.state == "listening"
    assert 240 < mid.size[0] <= 310
    assert 54 < mid.size[1] <= 260
    now[0] += 0.30
    end_listen = sm.snapshot()
    assert 290 <= end_listen.size[0] <= 310
    assert 246 <= end_listen.size[1] <= 264

    sm.set_state("speaking")
    sm.show_reply("It is 10 AM.")
    assert sm.snapshot().reply_text == "It is 10 AM."

    sm.set_state("idle")
    sm.show_reply("Stale late reply")
    assert sm.snapshot().reply_text == ""

    sm_hidden = OverlayStateMachine(idle_visible=False, dpi_scale=1.0, clock_fn=lambda: now[0])
    assert sm_hidden.snapshot().visible is False


def test_format_overlay_text_strips_markdown_urls_emoji_and_wraps() -> None:
    raw = "**Here** is your `result`: [Open Link](https://example.com) 🚀 and check https://foo.bar/test now please!"
    lines = format_overlay_text(raw, max_width_px=380, max_lines=3)
    joined = " ".join(lines)
    assert "**" not in joined
    assert "`" not in joined
    assert "https://" not in joined
    assert "🚀" not in joined
    assert "Open Link" in joined
    assert 1 <= len(lines) <= 3

    long_text = " ".join(["Jarvice"] * 45)
    wrapped = format_overlay_text(long_text, max_width_px=220, max_lines=3)
    assert len(wrapped) == 3
    assert wrapped[-1].endswith("...")


def test_fullscreen_detection_and_controller_toggle() -> None:
    assert should_hide_for_fullscreen(True, lambda: 2) is True
    assert should_hide_for_fullscreen(True, lambda: 3) is True
    assert should_hide_for_fullscreen(True, lambda: 4) is True
    assert should_hide_for_fullscreen(True, lambda: 5) is False
    assert should_hide_for_fullscreen(True, lambda: 1) is False
    assert should_hide_for_fullscreen(False, lambda: 3) is False
    assert should_hide_for_fullscreen(True, lambda: (_ for _ in ()).throw(RuntimeError("boom"))) is False

    q_state = [5]
    created: list[_FakeWindow] = []

    ctrl = OverlayController(
        OverlayConfig(enabled=True, idle_visible=True, hide_in_fullscreen=True, fps=60),
        window_factory=lambda ot, ow: (w := _FakeWindow(ot, ow), created.append(w))[0],
        notification_state_fn=lambda: q_state[0],
        print_fn=lambda *_: None,
    )
    ctrl.start()
    try:
        win = created[0]
        assert 1 not in win.timers
        assert 3 not in win.timers
        ctrl.set_state("listening")
        time.sleep(0.05)
        assert 1 in win.timers

        q_state[0] = 3
        ctrl._on_timer_event(2)
        assert win.visible_history[-1] is False
        assert 1 not in win.timers

        q_state[0] = 5
        ctrl._on_timer_event(2)
        assert win.visible_history[-1] is True
        assert 1 in win.timers
    finally:
        ctrl.stop(timeout_s=1.0)
    assert created[0].cleaned_up is True

    # idle_dot_breathe=True runs only <= 4 fps dot timer when settled idle
    breathe_wins: list[_FakeWindow] = []
    ctrl_b = OverlayController(
        OverlayConfig(enabled=True, idle_visible=True, idle_dot=True, idle_dot_breathe=True),
        window_factory=lambda ot, ow: (w := _FakeWindow(ot, ow), breathe_wins.append(w))[0],
        notification_state_fn=lambda: 5,
        print_fn=lambda *_: None,
    )
    ctrl_b.start()
    try:
        bw = breathe_wins[0]
        assert 1 not in bw.timers
        assert 3 in bw.timers
        assert bw.timers[3] >= 250  # <= 4 fps
    finally:
        ctrl_b.stop(timeout_s=1.0)


def test_bypass_flags_never_construct_real_controller(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[OverlayConfig] = []

    def _spy(cfg: OverlayConfig):
        calls.append(cfg)
        return NullOverlay()

    cfg = JarviceConfig()
    assert isinstance(create_overlay(cfg, no_overlay=True, overlay_factory=_spy), NullOverlay)
    assert calls == []

    cfg_disabled = JarviceConfig(overlay=OverlayConfig(enabled=False))
    assert isinstance(create_overlay(cfg_disabled, no_overlay=False, overlay_factory=_spy), NullOverlay)
    assert calls == []

    monkeypatch.setattr("jarvice.main.OverlayController", _spy)
    monkeypatch.setattr(
        "jarvice.main.create_overlay",
        lambda c, no_overlay=False, overlay_factory=_spy: _spy(c.overlay) if (not no_overlay and c.overlay.enabled) else NullOverlay(),
    )

    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    assert cli_main(["--show-data-dir", "--data-dir", str(data_dir), "--models-dir", str(models_dir)]) == 0
    assert cli_main(["--llm-status", "--data-dir", str(data_dir), "--models-dir", str(models_dir)]) == 0
    monkeypatch.setattr("builtins.input", lambda *_: "exit")
    assert cli_main(["--text", "--offline-tts", "--data-dir", str(data_dir), "--models-dir", str(models_dir)]) == 0
    assert calls == []


def test_failure_isolation_in_voice_turn() -> None:
    logs: list[str] = []

    ctrl = OverlayController(
        OverlayConfig(enabled=True, idle_visible=True),
        window_factory=lambda ot, ow: _FakeWindow(ot, ow, fail_push=RuntimeError("gdi failure")),
        notification_state_fn=lambda: 5,
        print_fn=logs.append,
    )
    ctrl.start()
    assert ctrl.is_disabled is True
    assert any("[overlay] disabled:" in line for line in logs)

    router = _make_fake_router()
    spoken: list[str] = []
    recorder = SimpleNamespace(
        record_utterance=lambda **kw: CaptureResult(
            audio=np.zeros(1600, dtype=np.float32),
            sample_rate=16000,
            duration_s=0.1,
            peak_rms=0.1,
            vad_stopped_at=time.perf_counter(),
            last_speech_at=time.perf_counter(),
        )
    )
    stt = SimpleNamespace(
        transcribe=lambda audio, sr: STTResult(text="what time is it", language="en", elapsed_s=0.01, audio_duration_s=0.1)
    )
    tts = SimpleNamespace(
        speak=lambda reply, **kw: (spoken.append(reply), TTSResult(backend="fake", synth_s=0.01, playback_started_at=time.perf_counter(), total_s=0.01))[1]
    )
    cbs = build_voice_callbacks(
        cfg=JarviceConfig(),
        recorder=recorder,
        stt=stt,
        tts=tts,
        router=router,
        overlay=ctrl,
    )
    turns = [0]

    def _listen(timeout_s, silence_duration_s=None):
        if turns[0] > 0:
            return None
        turns[0] += 1
        return cbs.listen(timeout_s, silence_duration_s)

    outcome = run_voice_session(
        router=router,
        listen_fn=_listen,
        transcribe_fn=cbs.transcribe,
        speak_fn=cbs.speak,
        sleep_fn=lambda *_: None,
        on_turn_fn=cbs.on_turn,
    )
    assert outcome.turns == 1
    assert any("10:00 AM" in s for s in spoken)
    ctrl.stop(timeout_s=1.0)


def test_voice_callbacks_state_transitions_and_latency_guard() -> None:
    events: list[tuple[str, object]] = []

    class _RecordingOverlay:
        def start(self) -> None:
            events.append(("start", None))

        def stop(self, timeout_s: float = 1.0) -> None:
            events.append(("stop", timeout_s))

        def set_state(self, state: str) -> None:
            events.append(("state", state))

        def push_level(self, level: float) -> None:
            events.append(("level", level))

        def show_reply(self, text: str) -> None:
            events.append(("reply", text))

    rec_overlay = _RecordingOverlay()
    router = _make_fake_router()
    recorder = SimpleNamespace(
        record_utterance=lambda **kw: (
            kw["on_level"](0.42),
            CaptureResult(
                audio=np.zeros(1600, dtype=np.float32),
                sample_rate=16000,
                duration_s=0.1,
                peak_rms=0.1,
                vad_stopped_at=time.perf_counter(),
                last_speech_at=time.perf_counter(),
            ),
        )[1]
    )
    stt = SimpleNamespace(transcribe=lambda audio, sr: STTResult(text="what time is it", language="en", elapsed_s=0.0, audio_duration_s=0.1))
    tts = SimpleNamespace(
        speak=lambda reply, **kw: (
            kw["on_amplitude"](0.66),
            TTSResult(backend="fake", synth_s=0.0, playback_started_at=time.perf_counter(), total_s=0.0),
        )[1]
    )
    cbs = build_voice_callbacks(
        cfg=JarviceConfig(),
        recorder=recorder,
        stt=stt,
        tts=tts,
        router=router,
        no_wake=True,
        overlay=rec_overlay,
    )
    turns = [0]
    cbs_wrapped = SimpleNamespace(
        listen=lambda t, s=None: None if turns[0] > 0 else (turns.__setitem__(0, 1) or cbs.listen(t, s)),
        transcribe=cbs.transcribe,
        speak=cbs.speak,
        on_turn=cbs.on_turn,
    )
    wake_listener = SimpleNamespace(pause=lambda: None, resume=lambda **kw: None)
    outcome = run_wake_turn(
        cfg=JarviceConfig(),
        wake_listener=wake_listener,
        tts=tts,
        router=router,
        callbacks=cbs_wrapped,
        no_wake=True,
        sleep_fn=lambda *_: None,
        overlay=rec_overlay,
    )
    assert outcome.turns == 1
    assert ("state", "listening") in events
    assert ("level", 0.42) in events
    assert ("state", "thinking") in events
    assert ("state", "speaking") in events
    assert ("level", 0.66) in events
    assert events[-1] == ("state", "idle")
    assert any(k == "reply" and "10:00 AM" in str(v) for k, v in events)

    ctrl = OverlayController(
        OverlayConfig(enabled=True, idle_visible=True, refraction=False),
        window_factory=lambda ot, ow: _FakeWindow(ot, ow),
        notification_state_fn=lambda: 5,
        print_fn=lambda *_: None,
    )
    ctrl.start()
    try:
        def _measure(ov) -> float:
            r = _make_fake_router()
            cb = build_voice_callbacks(cfg=JarviceConfig(), recorder=recorder, stt=stt, tts=tts, router=r, no_wake=True, overlay=ov)
            n_runs = 20
            t0 = time.perf_counter()
            for _ in range(n_runs):
                done = [False]
                def _once(timeout_s, silence_duration_s=None):
                    if done[0]:
                        return None
                    done[0] = True
                    return cb.listen(timeout_s, silence_duration_s)
                run_voice_session(router=r, listen_fn=_once, transcribe_fn=cb.transcribe, speak_fn=cb.speak, sleep_fn=lambda *_: None, on_turn_fn=cb.on_turn)
            return ((time.perf_counter() - t0) / n_runs) * 1000.0

        null_ms = _measure(NullOverlay())
        ctrl_ms = _measure(ctrl)
        assert (ctrl_ms - null_ms) <= 5.0
    finally:
        ctrl.stop(timeout_s=1.0)


def test_config_parity_fixture_and_cli_args(tmp_path: Path) -> None:
    shipped = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    code_defaults = OverlayConfig()
    expected = {
        "enabled": code_defaults.enabled,
        "idle_visible": code_defaults.idle_visible,
        "position": code_defaults.position,
        "opacity": code_defaults.opacity,
        "fps": code_defaults.fps,
        "hide_in_fullscreen": code_defaults.hide_in_fullscreen,
        "show_text": code_defaults.show_text,
        "refraction": code_defaults.refraction,
        "idle_dot": code_defaults.idle_dot,
        "idle_dot_breathe": code_defaults.idle_dot_breathe,
    }
    assert shipped["overlay"] == expected

    fixture_raw = yaml.safe_load((ROOT / "tests" / "fixtures" / "test_config.yaml").read_text(encoding="utf-8"))
    assert fixture_raw["overlay"] == {**expected, "enabled": False}
    test_cfg = load_config(ROOT / "tests" / "fixtures" / "test_config.yaml")
    assert test_cfg.overlay.enabled is False
    assert test_cfg.overlay.refraction is True
    assert test_cfg.overlay.idle_dot is True
    assert test_cfg.overlay.idle_dot_breathe is False

    # user_config.yaml overrides default overlay settings cleanly
    data_dir = tmp_path / "user_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "user_config.yaml").write_text(
        "overlay:\n  refraction: false\n  idle_dot: false\n  idle_dot_breathe: true\n",
        encoding="utf-8",
    )
    paths = resolve_paths(data_dir_override=data_dir)
    merged = load_config(ROOT / "config.yaml", paths=paths)
    assert merged.overlay.refraction is False
    assert merged.overlay.idle_dot is False
    assert merged.overlay.idle_dot_breathe is True

    # Out-of-range values clamp safely
    custom_yaml = tmp_path / "clamp.yaml"
    custom_yaml.write_text("overlay:\n  opacity: 9.0\n  fps: 500\n  position: corner\n", encoding="utf-8")
    clamped = load_config(custom_yaml)
    assert clamped.overlay.opacity == 1.0
    assert clamped.overlay.fps == 120
    assert clamped.overlay.position == "top-center"

    assert parse_args([]).no_overlay is False
    assert parse_args([]).overlay_demo is None
    assert parse_args(["--no-overlay"]).no_overlay is True
    assert parse_args(["--overlay-demo"]).overlay_demo == 8.0
    assert parse_args(["--overlay-demo", "3.5"]).overlay_demo == 3.5

    demo_wins: list[_FakeWindow] = []
    rc = run_overlay_demo(
        JarviceConfig(),
        seconds=0.6,
        overlay_factory=lambda c: OverlayController(
            c,
            window_factory=lambda ot, ow: (w := _FakeWindow(ot, ow), demo_wins.append(w))[0],
            capture_fn=lambda x, y, cw, ch: None,
            notification_state_fn=lambda: 5,
            print_fn=lambda *_: None,
        ),
        sleep_fn=lambda *_: None,
    )
    assert rc == 0
    assert len(demo_wins) == 1
    assert demo_wins[0].cleaned_up is True


# --- Smoothness regressions (supervisor fix after Task 7) -------------------------------------------


def test_animation_honours_configured_fps_without_hidden_cap() -> None:
    """Task 7 capped frames at 11-14 fps (70-90 ms timers) and ignored overlay.fps; it must follow the config."""
    from jarvice.config import OverlayConfig
    from jarvice.ui import overlay as ov

    calls: list[tuple[int, int]] = []

    class FakeWin:
        def set_timer(self, timer_id: int, interval_ms: int) -> None:
            calls.append((timer_id, interval_ms))

        def kill_timer(self, timer_id: int) -> None:
            pass

    for fps, expected_ms in ((60, 17), (30, 33), (120, 8)):
        ctl = ov.OverlayController(OverlayConfig(enabled=True, fps=fps), print_fn=lambda _m: None)
        ctl._win = FakeWin()
        for steady in (False, True):
            calls.clear()
            ctl._anim_running = False
            ctl._start_anim_timer(steady=steady)
            assert calls == [(ov._TIMER_ANIM_ID, expected_ms)], (fps, steady, calls)


def test_capture_worker_only_captures_when_requested() -> None:
    """The worker used to re-capture the stale request on every 0.5 s wait timeout (a dropped frame each time)."""
    import threading

    from jarvice.config import OverlayConfig
    from jarvice.ui import overlay as ov

    captures: list[tuple[int, int, int, int]] = []
    ctl = ov.OverlayController(OverlayConfig(enabled=True), print_fn=lambda _m: None,
                               capture_fn=lambda x, y, w, h: captures.append((x, y, w, h)) or np.zeros((h, w, 3), np.uint8))
    ctl._cap_req = (1, 2, 30, 20)  # a stale request left from an earlier capture, event NOT signalled
    worker = threading.Thread(target=ctl._cap_worker_loop, daemon=True)
    worker.start()
    time.sleep(1.2)  # two full wait timeouts
    assert captures == []
    ctl._cap_req = (5, 6, 40, 20)
    ctl._cap_event.set()
    time.sleep(0.3)
    assert captures == [(5, 6, 40, 20)]
    time.sleep(1.1)
    assert len(captures) == 1  # no repeat capture without a new request
    ctl._stop_requested = True
    ctl._cap_event.set()
    worker.join(timeout=2.0)
    assert not worker.is_alive()


def test_motion_uses_precise_clock_and_fine_morph_steps() -> None:
    """time.monotonic ticks every 15.6 ms on Windows and morphs snapped to 64x32 px buckets: both looked steppy."""
    from jarvice.ui import overlay as ov

    import inspect
    for cls in (ov.OverlayStateMachine, ov.OverlayController):
        default_clock = inspect.signature(cls.__init__).parameters["clock_fn"].default
        assert default_clock is time.perf_counter, cls

    clock = [100.0]
    sm = ov.OverlayStateMachine(idle_visible=True, dpi_scale=1.0, clock_fn=lambda: clock[0])
    sm.set_state("listening", now=clock[0]) if "now" in inspect.signature(sm.set_state).parameters else sm.set_state("listening")
    sizes = []
    for _ in range(30):  # 0.5 s of 60 fps frames
        clock[0] += 1 / 60
        sizes.append(sm.snapshot(now=clock[0]).size)
    heights = [s[1] for s in sizes]
    assert len(set(heights)) >= 10, heights  # many in-between sizes, not a handful of buckets
    steps = [abs(b - a) for a, b in zip(heights, heights[1:])]
    assert max(steps) <= 30, steps  # no 32/64 px jumps between consecutive frames


def test_reply_text_laid_out_once_for_final_card_size() -> None:
    """Re-wrapping the reply at every morph width cost ~6 ms/frame and moved words between lines."""
    from jarvice.ui import overlay as ov

    text = "Kolkata's Victoria Memorial is a great first stop. Then visit Howrah Bridge."
    fw, fh = ov.card_size_for_text(text, dpi_scale=1.0, show_text=True)
    ov._render_text_layer.cache_clear()
    for i in range(12):  # a morph growing toward the final card
        w = max(120, fw - 12 * (11 - i) * 2)
        ov.render_frame("speaking", i / 60, 0.3, text, (w, fh))
    info = ov._render_text_layer.cache_info()
    assert info.currsize == 1, info  # one layout (final size) reused for every morph frame


def test_backdrop_captured_once_per_state_and_never_while_pending() -> None:
    """Each PrintWindow capture stalls DWM for a frame: request once per state, early, and never duplicate."""
    from jarvice.config import OverlayConfig
    from jarvice.ui import overlay as ov

    calls: list[tuple[int, int, int, int]] = []
    ctl = ov.OverlayController(OverlayConfig(enabled=True, refraction=True), print_fn=lambda _m: None,
                               capture_fn=lambda x, y, w, h: calls.append((x, y, w, h)) or np.zeros((h, w, 3), np.uint8))

    def snap(state: str, reveal: float, size: tuple[int, int]) -> "ov.OverlaySnapshot":
        return ov.OverlaySnapshot(state=state, t=0.0, size=size, reply_text="", visible=True, animating=True,
                                  corner_rx=18.0, corner_ry=18.0, corner_n=4.0, lens_reveal=reveal, streak_reveal=reveal)

    ctl._sm.set_state("listening")
    for i in range(40):  # lens opening then settled + breathing size jitter
        reveal = min(1.0, i / 20)
        size = (200 + (i % 3) * 2, 170 + (i % 3) * 2) if reveal >= 0.98 else (160 + i * 2, 36 + i * 6)
        ctl._obtain_lens_backdrop(snap("listening", reveal, size), 100, 0, 20, now=1.0 + i / 60)
    assert len(calls) == 1, calls  # early prefetch only; breathing jitter does not re-capture
    assert ctl._obtain_lens_backdrop(snap("listening", 1.0, (202, 172)), 100, 0, 20, now=1.7) is not None

    ctl._cap_pending = True  # an in-flight capture blocks new requests
    ctl._obtain_lens_backdrop(snap("listening", 1.0, (202, 172)), 100, 0, 20, now=99.0)
    assert len(calls) == 1


# --- Task 8: Problem 1 smoothness & crossfade tests -------------------------------------------------


def test_dual_channel_smoothers_on_realistic_voice_signal() -> None:
    """Geometry and glow channels stay within slew/p95/max smoothness targets on a realistic 30 ms noisy voice."""
    from jarvice.config import OverlayConfig
    from jarvice.ui import overlay as ov

    rng = np.random.default_rng(1)
    t_blk = np.arange(0, 3, 0.03)
    env = np.clip(np.sin(t_blk * 2 * np.pi * 3.2), 0, None) ** 0.6
    raw = np.clip(env * (0.55 + 0.45 * rng.random(t_blk.size)) + 0.03 * rng.random(t_blk.size), 0, 1)

    clock = [10.0]
    rendered_geo: list[float] = []
    rendered_glow: list[float] = []

    def spy_render(state, t, level, text, size, **kw):
        if state == "listening":
            rendered_geo.append(float(kw["geo_level"]))
            rendered_glow.append(float(kw["glow_level"]))
        return ov.render_frame(state, t, level, text, size, **kw)

    ctl = ov.OverlayController(
        OverlayConfig(enabled=True, refraction=False),
        window_factory=lambda ot, ow: _FakeWindow(ot, ow),
        render_fn=spy_render,
        notification_state_fn=lambda: 5,
        clock_fn=lambda: clock[0],
        print_fn=lambda _m: None,
    )
    ctl.start()
    try:
        ctl.set_state("listening")
        dt = 1.0 / 60.0
        for i in range(180):
            blk_idx = min(len(raw) - 1, int((i * dt) / 0.03))
            ctl.push_level(float(raw[blk_idx]))
            clock[0] += dt
            ctl._render_and_push()
    finally:
        ctl.stop(timeout_s=1.0)

    d_geo = np.abs(np.diff(rendered_geo))
    d_glow = np.abs(np.diff(rendered_glow))
    assert float(np.percentile(d_geo, 95)) <= 0.05 + 1e-9
    assert float(d_geo.max()) <= 0.06 + 1e-9
    assert float(np.percentile(d_glow, 95)) <= 0.08 + 1e-9
    assert float(d_glow.max()) <= 0.10 + 1e-9


def test_geometry_channel_step_response_within_180ms() -> None:
    """From silence, the geometry channel reacts to a step input (>= 50%) within 180 ms."""
    from jarvice.config import OverlayConfig
    from jarvice.ui import overlay as ov

    ctl = ov.OverlayController(OverlayConfig(enabled=True), print_fn=lambda _m: None)
    dt = 1.0 / 60.0
    # At 180 ms (11 frames at 60 fps = 183 ms, or 18 substeps of 10 ms = 180 ms)
    for _ in range(18):
        val = ctl._geo_smoother.update(1.0, 0.01)
    assert val >= 0.50
    ctl._geo_smoother.reset()
    for _ in range(11):
        val_60 = ctl._geo_smoother.update(1.0, dt)
    assert val_60 >= 0.50


def test_motion_phases_continuous_across_level_and_state_changes() -> None:
    """Undulation/wave phases depend solely on monotonic animation time t, never resetting on level or state swaps."""
    from jarvice.ui import overlay as ov

    clock = [50.0]
    sm = ov.OverlayStateMachine(idle_visible=True, dpi_scale=1.0, clock_fn=lambda: clock[0])
    sm.set_state("listening")
    clock[0] += 0.5
    sm.set_voice_level(0.95)
    t1 = sm.snapshot().t
    assert abs(t1 - 0.5) < 1e-9

    # Sudden drop to silence + switch to thinking + switch back to listening never resets snap.t
    sm.set_voice_level(0.0)
    clock[0] += 0.25
    sm.set_state("thinking")
    clock[0] += 0.40
    sm.set_state("listening")
    clock[0] += 0.35
    t2 = sm.snapshot().t
    assert abs(t2 - (0.5 + 0.25 + 0.40 + 0.35)) < 1e-9

    # Wave streak phases depend only on t (identical time + different glow_level below saturation -> same ridge row)
    _, _, s_low = ov._render_caustic_streak(
        200, 170, 94, t=1.25, lvl=0.0, streak_reveal=0.6, dpi_scale=1.0, curved=True, geo_level=0.5, glow_level=0.0
    )
    _, _, s_mid = ov._render_caustic_streak(
        200, 170, 94, t=1.25, lvl=0.25, streak_reveal=0.6, dpi_scale=1.0, curved=True, geo_level=0.5, glow_level=0.25
    )
    assert s_low.shape == s_mid.shape
    peak_low = np.argmax(s_low[:, 25:-25, 1], axis=0)
    peak_mid = np.argmax(s_mid[:, 25:-25, 1], axis=0)
    assert np.max(np.abs(peak_low.astype(np.int32) - peak_mid.astype(np.int32))) <= 1

    # Also verify OverlayController feeds monotonic continuous t into render_frame across state/level changes
    observed_t: list[float] = []
    ctrl_clock = [100.0]

    def spy_render(state, t, level, text, size, **kw):
        observed_t.append(float(t))
        return ov.render_frame(state, t, level, text, size, **kw)

    ctl = ov.OverlayController(
        ov.OverlayConfig(enabled=True, refraction=False),
        window_factory=lambda ot, ow: _FakeWindow(ot, ow),
        render_fn=spy_render,
        notification_state_fn=lambda: 5,
        clock_fn=lambda: ctrl_clock[0],
        print_fn=lambda _m: None,
    )
    ctl.start()
    try:
        ctl.set_state("listening")
        for lvl in (0.9, 0.0, 0.8):
            ctl.push_level(lvl)
            ctrl_clock[0] += 0.25
            ctl._render_and_push()
        ctl.set_state("thinking")
        ctrl_clock[0] += 0.30
        ctl._render_and_push()
        ctl.set_state("listening")
        ctrl_clock[0] += 0.25
        ctl._render_and_push()
    finally:
        ctl.stop(timeout_s=1.0)
    assert all(b >= a for a, b in zip(observed_t, observed_t[1:])), observed_t
    assert observed_t[-1] >= 1.29


def test_backdrop_refresh_crossfades_without_jump() -> None:
    """When a refreshed backdrop arrives, the first frame blends old->new and reaches 100% new within <= 200 ms."""
    from jarvice.config import OverlayConfig
    from jarvice.ui import overlay as ov

    now = [10.0]
    caps = [
        np.full((95, 200, 3), 20, dtype=np.uint8),
        np.full((95, 200, 3), 220, dtype=np.uint8),
    ]
    cap_idx = [0]

    def next_cap(x, y, w, h):
        arr = caps[min(cap_idx[0], len(caps) - 1)]
        cap_idx[0] += 1
        return arr

    ctl = ov.OverlayController(
        OverlayConfig(enabled=True, refraction=True),
        capture_fn=next_cap,
        clock_fn=lambda: now[0],
        print_fn=lambda _m: None,
    )
    ctl._sm.set_state("listening")
    s_open = ov.OverlaySnapshot(
        state="listening", t=0.5, size=(200, 170), reply_text="", visible=True, animating=True,
        corner_rx=100.0, corner_ry=85.0, corner_n=4.4, lens_reveal=1.0, streak_reveal=1.0,
    )
    first_bg = ctl._obtain_lens_backdrop(s_open, 100, 0, 20, now=now[0])
    assert first_bg is not None and int(first_bg.mean()) == 20

    # 4s later, a refreshed backdrop arrives asynchronously -> first rendered frame blends old & new
    now[0] += 4.1
    ctl._handle_capture_result(caps[1])
    ctl._last_capture_at = now[0]
    now[0] += 1.0 / 60.0
    mid_bg = ctl._obtain_lens_backdrop(s_open, 100, 0, 20, now=now[0])
    assert mid_bg is not None
    mid_mean = float(mid_bg.mean())
    assert 25.0 < mid_mean < 210.0, mid_mean

    # Within <= 200 ms it finishes transitioning completely to the new image
    now[0] += 0.19
    end_bg = ctl._obtain_lens_backdrop(s_open, 100, 0, 20, now=now[0])
    assert end_bg is not None and int(end_bg.mean()) == 220
