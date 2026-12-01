"""System tray icon: pure menu/tooltip/icon model + a Win32 Shell_NotifyIconW host on its own thread.

Zero new packages: ctypes + PIL (already bundled). The tray thread never calls voice/STT code; it hands every
menu action to ``on_command(cmd)``, which the runtime routes into the voice loop's thread-safe command queue.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field, replace
from typing import Callable

from jarvice.system.single_instance import TRAY_WINDOW_CLASS, WM_APP_ALREADY_RUNNING

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- commands
CMD_WAKE = "wake"
CMD_PAUSE = "pause"
CMD_RESUME = "resume"
CMD_TOGGLE_GAME_AUTO = "toggle_game_auto"
CMD_TOGGLE_AUTOSTART = "toggle_autostart"
CMD_FIX_AUTOSTART = "fix_autostart"
CMD_TOGGLE_OVERLAY = "toggle_overlay"
CMD_OPEN_SETTINGS = "open_settings"
CMD_OPEN_LOGS = "open_logs"
CMD_RUN_SETUP = "run_setup"
CMD_QUIT = "quit"

STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "idle": (0x3D, 0xDC, 0x97),
    "listening": (0x5A, 0x8C, 0xFF),
    "speaking": (0x5A, 0x8C, 0xFF),
    "thinking": (0x5A, 0x8C, 0xFF),
    "paused": (0x8E, 0x8E, 0x93),
    "game": (0xFF, 0xB3, 0x47),
    "error": (0xFF, 0x45, 0x3A),
    "starting": (0x8E, 0x8E, 0x93),
}


@dataclass(slots=True, frozen=True)
class TrayState:
    state: str = "idle"  # idle | listening | thinking | speaking | paused | game | error | starting
    hotkey: str = "Ctrl+Alt+J"
    game_exe: str = ""
    error: str = ""
    game_auto: bool = True
    autostart: bool = False
    autostart_stale: bool = False
    overlay_on: bool = True
    user_paused: bool = False


@dataclass(slots=True, frozen=True)
class MenuItem:
    item_id: int
    label: str = ""
    command: str = ""
    enabled: bool = True
    checked: bool = False
    separator: bool = False


def icon_color(state: TrayState | str) -> tuple[int, int, int]:
    key = state.state if isinstance(state, TrayState) else str(state)
    return STATE_COLORS.get(key, STATE_COLORS["idle"])


def status_text(st: TrayState) -> str:
    s = st.state
    if s == "idle":
        return f'idle (say "Hey Jarvis" or {st.hotkey})'
    if s == "paused":
        return f"paused ({st.hotkey} still wakes me)"
    if s == "game":
        return f"game mode ({st.game_exe or 'fullscreen'})"
    if s == "error":
        return f"error ({st.error})" if st.error else "error"
    return s


def tooltip_text(st: TrayState) -> str:
    """Tooltip, capped to the 127 chars NOTIFYICONDATAW.szTip allows."""
    return f"Jarvice: {status_text(st)}"[:127]


def build_menu(st: TrayState) -> list[MenuItem]:
    items: list[MenuItem] = [MenuItem(1, f"Jarvice: {status_text(st)}"[:120], enabled=False)]
    items.append(MenuItem(0, separator=True))
    if st.user_paused:
        items.append(MenuItem(10, "Resume listening", CMD_RESUME))
    else:
        items.append(MenuItem(11, "Pause listening", CMD_PAUSE))
    items.append(MenuItem(12, "Game mode: Auto", CMD_TOGGLE_GAME_AUTO, checked=st.game_auto))
    items.append(MenuItem(13, "Start with Windows", CMD_TOGGLE_AUTOSTART, checked=st.autostart and not st.autostart_stale))
    if st.autostart_stale:
        items.append(MenuItem(14, "Start with Windows points to an old location; update?", CMD_FIX_AUTOSTART))
    items.append(MenuItem(15, "Show overlay", CMD_TOGGLE_OVERLAY, checked=st.overlay_on))
    items.append(MenuItem(0, separator=True))
    items.append(MenuItem(20, "Open settings file", CMD_OPEN_SETTINGS))
    items.append(MenuItem(21, "Open logs folder", CMD_OPEN_LOGS))
    items.append(MenuItem(22, "Run setup…", CMD_RUN_SETUP))
    items.append(MenuItem(0, separator=True))
    items.append(MenuItem(30, "Quit Jarvice", CMD_QUIT))
    return items


def command_for_id(items: list[MenuItem], item_id: int) -> str:
    for it in items:
        if it.item_id == item_id and not it.separator and it.enabled:
            return it.command
    return ""


def make_icon_image(color: tuple[int, int, int], size: int = 16):
    """Dark rounded pill with a coloured dot (drawn at 4x, downsampled) -> RGBA PIL image."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    size = max(16, int(size))
    s = size * 4
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad_y = int(s * 0.18)
    d.rounded_rectangle((0, pad_y, s - 1, s - 1 - pad_y), radius=(s - 2 * pad_y) // 2, fill=(28, 28, 32, 245))
    r = int(s * 0.2)
    cx = cy = s // 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*color, 255))
    return img.resize((size, size), Image.LANCZOS)


# ---------------------------------------------------------------- Win32 host
_WM_DESTROY = 0x0002
_WM_CLOSE = 0x0010
_WM_COMMAND = 0x0111
_WM_NULL = 0x0000
_WM_LBUTTONUP = 0x0202
_WM_LBUTTONDBLCLK = 0x0203
_WM_RBUTTONUP = 0x0205
_WM_CONTEXTMENU = 0x007B
_WM_APP = 0x8000
_WM_APP_TRAY = _WM_APP + 0x10
_WM_APP_UPDATE = _WM_APP + 0x11
_WM_APP_BALLOON = _WM_APP + 0x12

_NIM_ADD, _NIM_MODIFY, _NIM_DELETE = 0, 1, 2
_NIF_MESSAGE, _NIF_ICON, _NIF_TIP, _NIF_INFO = 0x1, 0x2, 0x4, 0x10
_NIIF_INFO = 0x1
_MF_STRING, _MF_GRAYED, _MF_CHECKED, _MF_SEPARATOR = 0x0, 0x1, 0x8, 0x800
_TPM_RIGHTBUTTON, _TPM_RETURNCMD, _TPM_NONOTIFY = 0x2, 0x100, 0x80
_SM_CXSMICON = 49
_ERROR_CLASS_ALREADY_EXISTS = 1410
_BI_RGB = 0
_DIB_RGB_COLORS = 0


class _GUID(ctypes.Structure):
    _fields_ = [("d1", wintypes.DWORD), ("d2", wintypes.WORD), ("d3", wintypes.WORD), ("d4", ctypes.c_ubyte * 8)]


class _NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uVersion", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", _GUID),
        ("hBalloonIcon", wintypes.HICON),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _ICONINFO(ctypes.Structure):
    _fields_ = [
        ("fIcon", wintypes.BOOL),
        ("xHotspot", wintypes.DWORD),
        ("yHotspot", wintypes.DWORD),
        ("hbmMask", wintypes.HBITMAP),
        ("hbmColor", wintypes.HBITMAP),
    ]


_LRESULT = ctypes.c_ssize_t
_WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", _WNDPROC),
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


def _load_libs():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    H, U, W, L = wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    user32.DefWindowProcW.argtypes = [H, U, W, L]
    user32.DefWindowProcW.restype = _LRESULT
    user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    user32.RegisterClassExW.restype = wintypes.ATOM
    user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    user32.UnregisterClassW.restype = wintypes.BOOL
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        H, wintypes.HMENU, wintypes.HINSTANCE, ctypes.c_void_p,
    ]
    user32.CreateWindowExW.restype = H
    user32.DestroyWindow.argtypes = [H]
    user32.DestroyWindow.restype = wintypes.BOOL
    user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), H, U, U]
    user32.GetMessageW.restype = wintypes.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.restype = _LRESULT
    user32.PostMessageW.argtypes = [H, U, W, L]
    user32.PostMessageW.restype = wintypes.BOOL
    user32.PostQuitMessage.argtypes = [ctypes.c_int]
    user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
    user32.RegisterWindowMessageW.restype = U
    user32.CreatePopupMenu.argtypes = []
    user32.CreatePopupMenu.restype = wintypes.HMENU
    user32.AppendMenuW.argtypes = [wintypes.HMENU, U, ctypes.c_size_t, wintypes.LPCWSTR]
    user32.AppendMenuW.restype = wintypes.BOOL
    user32.DestroyMenu.argtypes = [wintypes.HMENU]
    user32.DestroyMenu.restype = wintypes.BOOL
    user32.TrackPopupMenu.argtypes = [wintypes.HMENU, U, ctypes.c_int, ctypes.c_int, ctypes.c_int, H, ctypes.c_void_p]
    user32.TrackPopupMenu.restype = wintypes.BOOL
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.SetForegroundWindow.argtypes = [H]
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.CreateIconIndirect.argtypes = [ctypes.POINTER(_ICONINFO)]
    user32.CreateIconIndirect.restype = wintypes.HICON
    user32.DestroyIcon.argtypes = [wintypes.HICON]
    user32.DestroyIcon.restype = wintypes.BOOL
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC, ctypes.POINTER(_BITMAPINFOHEADER), U, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, U, U, ctypes.c_void_p]
    gdi32.CreateBitmap.restype = wintypes.HBITMAP
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(_NOTIFYICONDATAW)]
    shell32.Shell_NotifyIconW.restype = wintypes.BOOL
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    return user32, gdi32, shell32, kernel32


def _hicon_from_image(user32, gdi32, img) -> int:
    """RGBA PIL image -> HICON via a 32bpp top-down DIB (alpha) + empty mask, CreateIconIndirect."""
    w, h = img.size
    rgba = img.convert("RGBA").tobytes("raw", "BGRA")
    bmi = _BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    bmi.biWidth = w
    bmi.biHeight = -h
    bmi.biPlanes = 1
    bmi.biBitCount = 32
    bmi.biCompression = _BI_RGB
    bits = ctypes.c_void_p()
    hbm_color = gdi32.CreateDIBSection(None, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0)
    if not hbm_color or not bits.value:
        raise ctypes.WinError(ctypes.get_last_error())
    ctypes.memmove(bits.value, rgba, len(rgba))
    hbm_mask = gdi32.CreateBitmap(w, h, 1, 1, None)
    info = _ICONINFO(True, 0, 0, hbm_mask, hbm_color)
    hicon = user32.CreateIconIndirect(ctypes.byref(info))
    gdi32.DeleteObject(hbm_mask)
    gdi32.DeleteObject(hbm_color)
    if not hicon:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(hicon)


class TrayIcon:
    """Hidden top-level window (class ``JarviceTray``) + notification icon on a daemon thread ``jarvice-tray``.

    A hidden top-level window (not HWND_MESSAGE) is used on purpose: message-only windows do not receive the
    ``TaskbarCreated`` broadcast, which is needed to re-add the icon after an Explorer restart.
    """

    def __init__(
        self,
        on_command: Callable[[str], None],
        *,
        window_title: str = "JarviceTray",
        initial: TrayState | None = None,
    ) -> None:
        self._on_command = on_command
        self._title = window_title
        self._state = initial or TrayState(state="starting")
        self._state_lock = threading.Lock()
        self._balloons: list[tuple[str, str]] = []
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self.hwnd = 0
        self.icon_added = False
        self.readd_count = 0
        self.start_error: str = ""
        self._icons: dict[tuple[int, int, int], int] = {}
        self._last_click = 0.0
        self._wndproc_ref = _WNDPROC(self._wndproc)
        self._msg_taskbar_created = 0
        self._menu_items: list[MenuItem] = []

    # ---- public API (any thread)
    @property
    def state(self) -> TrayState:
        with self._state_lock:
            return self._state

    def start(self, timeout_s: float = 3.0) -> bool:
        if sys.platform != "win32":
            self.start_error = "not windows"
            return False
        if self._thread is not None:
            return self.icon_added
        self._thread = threading.Thread(target=self._run, name="jarvice-tray", daemon=True)
        self._thread.start()
        self._ready.wait(timeout_s)
        return self.icon_added

    def update(self, **changes) -> TrayState:
        with self._state_lock:
            self._state = replace(self._state, **changes)
            st = self._state
        self._post(_WM_APP_UPDATE)
        return st

    def show_balloon(self, title: str, text: str) -> None:
        with self._state_lock:
            self._balloons.append((title[:63], text[:255]))
        self._post(_WM_APP_BALLOON)

    def stop(self, timeout_s: float = 2.0) -> None:
        th = self._thread
        if th is None:
            return
        self._post(_WM_CLOSE)
        if th is not threading.current_thread():
            th.join(timeout=timeout_s)
        self._thread = None

    # ---- tray thread
    def _post(self, msg: int) -> None:
        if self.hwnd and self._libs_ready:
            self._user32.PostMessageW(self.hwnd, msg, 0, 0)

    _libs_ready = False

    def _run(self) -> None:
        try:
            self._user32, self._gdi32, self._shell32, self._kernel32 = _load_libs()
            self._libs_ready = True
            self._hinst = self._kernel32.GetModuleHandleW(None)
            wc = _WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = self._hinst
            wc.lpszClassName = TRAY_WINDOW_CLASS
            if not self._user32.RegisterClassExW(ctypes.byref(wc)):
                err = ctypes.get_last_error()
                if err != _ERROR_CLASS_ALREADY_EXISTS:
                    raise ctypes.WinError(err)
            self._msg_taskbar_created = int(self._user32.RegisterWindowMessageW("TaskbarCreated"))
            hwnd = self._user32.CreateWindowExW(0x00000080, TRAY_WINDOW_CLASS, self._title, 0, 0, 0, 0, 0, None, None, self._hinst, None)
            if not hwnd:
                raise ctypes.WinError(ctypes.get_last_error())
            self.hwnd = int(hwnd)
            self._add_icon()
        except Exception as exc:
            self.start_error = f"{type(exc).__name__}: {exc}"
            logger.warning("tray | start failed: %s", self.start_error)
            self._ready.set()
            return
        self._ready.set()
        msg = wintypes.MSG()
        while True:
            r = self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if r == 0 or r == -1:
                break
            self._user32.TranslateMessage(ctypes.byref(msg))
            self._user32.DispatchMessageW(ctypes.byref(msg))
        self._cleanup()

    def _icon_for(self, st: TrayState) -> int:
        color = icon_color(st)
        h = self._icons.get(color)
        if h:
            return h
        size = int(self._user32.GetSystemMetrics(_SM_CXSMICON) or 16)
        h = _hicon_from_image(self._user32, self._gdi32, make_icon_image(color, size))
        self._icons[color] = h
        return h

    def _nid(self, flags: int) -> _NOTIFYICONDATAW:
        nid = _NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        nid.hWnd = self.hwnd
        nid.uID = 1
        nid.uFlags = flags
        return nid

    def _fill(self, nid: _NOTIFYICONDATAW) -> None:
        st = self.state
        nid.uCallbackMessage = _WM_APP_TRAY
        nid.hIcon = self._icon_for(st)
        nid.szTip = tooltip_text(st)

    def _add_icon(self) -> None:
        nid = self._nid(_NIF_MESSAGE | _NIF_ICON | _NIF_TIP)
        self._fill(nid)
        self.icon_added = bool(self._shell32.Shell_NotifyIconW(_NIM_ADD, ctypes.byref(nid)))
        if not self.icon_added:
            # The icon may still exist from before an Explorer restart: modify instead.
            self.icon_added = bool(self._shell32.Shell_NotifyIconW(_NIM_MODIFY, ctypes.byref(nid)))

    def _modify_icon(self) -> None:
        nid = self._nid(_NIF_MESSAGE | _NIF_ICON | _NIF_TIP)
        self._fill(nid)
        self._shell32.Shell_NotifyIconW(_NIM_MODIFY, ctypes.byref(nid))

    def _flush_balloons(self) -> None:
        with self._state_lock:
            pending, self._balloons = self._balloons, []
        for title, text in pending:
            nid = self._nid(_NIF_INFO)
            nid.szInfoTitle = title
            nid.szInfo = text
            nid.dwInfoFlags = _NIIF_INFO
            self._shell32.Shell_NotifyIconW(_NIM_MODIFY, ctypes.byref(nid))

    def _delete_icon(self) -> None:
        if self.icon_added and self.hwnd:
            nid = self._nid(0)
            self._shell32.Shell_NotifyIconW(_NIM_DELETE, ctypes.byref(nid))
        self.icon_added = False

    def handle_taskbar_created(self) -> None:
        self.readd_count += 1
        self.icon_added = False
        self._add_icon()

    def _show_menu(self) -> None:
        items = build_menu(self.state)
        self._menu_items = items
        menu = self._user32.CreatePopupMenu()
        try:
            for it in items:
                if it.separator:
                    self._user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)
                    continue
                flags = _MF_STRING | (0 if it.enabled else _MF_GRAYED) | (_MF_CHECKED if it.checked else 0)
                self._user32.AppendMenuW(menu, flags, it.item_id, it.label)
            pt = wintypes.POINT()
            self._user32.GetCursorPos(ctypes.byref(pt))
            self._user32.SetForegroundWindow(self.hwnd)
            chosen = self._user32.TrackPopupMenu(
                menu, _TPM_RIGHTBUTTON | _TPM_RETURNCMD | _TPM_NONOTIFY, pt.x, pt.y, 0, self.hwnd, None
            )
            self._user32.PostMessageW(self.hwnd, _WM_NULL, 0, 0)
        finally:
            self._user32.DestroyMenu(menu)
        cmd = command_for_id(items, int(chosen or 0))
        if cmd:
            self._dispatch(cmd)

    def _dispatch(self, cmd: str) -> None:
        try:
            self._on_command(cmd)
        except Exception:
            logger.exception("tray | command %s failed", cmd)

    def _wndproc(self, hwnd, msg, wparam, lparam):
        try:
            if msg == _WM_APP_TRAY:
                event = int(lparam) & 0xFFFF
                if event in (_WM_LBUTTONUP, _WM_LBUTTONDBLCLK):
                    now = time.monotonic()
                    if now - self._last_click > 0.6:
                        self._last_click = now
                        self._dispatch(CMD_WAKE)
                elif event in (_WM_RBUTTONUP, _WM_CONTEXTMENU):
                    self._show_menu()
                return 0
            if msg == _WM_APP_UPDATE:
                if self.icon_added:
                    self._modify_icon()
                return 0
            if msg == _WM_APP_BALLOON:
                if self.icon_added:
                    self._flush_balloons()
                return 0
            if msg == WM_APP_ALREADY_RUNNING:
                self.show_balloon("Jarvice", "Jarvice is already running.")
                return 0
            if self._msg_taskbar_created and msg == self._msg_taskbar_created:
                self.handle_taskbar_created()
                return 0
            if msg == _WM_CLOSE:
                self._delete_icon()
                self._user32.DestroyWindow(hwnd)
                return 0
            if msg == _WM_DESTROY:
                self._user32.PostQuitMessage(0)
                return 0
        except Exception:
            logger.exception("tray | wndproc error")
        return int(self._user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _cleanup(self) -> None:
        self._delete_icon()
        for h in self._icons.values():
            try:
                self._user32.DestroyIcon(h)
            except Exception:
                pass
        self._icons.clear()
        self.hwnd = 0
        try:
            self._user32.UnregisterClassW(TRAY_WINDOW_CLASS, self._hinst)
        except Exception:
            pass


@dataclass
class TrayDemoResult:
    started: bool
    states: list[str] = field(default_factory=list)
    error: str = ""


def run_tray_demo(seconds: float, window_title: str, sleep_fn: Callable[[float], None] = time.sleep) -> TrayDemoResult:
    """``--tray-demo N``: show the icon, cycle every state colour, exit. No mic, no network."""
    tray = TrayIcon(lambda cmd: logger.info("tray-demo | command %s ignored", cmd), window_title=window_title, initial=TrayState("idle"))
    ok = tray.start()
    res = TrayDemoResult(started=ok, error=tray.start_error)
    if not ok:
        tray.stop()
        return res
    cycle = ["idle", "listening", "thinking", "speaking", "paused", "game", "error", "idle"]
    step = max(0.05, float(seconds) / len(cycle))
    for name in cycle:
        tray.update(state=name, game_exe="demo.exe" if name == "game" else "", error="demo" if name == "error" else "")
        res.states.append(name)
        sleep_fn(step)
    tray.stop()
    return res
