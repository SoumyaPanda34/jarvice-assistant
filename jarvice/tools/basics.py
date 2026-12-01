"""Basic assistant tools: time, date, battery, free weather, web search, open site, screenshot, help."""

from __future__ import annotations

import ctypes
import io
import json
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import psutil
from PIL import Image, ImageGrab

from jarvice.brain.context import PendingInteraction
from jarvice.brain.registry import ToolRegistry, ToolResult, ToolSpec
from jarvice.logger import log_unmatched
from jarvice.net import ConnectivityTracker, default_network

_SITE_ALIASES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "reddit": "https://www.reddit.com",
    "spotify": "https://open.spotify.com",
    "netflix": "https://www.netflix.com",
    "chatgpt": "https://chatgpt.com",
    "wikipedia": "https://www.wikipedia.org",
}

_SITE_DISPLAY_NAMES: dict[str, str] = {
    "youtube": "YouTube",
    "youtube.com": "YouTube",
    "google": "Google",
    "google.com": "Google",
    "github": "GitHub",
    "github.com": "GitHub",
    "gmail": "Gmail",
    "mail.google.com": "Gmail",
    "reddit": "Reddit",
    "reddit.com": "Reddit",
    "spotify": "Spotify",
    "open.spotify.com": "Spotify",
    "netflix": "Netflix",
    "netflix.com": "Netflix",
    "chatgpt": "ChatGPT",
    "chatgpt.com": "ChatGPT",
    "wikipedia": "Wikipedia",
    "wikipedia.org": "Wikipedia",
}

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "clear skies",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "icy fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "snowfall",
    75: "heavy snow",
    80: "rain showers",
    81: "moderate showers",
    82: "heavy showers",
    95: "thunderstorms",
}


def _http_get_json(url: str, timeout_s: float = 4.5) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "JarviceAssistant/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_time() -> ToolResult:
    """Return the current local clock time."""
    now = datetime.now()
    spoken = now.strftime("%I:%M %p").lstrip("0")
    return ToolResult(reply=f"It's {spoken}, boss!", data={"time": spoken})


def get_date() -> ToolResult:
    """Return today's date."""
    now = datetime.now()
    spoken = f"{now.strftime('%A, %B')} {now.day}, {now.year}"
    return ToolResult(reply=f"Today is {spoken}, boss!", data={"date": spoken})


def get_battery() -> ToolResult:
    """Report current laptop battery percentage and charging status."""
    bat = psutil.sensors_battery()
    if bat is None:
        return ToolResult(reply="No battery sensor detected on this machine, boss.", success=False)
    pct = int(round(bat.percent))
    status = "plugged in" if bat.power_plugged else "on battery"
    return ToolResult(
        reply=f"Battery is at {pct} percent and {status}, boss!",
        data={"percent": pct, "plugged": bool(bat.power_plugged)},
    )


def _detect_city_via_ip() -> tuple[str, float, float] | None:
    """Resolve approximate city and coordinates via free IP geolocation (no key)."""
    try:
        data = _http_get_json("https://ipwho.is/", timeout_s=3.5)
        if data.get("success") and data.get("latitude") is not None and data.get("longitude") is not None:
            return str(data.get("city") or "your area"), float(data["latitude"]), float(data["longitude"])
    except Exception:
        return None
    return None


def get_weather(
    city: str | None = None,
    ask_if_missing: bool = False,
    network: ConnectivityTracker | None = None,
) -> ToolResult:
    """Fetch current weather using the free Open-Meteo API (no API key required)."""
    tracker = network or default_network
    if tracker.is_currently_offline():
        return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)

    target_city = city.strip() if city else ""
    if not target_city and ask_if_missing:
        return ToolResult(
            reply="Which city should I check the weather for, boss?",
            followup=PendingInteraction(
                kind="slot_fill",
                tool_name="get_weather",
                missing_param="city",
                partial_args={},
            ),
        )

    lat: float | None = None
    lon: float | None = None
    display_name = target_city

    if target_city:
        try:
            geo_url = (
                "https://geocoding-api.open-meteo.com/v1/search?"
                + urllib.parse.urlencode({"name": target_city, "count": 1, "language": "en", "format": "json"})
            )
            geo = _http_get_json(geo_url)
            results = geo.get("results") or []
            if not results:
                return ToolResult(reply=f"I couldn't find a city called {target_city}, boss.", success=False)
            top = results[0]
            lat = float(top["latitude"])
            lon = float(top["longitude"])
            display_name = str(top.get("name") or target_city)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            tracker.mark_offline(str(exc))
            return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)
        except Exception as exc:
            return ToolResult(reply=f"Weather lookup failed while finding {target_city}, boss: {exc}", success=False)
    else:
        try:
            detected = _detect_city_via_ip()
        except Exception:
            detected = None
        if detected is None:
            if not tracker.probe_network_online():
                return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)
            return ToolResult(
                reply="I couldn't detect your location automatically. Which city should I check, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="get_weather",
                    missing_param="city",
                    partial_args={},
                ),
            )
        display_name, lat, lon = detected

    try:
        wx_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                }
            )
        )
        wx = _http_get_json(wx_url)
        current = wx.get("current") or {}
        temp = round(float(current["temperature_2m"]))
        code = int(current.get("weather_code", 0))
        condition = _WMO_WEATHER_CODES.get(code, "fair conditions")
        return ToolResult(
            reply=f"It's {temp} degrees Celsius with {condition} in {display_name}, boss!",
            data={"city": display_name, "temperature_c": temp, "condition": condition},
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tracker.mark_offline(str(exc))
        return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)
    except Exception as exc:
        return ToolResult(reply=f"Weather service isn't reachable right now, boss: {exc}", success=False)


def web_search(query: str | None = None, network: ConnectivityTracker | None = None) -> ToolResult:
    """Search the web in the default browser; asks for query if omitted."""
    tracker = network or default_network
    if tracker.is_currently_offline():
        return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)

    clean = (query or "").strip()
    if not clean:
        return ToolResult(
            reply="What should I search for, boss?",
            followup=PendingInteraction(
                kind="slot_fill",
                tool_name="web_search",
                missing_param="query",
                partial_args={},
            ),
        )

    url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(clean)
    webbrowser.open(url)
    return ToolResult(reply=f"Searching the web for {clean}, boss!", data={"url": url, "query": clean})


def open_website(
    site: str | None = None,
    network: ConnectivityTracker | None = None,
    open_fn: Callable[[str], Any] | None = None,
) -> ToolResult:
    """Open a named site or domain in the default browser; asks which site if omitted."""
    tracker = network or default_network
    if tracker.is_currently_offline():
        return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)

    clean = (site or "").strip()
    if not clean:
        return ToolResult(
            reply="Which website, boss?",
            followup=PendingInteraction(
                kind="slot_fill",
                tool_name="open_website",
                missing_param="site",
                partial_args={},
            ),
        )

    lowered = clean.lower().strip(" .,!?")
    if lowered in _SITE_ALIASES:
        url = _SITE_ALIASES[lowered]
    else:
        if "." not in lowered and len(lowered.split()) > 2:
            return ToolResult(reply="I couldn't tell which website that is.", success=False)
        candidate = lowered.replace(" ", "")
        if not candidate.startswith(("http://", "https://")):
            if "." not in candidate:
                candidate = f"{candidate}.com"
            url = f"https://{candidate}"
        else:
            url = candidate

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ToolResult(reply=f"That doesn't look like a valid web address, boss.", success=False)

    host = parsed.netloc.lower()
    bare_host = host[4:] if host.startswith("www.") else host
    display_name = _SITE_DISPLAY_NAMES.get(lowered) or _SITE_DISPLAY_NAMES.get(bare_host) or bare_host

    opener = open_fn or webbrowser.open
    opener(url)
    return ToolResult(reply=f"Opening {display_name}, boss!", data={"url": url, "site": display_name})


FOLDERID_DESKTOP = "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}"
FOLDERID_PICTURES = "{33E28130-4E1E-4676-835A-98395C3BC3BB}"


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def get_known_folder_path(folder_id: str) -> Path:
    """Resolve a Windows Known Folder path (e.g. Desktop, Pictures) via SHGetKnownFolderPath."""
    uid = uuid.UUID(folder_id)
    guid = _GUID(
        uid.time_low,
        uid.time_mid,
        uid.time_hi_version,
        (ctypes.c_ubyte * 8)(*uid.bytes[8:]),
    )
    p_path = ctypes.c_wchar_p()
    hr = ctypes.windll.shell32.SHGetKnownFolderPath(
        ctypes.byref(guid), 0, None, ctypes.byref(p_path)
    )
    try:
        if hr != 0 or not p_path.value:
            raise OSError(f"SHGetKnownFolderPath failed for {folder_id} (hr={hr:#x})")
        return Path(p_path.value)
    finally:
        if p_path:
            ctypes.windll.ole32.CoTaskMemFree(p_path)


def copy_image_to_clipboard_windows(img_path: Path) -> None:
    """Copy an image file onto the Windows clipboard in CF_DIB format."""
    with Image.open(img_path) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="BMP")
    dib = buf.getvalue()[14:]  # Strip 14-byte BITMAPFILEHEADER
    gmem_moveable = 0x0002
    cf_dib = 8
    kernel32 = ctypes.windll.kernel32
    user32 = ctypes.windll.user32
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p
    h_mem = kernel32.GlobalAlloc(gmem_moveable, len(dib))
    if not h_mem:
        raise MemoryError("GlobalAlloc failed for clipboard image")
    ptr = kernel32.GlobalLock(h_mem)
    if not ptr:
        raise OSError("GlobalLock failed for clipboard image")
    try:
        ctypes.memmove(ptr, dib, len(dib))
    finally:
        kernel32.GlobalUnlock(h_mem)
    if not user32.OpenClipboard(None):
        raise OSError("OpenClipboard failed")
    try:
        user32.EmptyClipboard()
        user32.SetClipboardData(cf_dib, h_mem)
    finally:
        user32.CloseClipboard()


def _default_open_path(target: Path) -> None:
    os.startfile(str(target))


class ScreenshotManager:
    """Manages screenshot capture, known folders (SHGetKnownFolderPath), session history, clipboard & open."""

    def __init__(
        self,
        default_dir: Path | None = None,
        logs_dir: Path | None = None,
        desktop_dir_fn: Callable[[], Path] | None = None,
        pictures_dir_fn: Callable[[], Path] | None = None,
        grab_fn: Callable[[], Image.Image] | None = None,
        clipboard_fn: Callable[[Path], None] | None = None,
        open_path_fn: Callable[[Path], None] | None = None,
    ) -> None:
        self.default_dir = Path(default_dir) if default_dir is not None else None
        self.logs_dir = Path(logs_dir) if logs_dir is not None else None
        self._desktop_dir_fn = desktop_dir_fn or (lambda: get_known_folder_path(FOLDERID_DESKTOP))
        self._pictures_dir_fn = pictures_dir_fn or (lambda: get_known_folder_path(FOLDERID_PICTURES))
        self._grab_fn = grab_fn or (lambda: ImageGrab.grab(all_screens=True))
        self._clipboard_fn = clipboard_fn or copy_image_to_clipboard_windows
        self._open_path_fn = open_path_fn or _default_open_path
        self.last_screenshot_path: Path | None = None

    def get_default_screenshots_dir(self) -> Path:
        if self.default_dir is not None:
            return self.default_dir
        return self._pictures_dir_fn() / "Jarvice Screenshots"

    def _resolve_target_dir(self, destination: str | None) -> tuple[Path, str]:
        dest = (destination or "").strip().lower()
        if dest == "desktop":
            return self._desktop_dir_fn(), "your Desktop"
        if dest == "pictures":
            target = self._pictures_dir_fn() / "Jarvice Screenshots"
            return target, "your Pictures folder (Jarvice Screenshots)"
        target = self.get_default_screenshots_dir()
        if self.default_dir is None:
            return target, "your Pictures folder (Jarvice Screenshots)"
        return target, str(target)

    def _unique_path(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cand = folder / f"jarvice_{stamp}.png"
        idx = 1
        while cand.exists():
            cand = folder / f"jarvice_{stamp}_{idx}.png"
            idx += 1
        return cand

    def take_screenshot(self, destination: str | None = None) -> ToolResult:
        """Capture a new screenshot into destination ('desktop', 'pictures', or default screenshot_dir)."""
        target_dir, label = self._resolve_target_dir(destination)
        img_path = self._unique_path(target_dir)
        image = self._grab_fn()
        image.save(img_path, format="PNG")
        self.last_screenshot_path = img_path
        return ToolResult(
            reply=f"Screenshot saved to {label}.",
            success=True,
            data={"path": str(img_path), "destination": label},
        )

    def save_screenshot(self, destination: str = "desktop") -> ToolResult:
        """Copy the last screenshot from this session to Desktop or Pictures without taking a new one."""
        last = self.last_screenshot_path
        if last is None or not last.exists():
            return ToolResult(
                reply="You haven't taken a screenshot yet, boss.",
                success=False,
                keep_boss=True,
            )
        target_dir, label = self._resolve_target_dir(destination)
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = target_dir / last.name
        if dest_path.resolve() != last.resolve():
            if dest_path.exists():
                dest_path = self._unique_path(target_dir)
            shutil.copy2(last, dest_path)
            self.last_screenshot_path = dest_path
        return ToolResult(
            reply=f"Screenshot saved to {label}.",
            success=True,
            data={"path": str(dest_path), "destination": label},
        )

    def copy_screenshot(self) -> ToolResult:
        """Put the last screenshot onto the clipboard as an image."""
        last = self.last_screenshot_path
        if last is None or not last.exists():
            return ToolResult(
                reply="You haven't taken a screenshot yet, boss.",
                success=False,
                keep_boss=True,
            )
        try:
            self._clipboard_fn(last)
        except Exception as exc:
            return ToolResult(
                reply=f"I couldn't copy the screenshot to the clipboard, boss: {exc}",
                success=False,
                keep_boss=True,
            )
        return ToolResult(
            reply="Screenshot copied to the clipboard.",
            success=True,
            data={"path": str(last)},
        )

    def open_screenshot(self) -> ToolResult:
        """Open the last screenshot file without taking a new one."""
        last = self.last_screenshot_path
        if last is None or not last.exists():
            return ToolResult(
                reply="You haven't taken a screenshot yet, boss.",
                success=False,
                keep_boss=True,
            )
        self._open_path_fn(last)
        return ToolResult(
            reply=f"Opening {last.name}.",
            success=True,
            data={"path": str(last)},
        )

    def open_screenshots_folder(self) -> ToolResult:
        """Open the screenshots folder without taking a new screenshot."""
        folder = (
            self.last_screenshot_path.parent
            if self.last_screenshot_path is not None and self.last_screenshot_path.parent.exists()
            else self.get_default_screenshots_dir()
        )
        folder.mkdir(parents=True, exist_ok=True)
        self._open_path_fn(folder)
        return ToolResult(
            reply=f"Opening screenshots folder at {folder}.",
            success=True,
            data={"path": str(folder)},
        )

    def unsupported_screenshot_share(self, raw: str = "") -> ToolResult:
        """Refuse sending/sharing/uploading a screenshot cleanly and log to unmatched.log."""
        log_unmatched(raw or "send screenshot", logs_dir=self.logs_dir)
        return ToolResult(
            reply="I can't send files yet, boss. I can copy it to the clipboard.",
            success=False,
            keep_boss=True,
            is_unsupported=True,
        )


def take_screenshot(output_dir: Path | None = None, destination: str | None = None) -> ToolResult:
    """Capture the desktop screen and save a PNG via SHGetKnownFolderPath or output_dir."""
    mgr = ScreenshotManager(default_dir=output_dir)
    return mgr.take_screenshot(destination=destination)


def what_can_you_do() -> ToolResult:
    """Summarize Jarvice's current capabilities concisely."""
    return ToolResult(
        reply=(
            "Right now I can wake to Hey Jarvis or Control Alt J, check the time, date, "
            "battery, and weather, search the web, open websites, and take screenshots, boss! "
            "App launching, power controls, and alarms come next."
        )
    )


def register_basic_tools(
    registry: ToolRegistry,
    screenshots_dir: Path | None = None,
    screenshot_manager: ScreenshotManager | None = None,
) -> None:
    """Register all Phase 2 basic tools onto the whitelisted registry."""
    ss_mgr = screenshot_manager or ScreenshotManager(default_dir=screenshots_dir, logs_dir=registry.logs_dir)
    registry.register(
        ToolSpec(
            name="get_time",
            description="Tell the current local time.",
            handler=get_time,
        )
    )
    registry.register(
        ToolSpec(
            name="get_date",
            description="Tell today's calendar date.",
            handler=get_date,
        )
    )
    registry.register(
        ToolSpec(
            name="get_battery",
            description="Check battery percentage and charging status.",
            handler=get_battery,
        )
    )
    registry.register(
        ToolSpec(
            name="get_weather",
            description="Check current weather for local area or a specified city.",
            handler=get_weather,
            param_types={"city": str, "ask_if_missing": bool},
        )
    )
    registry.register(
        ToolSpec(
            name="web_search",
            description="Search the web for a query in the default browser.",
            handler=web_search,
            param_types={"query": str},
        )
    )
    registry.register(
        ToolSpec(
            name="open_website",
            description="Open a website URL or well-known site name in the browser.",
            handler=open_website,
            param_types={"site": str},
        )
    )
    registry.register(
        ToolSpec(
            name="take_screenshot",
            description="Capture a screenshot of the screen and save it to disk.",
            handler=ss_mgr.take_screenshot,
            param_types={"destination": str},
        )
    )
    registry.register(
        ToolSpec(
            name="save_screenshot",
            description="Copy the last screenshot to Desktop or Pictures without taking a new one.",
            handler=ss_mgr.save_screenshot,
            param_types={"destination": str},
        )
    )
    registry.register(
        ToolSpec(
            name="copy_screenshot",
            description="Copy the last screenshot onto the clipboard as an image.",
            handler=ss_mgr.copy_screenshot,
        )
    )
    registry.register(
        ToolSpec(
            name="open_screenshot",
            description="Open the last screenshot image file.",
            handler=ss_mgr.open_screenshot,
        )
    )
    registry.register(
        ToolSpec(
            name="open_screenshots_folder",
            description="Open the screenshots folder in Explorer.",
            handler=ss_mgr.open_screenshots_folder,
        )
    )
    registry.register(
        ToolSpec(
            name="unsupported_screenshot_share",
            description="Report that sending/sharing screenshot files is not supported yet.",
            handler=ss_mgr.unsupported_screenshot_share,
            param_types={"raw": str},
        )
    )
    registry.register(
        ToolSpec(
            name="what_can_you_do",
            description="List what Jarvice can currently do.",
            handler=what_can_you_do,
        )
    )
