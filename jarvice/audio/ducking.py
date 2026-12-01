"""Windows per-app audio ducking via Core Audio (WASAPI) with zero Spotify API calls."""

from __future__ import annotations

import atexit
import ctypes
import json
import logging
import os
import signal
import threading
import weakref
from ctypes import POINTER, c_float, c_uint, c_void_p
from ctypes.wintypes import DWORD, LPWSTR
from pathlib import Path
from typing import Any, Callable

import psutil

logger = logging.getLogger("jarvice.ducking")

_AUDIO_SESSION_STATE_ACTIVE = 1


class _CoreAudioSessionBackend:
    """Enumerate and adjust per-process Windows Core Audio render sessions via comtypes."""

    def __init__(self, process_names: tuple[str, ...] = ("spotify.exe",)) -> None:
        self.target_names = {name.strip().lower() for name in process_names if name.strip()}

    def _visit_sessions(self, fn: Callable[[str, int, float, object], None]) -> None:
        import comtypes
        from comtypes import CLSCTX_ALL, COMMETHOD, GUID, HRESULT, IUnknown

        clsid_mmdevice_enumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")

        class ISimpleAudioVolume(IUnknown):
            _iid_ = GUID("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetMasterVolume",
                    (["in"], c_float, "fLevel"),
                    (["in"], POINTER(GUID), "EventContext"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetMasterVolume",
                    (["out"], POINTER(c_float), "pfLevel"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetMute",
                    (["in"], ctypes.c_int, "bMute"),
                    (["in"], POINTER(GUID), "EventContext"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetMute",
                    (["out"], POINTER(ctypes.c_int), "pbMute"),
                ),
            ]

        class IAudioSessionControl(IUnknown):
            _iid_ = GUID("{F4B1A599-7266-4319-A8CA-E70ACB11E8CD}")
            _methods_ = [
                COMMETHOD([], HRESULT, "GetState", (["out"], POINTER(c_uint), "pRetVal")),
                COMMETHOD([], HRESULT, "GetDisplayName", (["out"], POINTER(LPWSTR), "pRetVal")),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetDisplayName",
                    (["in"], LPWSTR, "Value"),
                    (["in"], POINTER(GUID), "EventContext"),
                ),
                COMMETHOD([], HRESULT, "GetIconPath", (["out"], POINTER(LPWSTR), "pRetVal")),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetIconPath",
                    (["in"], LPWSTR, "Value"),
                    (["in"], POINTER(GUID), "EventContext"),
                ),
                COMMETHOD([], HRESULT, "GetGroupingParam", (["out"], POINTER(GUID), "pRetVal")),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetGroupingParam",
                    (["in"], POINTER(GUID), "Grouping"),
                    (["in"], POINTER(GUID), "EventContext"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "RegisterAudioSessionNotification",
                    (["in"], c_void_p, "NewNotifications"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "UnregisterAudioSessionNotification",
                    (["in"], c_void_p, "NewNotifications"),
                ),
            ]

        class IAudioSessionControl2(IAudioSessionControl):
            _iid_ = GUID("{bfb7ff88-7239-4fc9-8fa2-07c950be9c6d}")
            _methods_ = [
                COMMETHOD([], HRESULT, "GetSessionIdentifier", (["out"], POINTER(LPWSTR), "pRetVal")),
                COMMETHOD([], HRESULT, "GetSessionInstanceIdentifier", (["out"], POINTER(LPWSTR), "pRetVal")),
                COMMETHOD([], HRESULT, "GetProcessId", (["out"], POINTER(DWORD), "pRetVal")),
                COMMETHOD([], HRESULT, "IsSystemSoundsSession"),
                COMMETHOD([], HRESULT, "SetDuckingPreference", (["in"], ctypes.c_int, "optOut")),
            ]

        class IAudioSessionEnumerator(IUnknown):
            _iid_ = GUID("{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}")
            _methods_ = [
                COMMETHOD([], HRESULT, "GetCount", (["out"], POINTER(ctypes.c_int), "SessionCount")),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetSession",
                    (["in"], ctypes.c_int, "SessionCount"),
                    (["out"], POINTER(POINTER(IAudioSessionControl)), "Session"),
                ),
            ]

        class IAudioSessionManager2(IUnknown):
            _iid_ = GUID("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetAudioSessionControl",
                    (["in"], POINTER(GUID), "AudioSessionGuid"),
                    (["in"], DWORD, "StreamFlags"),
                    (["out"], POINTER(POINTER(IAudioSessionControl)), "SessionControl"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetSimpleAudioVolume",
                    (["in"], POINTER(GUID), "AudioSessionGuid"),
                    (["in"], DWORD, "StreamFlags"),
                    (["out"], POINTER(POINTER(ISimpleAudioVolume)), "AudioVolume"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetSessionEnumerator",
                    (["out"], POINTER(POINTER(IAudioSessionEnumerator)), "SessionEnum"),
                ),
                COMMETHOD([], HRESULT, "RegisterSessionNotification", (["in"], c_void_p, "SessionNotification")),
                COMMETHOD([], HRESULT, "UnregisterSessionNotification", (["in"], c_void_p, "SessionNotification")),
                COMMETHOD(
                    [],
                    HRESULT,
                    "RegisterDuckNotification",
                    (["in"], LPWSTR, "sessionID"),
                    (["in"], c_void_p, "duckNotification"),
                ),
                COMMETHOD([], HRESULT, "UnregisterDuckNotification", (["in"], c_void_p, "duckNotification")),
            ]

        class IMMDevice(IUnknown):
            _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "Activate",
                    (["in"], POINTER(GUID), "iid"),
                    (["in"], DWORD, "dwClsCtx"),
                    (["in"], c_void_p, "pActivationParams"),
                    (["out"], POINTER(c_void_p), "ppInterface"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "OpenPropertyStore",
                    (["in"], DWORD, "stgmAccess"),
                    (["out"], POINTER(c_void_p), "ppProperties"),
                ),
                COMMETHOD([], HRESULT, "GetId", (["out"], POINTER(LPWSTR), "ppstrId")),
                COMMETHOD([], HRESULT, "GetState", (["out"], POINTER(DWORD), "pdwState")),
            ]

        class IMMDeviceEnumerator(IUnknown):
            _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "EnumAudioEndpoints",
                    (["in"], c_uint, "dataFlow"),
                    (["in"], DWORD, "dwStateMask"),
                    (["out"], POINTER(c_void_p), "ppDevices"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetDefaultAudioEndpoint",
                    (["in"], c_uint, "dataFlow"),
                    (["in"], c_uint, "role"),
                    (["out"], POINTER(POINTER(IMMDevice)), "ppEndpoint"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetDevice",
                    (["in"], LPWSTR, "pwstrId"),
                    (["out"], POINTER(POINTER(IMMDevice)), "ppDevice"),
                ),
                COMMETHOD([], HRESULT, "RegisterEndpointNotificationCallback", (["in"], c_void_p, "pClient")),
                COMMETHOD([], HRESULT, "UnregisterEndpointNotificationCallback", (["in"], c_void_p, "pClient")),
            ]

        comtypes.CoInitialize()
        try:
            enumerator = comtypes.CoCreateInstance(clsid_mmdevice_enumerator, IMMDeviceEnumerator, CLSCTX_ALL)
            device = enumerator.GetDefaultAudioEndpoint(0, 1)  # eRender=0, eMultimedia=1
            raw_mgr = device.Activate(ctypes.byref(IAudioSessionManager2._iid_), CLSCTX_ALL, None)
            mgr = ctypes.cast(raw_mgr, POINTER(IAudioSessionManager2))
            sess_enum = mgr.GetSessionEnumerator()
            count = int(sess_enum.GetCount())
            for idx in range(count):
                ctl = sess_enum.GetSession(idx)
                ctl2 = ctl.QueryInterface(IAudioSessionControl2)
                pid = int(ctl2.GetProcessId())
                if pid <= 0:
                    continue
                try:
                    proc_name = psutil.Process(pid).name().strip().lower()
                except Exception:
                    continue
                if proc_name not in self.target_names:
                    continue
                state = int(ctl2.GetState())
                vol = ctl.QueryInterface(ISimpleAudioVolume)
                level = float(vol.GetMasterVolume())
                fn(f"{proc_name}:{pid}:{idx}", state, level, vol)
        finally:
            comtypes.CoUninitialize()

    def duck_active_sessions(self, target_level: float) -> dict[str, float]:
        """Lower active target sessions above target_level and return {session_key: original_level}."""
        saved: dict[str, float] = {}

        def _on_session(key: str, state: int, level: float, vol_iface: object) -> None:
            if state != _AUDIO_SESSION_STATE_ACTIVE:
                return
            if level <= target_level + 0.01:
                return
            saved[key] = level
            vol_iface.SetMasterVolume(float(target_level), None)  # type: ignore[attr-defined]

        self._visit_sessions(_on_session)
        return saved

    def restore_sessions(self, saved_levels: dict[str, float]) -> int:
        """Restore previously ducked sessions to their saved volume levels."""
        if not saved_levels:
            return 0
        restored = 0

        def _on_session(key: str, _state: int, _level: float, vol_iface: object) -> None:
            nonlocal restored
            if key in saved_levels:
                vol_iface.SetMasterVolume(float(saved_levels[key]), None)  # type: ignore[attr-defined]
                restored += 1
                return
            # Fallback 1: same process+pid if session index shifted
            pid_prefix = key.rsplit(":", 1)[0] + ":"
            for skey, slevel in saved_levels.items():
                if skey.startswith(pid_prefix):
                    vol_iface.SetMasterVolume(float(slevel), None)  # type: ignore[attr-defined]
                    restored += 1
                    return
            # Fallback 2: same process name after crash/restart (e.g. spotify.exe)
            proc_prefix = key.split(":", 1)[0] + ":"
            for skey, slevel in saved_levels.items():
                if skey.startswith(proc_prefix):
                    vol_iface.SetMasterVolume(float(slevel), None)  # type: ignore[attr-defined]
                    restored += 1
                    return

        self._visit_sessions(_on_session)
        return restored


class MediaDucker:
    """Safe controller that ducks Spotify's Windows volume while Jarvice listens and restores after."""

    def __init__(
        self,
        enabled: bool = True,
        duck_level: float = 0.20,
        process_names: tuple[str, ...] = ("spotify.exe",),
        backend: object | None = None,
        state_path: Path | None = None,
        register_atexit: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.duck_level = float(max(0.05, min(1.0, duck_level)))
        self._backend = backend or _CoreAudioSessionBackend(process_names=process_names)
        self.state_path: Path | None = Path(state_path) if state_path is not None else None
        self._lock = threading.Lock()
        self._saved_levels: dict[str, float] = {}
        self._is_ducked: bool = False
        if register_atexit:
            self_ref = weakref.ref(self)

            def _cleanup() -> None:
                obj = self_ref()
                if obj is not None:
                    obj.restore()

            atexit.register(_cleanup)

    @property
    def is_ducked(self) -> bool:
        with self._lock:
            return self._is_ducked

    def _write_state_file(self, saved_levels: dict[str, float]) -> None:
        if self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            payload = {
                "ducked": True,
                "pid": os.getpid(),
                "sessions": {str(k): float(v) for k, v in saved_levels.items()},
            }
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception as exc:
            logger.debug("Failed to persist ducking state (non-fatal): %s", exc)

    def _clear_state_file(self) -> None:
        if self.state_path is None:
            return
        try:
            self.state_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.debug("Failed to clear ducking state file (non-fatal): %s", exc)

    def recover_stale_state(self) -> bool:
        """On startup, restore any volume left ducked after an unexpected crash or kill."""
        if self.state_path is None or not self.state_path.exists():
            return False
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            self._clear_state_file()
            return False

        if not isinstance(raw, dict) or not raw.get("ducked"):
            self._clear_state_file()
            return False

        raw_sessions = raw.get("sessions")
        if not isinstance(raw_sessions, dict) or not raw_sessions:
            self._clear_state_file()
            return False

        saved = {str(k): float(v) for k, v in raw_sessions.items()}
        restored = 0
        try:
            restored = int(self._backend.restore_sessions(saved))
        except Exception as exc:
            logger.debug("Stale ducking recovery failed (non-fatal): %s", exc)
        finally:
            self._clear_state_file()
        if restored > 0:
            logger.info("Recovered stale ducking state for %d session(s)", restored)
        return restored > 0

    def install_signal_handlers(self) -> None:
        """Ensure SIGINT/SIGTERM/SIGBREAK restore any ducked audio before terminating."""
        sigs: list[Any] = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGBREAK"):
            sigs.append(getattr(signal, "SIGBREAK"))

        for sig in sigs:
            try:
                prev = signal.getsignal(sig)

                def _handler(signum: int, frame: Any, _prev: Any = prev) -> None:
                    self.restore()
                    if callable(_prev):
                        _prev(signum, frame)
                    elif _prev == signal.SIG_DFL:
                        raise SystemExit(128 + int(signum))

                signal.signal(sig, _handler)
            except (OSError, ValueError, RuntimeError):
                continue

    def duck(self) -> bool:
        """Lower active music sessions to ~duck_level; safe, idempotent, and crash-persisted."""
        if not self.enabled:
            return False
        with self._lock:
            if self._is_ducked:
                return True
            try:
                saved = self._backend.duck_active_sessions(self.duck_level)
            except Exception as exc:
                logger.debug("Media duck failed (non-fatal): %s", exc)
                return False
            if saved:
                self._saved_levels = dict(saved)
                self._is_ducked = True
                self._write_state_file(saved)
                logger.info("Ducked %d Spotify audio session(s) to %.0f%%", len(saved), self.duck_level * 100.0)
                return True
            return False

    def restore(self) -> bool:
        """Restore any ducked music sessions to their original volume; never raises."""
        with self._lock:
            if not self._is_ducked or not self._saved_levels:
                self._is_ducked = False
                self._saved_levels = {}
                self._clear_state_file()
                return False
            saved = dict(self._saved_levels)
            self._saved_levels = {}
            self._is_ducked = False
        restored_any = False
        try:
            count = int(self._backend.restore_sessions(saved))
            if count > 0:
                logger.info("Restored %d Spotify audio session(s)", count)
                restored_any = True
        except Exception as exc:
            logger.debug("Media restore failed (non-fatal): %s", exc)
        finally:
            self._clear_state_file()
        return restored_any
