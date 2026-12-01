"""Phase 4 Windows system settings tools (master volume, brightness, theme, radios, battery saver)."""

from __future__ import annotations

import atexit
import base64
import ctypes
import logging
import queue
import subprocess
import threading
import time
import uuid
from typing import Any, Callable, Protocol

from jarvice.brain.context import PendingInteraction
from jarvice.brain.registry import ToolRegistry, ToolResult, ToolSpec

logger = logging.getLogger("jarvice.tools.settings")

_PERSONALIZE_SUBKEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
_WM_SETTINGCHANGE = 0x001A
_HWND_BROADCAST = 0xFFFF
_SMTO_ABORTIFHUNG = 0x0002

_SETTINGS_CONFIRM_TIMEOUT_S = 10.0


class SettingsCapabilityError(RuntimeError):
    """Raised when hardware unsupported or Windows denies permission without admin."""


class SettingsBackend(Protocol):
    """OS-level backend interface (real Windows backend in runtime, fake in unit tests)."""

    def get_master_volume(self) -> tuple[int, bool]: ...
    def set_master_volume(self, percent: int) -> tuple[int, bool]: ...
    def set_master_mute(self, muted: bool) -> tuple[int, bool]: ...
    def get_brightness(self) -> int: ...
    def set_brightness(self, percent: int) -> int: ...
    def set_theme(self, dark: bool) -> str: ...
    def set_wifi(self, enabled: bool) -> str: ...
    def set_bluetooth(self, enabled: bool) -> str: ...
    def set_airplane_mode(self, enabled: bool) -> str: ...
    def set_hotspot(self, enabled: bool) -> str: ...
    def set_battery_saver(self, enabled: bool) -> str: ...


def _run_powershell(script: str, timeout_s: float = 12.0) -> tuple[int, str, str]:
    """Run a non-interactive PowerShell snippet with shell=False."""
    res = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        timeout=timeout_s,
    )
    return res.returncode, (res.stdout or "").strip(), (res.stderr or "").strip()


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def _query_system_power_status() -> tuple[bool | None, int | None]:
    """Return (is_plugged_in, battery_percent) using Win32 GetSystemPowerStatus in <0.1ms."""
    status = _SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None, None
    ac = None if status.ACLineStatus == 255 else (status.ACLineStatus == 1)
    pct = None if status.BatteryLifePercent == 255 else int(status.BatteryLifePercent)
    return ac, pct


class _ComSettingsWorker:
    """Persistent STA COM thread caching Core Audio endpoint & WMI SWbemServices for ~5-20ms calls."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[Callable[[], Any], queue.Queue[tuple[bool, Any]]] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._endpoint: Any = None
        self._wmi_svc: Any = None
        atexit.register(self.close)

    def close(self, timeout_s: float = 2.0) -> None:
        """Stop the STA thread: release cached COM objects and CoUninitialize on that thread."""
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is None or not thread.is_alive():
            return
        self._q.put(None)
        thread.join(timeout=timeout_s)

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="JarviceSettingsCOM", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        import comtypes

        comtypes.CoInitialize()
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                fn, res_q = item
                try:
                    res_q.put((True, fn()))
                except BaseException as exc:
                    res_q.put((False, exc))
        finally:
            self._endpoint = None
            self._wmi_svc = None
            comtypes.CoUninitialize()

    def call(self, fn: Callable[[], Any], timeout_s: float = 8.0) -> Any:
        self._ensure_thread()
        res_q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
        self._q.put((fn, res_q))
        ok, payload = res_q.get(timeout=timeout_s)
        if ok:
            return payload
        raise payload

    def get_endpoint(self) -> Any:
        if self._endpoint is not None:
            return self._endpoint

        import ctypes as ct
        from ctypes import POINTER, c_float, c_uint, c_ulong, c_void_p
        from ctypes.wintypes import BOOL

        import comtypes
        from comtypes import CLSCTX_ALL, COMMETHOD, GUID, HRESULT, IUnknown

        clsid_mmdevice_enumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")

        class IAudioEndpointVolume(IUnknown):
            _iid_ = GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")
            _methods_ = [
                COMMETHOD([], HRESULT, "RegisterControlChangeNotify", (["in"], c_void_p, "pNotify")),
                COMMETHOD([], HRESULT, "UnregisterControlChangeNotify", (["in"], c_void_p, "pNotify")),
                COMMETHOD([], HRESULT, "GetChannelCount", (["out"], POINTER(c_uint), "pnChannelCount")),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetMasterVolumeLevel",
                    (["in"], c_float, "fLevelDB"),
                    (["in"], POINTER(GUID), "pguidEventContext"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetMasterVolumeLevelScalar",
                    (["in"], c_float, "fLevel"),
                    (["in"], POINTER(GUID), "pguidEventContext"),
                ),
                COMMETHOD([], HRESULT, "GetMasterVolumeLevel", (["out"], POINTER(c_float), "pfLevelDB")),
                COMMETHOD([], HRESULT, "GetMasterVolumeLevelScalar", (["out"], POINTER(c_float), "pfLevel")),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetChannelVolumeLevel",
                    (["in"], c_uint, "nChannel"),
                    (["in"], c_float, "fLevelDB"),
                    (["in"], POINTER(GUID), "pguidEventContext"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetChannelVolumeLevelScalar",
                    (["in"], c_uint, "nChannel"),
                    (["in"], c_float, "fLevel"),
                    (["in"], POINTER(GUID), "pguidEventContext"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetChannelVolumeLevel",
                    (["in"], c_uint, "nChannel"),
                    (["out"], POINTER(c_float), "pfLevelDB"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetChannelVolumeLevelScalar",
                    (["in"], c_uint, "nChannel"),
                    (["out"], POINTER(c_float), "pfLevel"),
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetMute",
                    (["in"], BOOL, "bMute"),
                    (["in"], POINTER(GUID), "pguidEventContext"),
                ),
                COMMETHOD([], HRESULT, "GetMute", (["out"], POINTER(BOOL), "pbMute")),
            ]

        class IMMDevice(IUnknown):
            _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "Activate",
                    (["in"], POINTER(GUID), "iid"),
                    (["in"], c_ulong, "dwClsCtx"),
                    (["in"], c_void_p, "pActivationParams"),
                    (["out"], POINTER(c_void_p), "ppInterface"),
                ),
            ]

        class IMMDeviceEnumerator(IUnknown):
            _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "EnumAudioEndpoints",
                    (["in"], c_uint, "dataFlow"),
                    (["in"], c_ulong, "dwStateMask"),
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
            ]

        enumerator = comtypes.CoCreateInstance(clsid_mmdevice_enumerator, IMMDeviceEnumerator, CLSCTX_ALL)
        device = enumerator.GetDefaultAudioEndpoint(0, 1)  # eRender=0, eMultimedia=1
        raw = device.Activate(ct.byref(IAudioEndpointVolume._iid_), CLSCTX_ALL, None)
        self._endpoint = ct.cast(raw, POINTER(IAudioEndpointVolume))
        return self._endpoint

    def get_wmi(self) -> Any:
        if self._wmi_svc is not None:
            return self._wmi_svc
        import win32com.client

        self._wmi_svc = win32com.client.GetObject(r"winmgmts:\\.\root\WMI")
        return self._wmi_svc

    def reset_endpoint(self) -> None:
        self._endpoint = None

    def reset_wmi(self) -> None:
        self._wmi_svc = None


_WINRT_HELPER_PREAMBLE = r'''
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
Function Await($t, $rt) {
    $nt = $asTask.MakeGenericMethod($rt).Invoke($null, @($t))
    $nt.Wait(-1) | Out-Null
    $nt.Result
}
[Windows.Devices.Radios.Radio, Windows.System.Devices, ContentType=WindowsRuntime] | Out-Null
[Windows.Networking.Connectivity.NetworkInformation, Windows.Networking.Connectivity, ContentType=WindowsRuntime] | Out-Null
[Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager, Windows.Networking.NetworkOperators, ContentType=WindowsRuntime] | Out-Null
[Windows.System.Power.PowerManager, Windows.System.Power, ContentType=WindowsRuntime] | Out-Null
Write-Output "__WARM_READY__"
[Console]::Out.Flush()
while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ($line -eq "__EXIT__") { break }
    $parts = $line.Split('|', 2)
    if ($parts.Length -lt 2) { continue }
    $id = $parts[0]
    $script = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($parts[1]))
    try {
        $res = Invoke-Expression $script
        if ($null -ne $res) { Write-Output ($res | Out-String).Trim() }
    } catch {
        Write-Output ("__ERR__:" + $_.Exception.Message)
    }
    Write-Output ("__END_" + $id + "__")
    [Console]::Out.Flush()
}
'''


class _PersistentPowerShellHelper:
    """Persistent WinRT-preloaded PowerShell worker avoiding ~750ms process+WinRT cold start per command."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        atexit.register(self.close)

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        proc = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(_WINRT_HELPER_PREAMBLE + "\n")
        proc.stdin.flush()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if line.strip() == "__WARM_READY__":
                self._proc = proc
                return proc
        try:
            proc.kill()
        except Exception:
            pass
        raise RuntimeError("Persistent PowerShell WinRT helper failed to initialize")

    def prewarm(self) -> None:
        with self._lock:
            self._ensure_started_locked()

    def run(self, script_body: str, timeout_s: float = 12.0) -> tuple[int, str, str]:
        with self._lock:
            for attempt in range(2):
                try:
                    proc = self._ensure_started_locked()
                    assert proc.stdin is not None and proc.stdout is not None
                    cid = uuid.uuid4().hex[:8]
                    b64 = base64.b64encode(script_body.encode("utf-8")).decode("ascii")
                    proc.stdin.write(f"{cid}|{b64}\n")
                    proc.stdin.flush()
                    end_tok = f"__END_{cid}__"
                    lines: list[str] = []
                    deadline = time.monotonic() + timeout_s
                    while time.monotonic() < deadline:
                        ln = proc.stdout.readline()
                        if not ln:
                            raise EOFError("Persistent PowerShell worker closed unexpectedly")
                        stripped = ln.strip()
                        if stripped == end_tok:
                            out = "\n".join(lines).strip()
                            if out.startswith("__ERR__:"):
                                return 1, "", out[len("__ERR__:") :].strip()
                            return 0, out, ""
                        if stripped:
                            lines.append(stripped)
                    raise TimeoutError(f"WinRT helper timed out after {timeout_s:.1f}s")
                except Exception:
                    self._reset_locked()
                    if attempt == 1:
                        raise
        return 1, "", "WinRT helper failed"

    def _reset_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self._reset_locked()


class _WindowsSettingsBackend:
    """Real Windows 10/11 implementation using cached Core Audio COM, WMI COM, WinRT PS worker, HKCU registry, netsh, powercfg."""

    def __init__(self) -> None:
        self._com = _ComSettingsWorker()
        self._ps_helper = _PersistentPowerShellHelper()

    def close(self) -> None:
        """Stop the COM thread and the persistent PowerShell helper (also run automatically at exit)."""
        self._com.close()
        self._ps_helper.close()

    def prewarm_async(self) -> None:
        """Warm Core Audio COM, WMI COM, and persistent WinRT PowerShell worker at startup."""
        def _warm_com() -> None:
            try:
                self._com.call(lambda: (self._com.get_endpoint(), self._com.get_wmi()))
            except Exception as exc:
                logger.debug("Settings COM prewarm skipped: %s", exc)

        def _warm_winrt() -> None:
            try:
                self._ps_helper.prewarm()
            except Exception as exc:
                logger.debug("Settings WinRT PS prewarm skipped: %s", exc)

        threading.Thread(target=_warm_com, name="JarviceSettingsPrewarmCOM", daemon=True).start()
        threading.Thread(target=_warm_winrt, name="JarviceSettingsPrewarmWinRT", daemon=True).start()

    def _run_winrt(self, script_body: str, timeout_s: float = 12.0) -> tuple[int, str, str]:
        try:
            return self._ps_helper.run(script_body, timeout_s=timeout_s)
        except Exception as exc:
            logger.debug("Persistent WinRT helper fallback to cold PowerShell: %s", exc)
            full = (
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { "
                "$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and "
                "$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
                "Function Await($t, $rt) { $nt = $asTask.MakeGenericMethod($rt).Invoke($null, @($t)); $nt.Wait(-1)|Out-Null; $nt.Result }; "
                "[Windows.Devices.Radios.Radio, Windows.System.Devices, ContentType=WindowsRuntime] | Out-Null; "
                "[Windows.Networking.Connectivity.NetworkInformation, Windows.Networking.Connectivity, ContentType=WindowsRuntime] | Out-Null; "
                "[Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager, Windows.Networking.NetworkOperators, ContentType=WindowsRuntime] | Out-Null; "
                "[Windows.System.Power.PowerManager, Windows.System.Power, ContentType=WindowsRuntime] | Out-Null; "
                + script_body
            )
            return _run_powershell(full, timeout_s=timeout_s)

    def _with_master_endpoint(self, fn: Any) -> Any:
        def _run_once() -> Any:
            try:
                ep = self._com.get_endpoint()
                return fn(ep)
            except Exception:
                self._com.reset_endpoint()
                ep = self._com.get_endpoint()
                return fn(ep)

        return self._com.call(_run_once)

    def get_master_volume(self) -> tuple[int, bool]:
        def _read(ep: Any) -> tuple[int, bool]:
            pct = int(round(float(ep.GetMasterVolumeLevelScalar()) * 100.0))
            muted = bool(ep.GetMute())
            return max(0, min(100, pct)), muted

        return self._with_master_endpoint(_read)

    def set_master_volume(self, percent: int) -> tuple[int, bool]:
        clamped = max(0, min(100, int(percent)))

        def _write(ep: Any) -> tuple[int, bool]:
            ep.SetMasterVolumeLevelScalar(clamped / 100.0, None)
            actual_pct = int(round(float(ep.GetMasterVolumeLevelScalar()) * 100.0))
            muted = bool(ep.GetMute())
            return max(0, min(100, actual_pct)), muted

        return self._with_master_endpoint(_write)

    def set_master_mute(self, muted: bool) -> tuple[int, bool]:
        def _mute(ep: Any) -> tuple[int, bool]:
            ep.SetMute(1 if muted else 0, None)
            actual_pct = int(round(float(ep.GetMasterVolumeLevelScalar()) * 100.0))
            actual_mute = bool(ep.GetMute())
            return max(0, min(100, actual_pct)), actual_mute

        return self._with_master_endpoint(_mute)

    def _get_brightness_com(self) -> int:
        def _query() -> int:
            for attempt in range(2):
                try:
                    wmi = self._com.get_wmi()
                    for item in wmi.ExecQuery("SELECT CurrentBrightness FROM WmiMonitorBrightness"):
                        return int(item.CurrentBrightness)
                    raise SettingsCapabilityError(
                        "Brightness control isn't supported on this display (external monitors aren't supported via WMI)."
                    )
                except SettingsCapabilityError:
                    raise
                except Exception:
                    self._com.reset_wmi()
                    if attempt == 1:
                        raise
            raise SettingsCapabilityError("Couldn't read brightness.")

        return int(self._com.call(_query))

    def _set_brightness_com(self, percent: int) -> int:
        clamped = max(0, min(100, int(percent)))

        def _apply() -> int:
            for attempt in range(2):
                try:
                    wmi = self._com.get_wmi()
                    found_method = False
                    for obj in wmi.ExecQuery("SELECT * FROM WmiMonitorBrightnessMethods"):
                        found_method = True
                        method = obj.Methods_("WmiSetBrightness")
                        in_params = method.InParameters.SpawnInstance_()
                        in_params.Brightness = clamped
                        in_params.Timeout = 1
                        obj.ExecMethod_("WmiSetBrightness", in_params)
                        break
                    if not found_method:
                        raise SettingsCapabilityError(
                            "Brightness control isn't supported on this display (external monitors aren't supported via WMI)."
                        )
                    for item in wmi.ExecQuery("SELECT CurrentBrightness FROM WmiMonitorBrightness"):
                        return int(item.CurrentBrightness)
                    return clamped
                except SettingsCapabilityError:
                    raise
                except Exception:
                    self._com.reset_wmi()
                    if attempt == 1:
                        raise
            return clamped

        return int(self._com.call(_apply))

    def get_brightness(self) -> int:
        try:
            return self._get_brightness_com()
        except SettingsCapabilityError:
            raise
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("COM WMI get_brightness fallback to PowerShell: %s", exc)

        ps = (
            "$b = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness -ErrorAction SilentlyContinue "
            "| Select-Object -First 1; "
            "if ($null -eq $b) { Write-Output 'UNSUPPORTED' } else { Write-Output $b.CurrentBrightness }"
        )
        rc, out, err = _run_powershell(ps)
        if out == "UNSUPPORTED" or not out:
            raise SettingsCapabilityError(
                "Brightness control isn't supported on this display (external monitors aren't supported via WMI)."
            )
        if rc != 0:
            raise SettingsCapabilityError(f"Couldn't read brightness: {err or out}")
        return int(out.splitlines()[-1].strip())

    def set_brightness(self, percent: int) -> int:
        clamped = max(0, min(100, int(percent)))
        try:
            return self._set_brightness_com(clamped)
        except SettingsCapabilityError:
            raise
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("COM WMI set_brightness fallback to PowerShell: %s", exc)

        ps = (
            "$m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction SilentlyContinue "
            "| Select-Object -First 1; "
            "if ($null -eq $m) { Write-Output 'UNSUPPORTED'; exit 2 }; "
            f"Invoke-CimMethod -InputObject $m -MethodName WmiSetBrightness -Arguments @{{Timeout=1; Brightness={clamped}}} | Out-Null; "
            "$b = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness -ErrorAction SilentlyContinue "
            "| Select-Object -First 1; "
            "if ($null -eq $b) { Write-Output 'UNSUPPORTED'; exit 2 }; "
            "Write-Output $b.CurrentBrightness"
        )
        rc, out, err = _run_powershell(ps)
        if "UNSUPPORTED" in out or rc == 2:
            raise SettingsCapabilityError(
                "Brightness control isn't supported on this display (external monitors aren't supported via WMI)."
            )
        if rc != 0 or not out:
            raise SettingsCapabilityError(f"Couldn't set brightness: {err or out}")
        return int(out.splitlines()[-1].strip())

    def set_theme(self, dark: bool) -> str:
        """Write both HKCU theme values + verify readback synchronously; broadcast in the background.

        The WM_SETTINGCHANGE("ImmersiveColorSet") broadcast waits on every top-level window (up to
        1 s each with SMTO_ABORTIFHUNG) and took 0.9-2.6 s live, so it runs on a daemon thread and the
        spoken reply no longer waits for it.
        """
        actual = self._write_theme_registry(dark)
        threading.Thread(target=self._broadcast_theme_change, name="JarviceThemeBroadcast", daemon=True).start()
        return actual

    def _write_theme_registry(self, dark: bool) -> str:
        import winreg

        val = 0 if dark else 1
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _PERSONALIZE_SUBKEY, 0, winreg.KEY_SET_VALUE | winreg.KEY_QUERY_VALUE) as key:
            winreg.SetValueEx(key, "AppsUseLightTheme", 0, winreg.REG_DWORD, val)
            winreg.SetValueEx(key, "SystemUsesLightTheme", 0, winreg.REG_DWORD, val)
            apps_actual, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            system_actual, _ = winreg.QueryValueEx(key, "SystemUsesLightTheme")
        if int(apps_actual) != val or int(system_actual) != val:
            raise SettingsCapabilityError("Windows did not accept the theme change.")
        return "dark" if int(apps_actual) == 0 else "light"

    @staticmethod
    def _broadcast_theme_change() -> None:
        try:
            result = ctypes.c_ulong()
            ctypes.windll.user32.SendMessageTimeoutW(
                _HWND_BROADCAST,
                _WM_SETTINGCHANGE,
                0,
                "ImmersiveColorSet",
                _SMTO_ABORTIFHUNG,
                1000,
                ctypes.byref(result),
            )
        except Exception as exc:
            logger.debug("Theme broadcast failed (registry already updated): %s", exc)

    def _toggle_winrt_radio(self, kind_name: str, enabled: bool) -> str:
        target = "On" if enabled else "Off"
        ps = (
            "$acc = Await ([Windows.Devices.Radios.Radio]::RequestAccessAsync()) ([Windows.Devices.Radios.RadioAccessStatus]); "
            "if ($acc -ne 'Allowed') { Write-Output ('ACCESS:' + $acc); return }; "
            "$radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) "
            "([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]]); "
            f"$r = $radios | Where-Object {{ $_.Kind.ToString() -eq '{kind_name}' }} | Select-Object -First 1; "
            "if ($null -eq $r) { Write-Output 'NORADIO'; return }; "
            f"$st = Await ($r.SetStateAsync([Windows.Devices.Radios.RadioState]::{target})) ([Windows.Devices.Radios.RadioAccessStatus]); "
            "Write-Output ('STATE:' + $r.State.ToString() + ';RESULT:' + $st.ToString())"
        )
        rc, out, err = self._run_winrt(ps, timeout_s=15.0)
        if "NORADIO" in out:
            raise SettingsCapabilityError(f"No {kind_name} radio hardware detected on this laptop.")
        if "ACCESS:DeniedByUser" in out or "DeniedBySystem" in out or "ACCESS:" in out and "ACCESS:Allowed" not in out:
            raise SettingsCapabilityError(f"{kind_name} radio access is denied by Windows privacy or admin policy.")
        if rc != 0:
            raise SettingsCapabilityError(f"WinRT {kind_name} failed: {err or out}")
        state_low = "on" if "STATE:On" in out else ("off" if "STATE:Off" in out else ("on" if enabled else "off"))
        return state_low

    def set_wifi(self, enabled: bool) -> str:
        try:
            return self._toggle_winrt_radio("WiFi", enabled)
        except SettingsCapabilityError as winrt_err:
            # netsh fallback (needs Administrator privileges on Windows)
            admin_flag = "enabled" if enabled else "disabled"
            res = subprocess.run(
                ["netsh", "interface", "set", "interface", "Wi-Fi", f"admin={admin_flag}"],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                timeout=8.0,
            )
            if res.returncode == 0:
                return "on" if enabled else "off"
            err_txt = (res.stdout + " " + res.stderr).strip().lower()
            if "elevation" in err_txt or "administrator" in err_txt:
                raise SettingsCapabilityError("Toggling Wi-Fi via netsh requires administrator rights.") from winrt_err
            raise winrt_err

    def set_bluetooth(self, enabled: bool) -> str:
        return self._toggle_winrt_radio("Bluetooth", enabled)

    def set_airplane_mode(self, enabled: bool) -> str:
        # Windows locks SystemRadioState under HKLM (Administrator/SYSTEM only).
        import winreg

        subkey = r"SYSTEM\CurrentControlSet\Control\RadioManagement\SystemRadioState"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subkey, 0, winreg.KEY_SET_VALUE | winreg.KEY_QUERY_VALUE) as key:
                winreg.SetValueEx(key, "", 0, winreg.REG_DWORD, 1 if enabled else 0)
                val, _ = winreg.QueryValueEx(key, "")
                return "on" if int(val) == 1 else "off"
        except PermissionError as exc:
            raise SettingsCapabilityError(
                "Airplane mode requires administrator rights on Windows."
            ) from exc
        except OSError as exc:
            raise SettingsCapabilityError(f"Airplane mode toggle unsupported here: {exc}") from exc

    def set_hotspot(self, enabled: bool) -> str:
        op = "StartTetheringAsync" if enabled else "StopTetheringAsync"
        ps = (
            "$prof = [Windows.Networking.Connectivity.NetworkInformation]::GetInternetConnectionProfile(); "
            "if ($null -eq $prof) { Write-Output 'NOPROFILE'; return }; "
            "$tm = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager]::CreateFromConnectionProfile($prof); "
            f"$res = Await ($tm.{op}()) ([Windows.Networking.NetworkOperators.NetworkOperatorTetheringOperationResult]); "
            "Write-Output ('OP:' + $res.Status.ToString() + ';STATE:' + $tm.TetheringOperationalState.ToString())"
        )
        rc, out, err = self._run_winrt(ps, timeout_s=15.0)
        if "NOPROFILE" in out:
            raise SettingsCapabilityError("Mobile hotspot needs an active internet connection to share.")
        if rc != 0:
            raise SettingsCapabilityError(f"Mobile hotspot toggle failed: {err or out}")
        if "STATE:On" in out:
            return "on"
        if "STATE:Off" in out:
            return "off"
        return "on" if enabled else "off"

    def set_battery_saver(self, enabled: bool) -> str:
        is_plugged_in, bat_pct = _query_system_power_status()
        threshold = 100 if enabled else 20
        r_set = subprocess.run(
            ["powercfg", "/setdcvalueindex", "SCHEME_CURRENT", "SUB_ENERGYSAVER", "ESBATTTHRESHOLD", str(threshold)],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=6.0,
        )
        if r_set.returncode != 0:
            raise SettingsCapabilityError(
                f"Couldn't update Windows battery saver threshold: {(r_set.stderr or r_set.stdout).strip()}"
            )
        r_act = subprocess.run(
            ["powercfg", "/setactive", "SCHEME_CURRENT"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=6.0,
        )
        if r_act.returncode != 0:
            raise SettingsCapabilityError(
                f"Couldn't apply power scheme for battery saver: {(r_act.stderr or r_act.stdout).strip()}"
            )
        ps = "Write-Output ([Windows.System.Power.PowerManager]::EnergySaverStatus.ToString())"
        rc, out, err = self._run_winrt(ps, timeout_s=8.0)
        if rc != 0 or not out:
            raise SettingsCapabilityError(f"Couldn't query battery saver status: {err or out}")
        status = out.splitlines()[-1].strip().lower()
        if is_plugged_in or status == "disabled":
            if enabled:
                raise SettingsCapabilityError(
                    "Battery saver can't turn on while the laptop is plugged in. Unplug the charger and try again."
                )
            return "off"
        if not enabled and status == "on" and bat_pct is not None and bat_pct <= 20:
            raise SettingsCapabilityError(
                f"Battery saver threshold reset to 20 percent, though battery is at {bat_pct} percent so Windows kept it on."
            )
        return "on" if status == "on" else "off"


class SettingsManager:
    """High-level Phase 4 settings controller returning real resulting state + confirmation prompts."""

    def __init__(
        self,
        backend: SettingsBackend | None = None,
        step: int = 10,
        network: Any = None,
        wifi_reprobe_delays: tuple[float, ...] = (3.0, 8.0),
        sleep_fn: Any = time.sleep,
    ) -> None:
        from jarvice.net import default_network

        self._backend: SettingsBackend = backend or _WindowsSettingsBackend()
        self.step = max(1, int(step))
        self.last_timing: dict[str, Any] = {}
        self._network = network if network is not None else default_network
        self._wifi_reprobe_delays = tuple(float(d) for d in wifi_reprobe_delays)
        self._sleep_fn = sleep_fn

    def _schedule_wifi_reprobe(self) -> None:
        """Re-probe network connectivity shortly after Wi-Fi is switched on."""
        delays = sorted(d for d in self._wifi_reprobe_delays if d > 0)
        if not delays or self._network is None:
            return

        def _worker() -> None:
            elapsed = 0.0
            for target_delay in delays:
                wait = max(0.0, target_delay - elapsed)
                if wait > 0:
                    self._sleep_fn(wait)
                elapsed = target_delay
                try:
                    self._network.probe_network_online()
                except Exception:
                    pass

        threading.Thread(target=_worker, name="JarviceWifiReprobe", daemon=True).start()

    def consume_backend_ms(self) -> float:
        """Return the last OS backend time in ms and clear it, so later non-settings turns log 0.0."""
        timing, self.last_timing = (self.last_timing or {}), {}
        return float(timing.get("backend_s", 0.0) or 0.0) * 1000.0

    def prewarm_async(self) -> None:
        """Warm OS COM endpoints asynchronously if supported by backend."""
        fn = getattr(self._backend, "prewarm_async", None)
        if callable(fn):
            fn()

    def execute(
        self,
        setting: str,
        action: str,
        value: int = -1,
        value_str: str = "",
        confirmed: bool = False,
    ) -> ToolResult:
        """Execute a Windows setting action and speak the real resulting state."""
        import re

        t0 = time.perf_counter()
        kind = (setting or "").strip().lower()
        act = (action or "").strip().lower()
        num_val = int(value)
        raw_val = (value_str or "").strip().lower()
        if raw_val:
            num_m = re.search(r"\b(\d{1,3})\b", raw_val)
            if num_m:
                num_val = int(num_m.group(1))
                act = "set"
            elif re.search(r"\b(?:max|maximum|full)\b", raw_val):
                num_val = 100
                act = "set"
            elif re.search(r"\b(?:min|minimum|zero|lowest)\b", raw_val):
                num_val = 0
                act = "set"
            elif re.search(r"\b(?:up|higher|increase|raise|brighter|louder)\b", raw_val):
                act = "up"
            elif re.search(r"\b(?:down|lower|decrease|reduce|dimmer|quieter|softer)\b", raw_val):
                act = "down"
            elif "unmute" in raw_val:
                act = "unmute"
            elif "mute" in raw_val:
                act = "mute"

        try:
            if kind == "volume":
                return self._handle_volume(act, num_val)
            if kind == "brightness":
                return self._handle_brightness(act, num_val)
            if kind == "theme":
                return self._handle_theme(act)
            if kind in {"wifi", "bluetooth", "airplane", "hotspot", "battery_saver"}:
                return self._handle_toggle(kind, act, confirmed=bool(confirmed))
            return ToolResult(reply=f"Unknown setting {setting}, boss.", success=False)
        except SettingsCapabilityError as exc:
            return ToolResult(reply=f"{exc}", success=False, keep_boss=True)
        except Exception as exc:
            logger.warning("Setting %s/%s failed: %s", kind, act, exc)
            return ToolResult(
                reply=f"I couldn't change {kind.replace('_', ' ')}, boss: {exc}",
                success=False,
                keep_boss=True,
            )
        finally:
            self.last_timing = {
                "setting": kind,
                "action": act,
                "backend_s": round(time.perf_counter() - t0, 4),
            }

    def _handle_volume(self, act: str, value: int) -> ToolResult:
        if act == "mute":
            _, is_muted = self._backend.set_master_mute(True)
            return ToolResult(
                reply="Muted." if is_muted else "I couldn't mute audio, boss.",
                success=is_muted,
                data={"muted": is_muted},
            )
        if act == "unmute":
            pct, is_muted = self._backend.set_master_mute(False)
            return ToolResult(
                reply=f"Unmuted, volume is at {pct} percent." if not is_muted else "Audio is still muted, boss.",
                success=not is_muted,
                data={"percent": pct, "muted": is_muted},
            )
        if act == "get":
            pct, is_muted = self._backend.get_master_volume()
            suffix = " (muted)" if is_muted else ""
            return ToolResult(reply=f"Volume is at {pct} percent{suffix}.", data={"percent": pct, "muted": is_muted})

        cur_pct, cur_muted = self._backend.get_master_volume()
        if act == "up":
            target = min(100, cur_pct + (value if value > 0 else self.step))
        elif act == "down":
            target = max(0, cur_pct - (value if value > 0 else self.step))
        elif act == "set":
            if value < 0:
                return ToolResult(
                    reply="What percentage should I set the volume to, boss?",
                    followup=PendingInteraction(
                        kind="slot_fill",
                        tool_name="set_setting",
                        missing_param="value_str",
                        partial_args={"setting": "volume", "action": "set"},
                    ),
                )
            target = max(0, min(100, value))
        else:
            return ToolResult(
                reply="Up, down, mute, or a specific volume percentage, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_setting",
                    missing_param="value_str",
                    partial_args={"setting": "volume", "action": "clarify"},
                ),
            )

        if cur_muted and target > 0:
            self._backend.set_master_mute(False)
        actual_pct, actual_muted = self._backend.set_master_volume(target)
        return ToolResult(
            reply=f"Volume is at {actual_pct} percent.",
            data={"percent": actual_pct, "muted": actual_muted},
        )

    def _handle_brightness(self, act: str, value: int) -> ToolResult:
        cur = self._backend.get_brightness()
        if act == "get":
            return ToolResult(reply=f"Brightness is at {cur} percent.", data={"percent": cur})
        if act == "up":
            target = min(100, cur + (value if value > 0 else self.step))
        elif act == "down":
            target = max(0, cur - (value if value > 0 else self.step))
        elif act == "set":
            if value < 0:
                return ToolResult(
                    reply="What percentage should I set the brightness to, boss?",
                    followup=PendingInteraction(
                        kind="slot_fill",
                        tool_name="set_setting",
                        missing_param="value_str",
                        partial_args={"setting": "brightness", "action": "set"},
                    ),
                )
            target = max(0, min(100, value))
        else:
            return ToolResult(
                reply="Brighter, dimmer, or a specific brightness percentage, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_setting",
                    missing_param="value_str",
                    partial_args={"setting": "brightness", "action": "clarify"},
                ),
            )

        actual = self._backend.set_brightness(target)
        return ToolResult(reply=f"Brightness is at {actual} percent.", data={"percent": actual})

    def _handle_theme(self, act: str) -> ToolResult:
        if act not in {"light", "dark"}:
            return ToolResult(
                reply="Light theme or dark theme, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_setting",
                    missing_param="action",
                    partial_args={"setting": "theme"},
                ),
            )
        real_theme = self._backend.set_theme(dark=(act == "dark"))
        return ToolResult(reply=f"Switched to {real_theme} theme.", data={"theme": real_theme})

    def _handle_toggle(self, kind: str, act: str, *, confirmed: bool) -> ToolResult:
        if act not in {"on", "off"}:
            label = kind.replace("_", " ")
            return ToolResult(
                reply=f"Should I turn {label} on or off, boss?",
                followup=PendingInteraction(
                    kind="slot_fill",
                    tool_name="set_setting",
                    missing_param="action",
                    partial_args={"setting": kind},
                ),
            )

        needs_confirm = (
            (kind == "wifi" and act == "off")
            or (kind == "bluetooth" and act == "off")
            or (kind == "airplane" and act == "on")
        )
        if needs_confirm and not confirmed:
            prompt_map = {
                ("wifi", "off"): "Turn off Wi-Fi, boss? Say yes to confirm",
                ("bluetooth", "off"): "Turn off Bluetooth, boss? Say yes to confirm",
                ("airplane", "on"): "Turn on airplane mode, boss? Say yes to confirm",
            }
            return ToolResult(
                reply=prompt_map[(kind, act)],
                followup=PendingInteraction(
                    kind="confirm",
                    tool_name="set_setting",
                    partial_args={"setting": kind, "action": act, "value": -1},
                    expires_at=time.monotonic() + _SETTINGS_CONFIRM_TIMEOUT_S,
                    max_reasks=0,
                ),
                keep_boss=True,
            )

        want_on = act == "on"
        if kind == "wifi":
            state = self._backend.set_wifi(want_on)
            if want_on and state.strip().lower() == "on" and self._network is not None:
                self._network.mark_online()
                self._schedule_wifi_reprobe()
            return ToolResult(reply=f"Wi-Fi is {state}.", data={"wifi": state})
        if kind == "bluetooth":
            state = self._backend.set_bluetooth(want_on)
            return ToolResult(reply=f"Bluetooth is {state}.", data={"bluetooth": state})
        if kind == "airplane":
            state = self._backend.set_airplane_mode(want_on)
            return ToolResult(reply=f"Airplane mode is {state}.", data={"airplane": state})
        if kind == "hotspot":
            state = self._backend.set_hotspot(want_on)
            return ToolResult(reply=f"Mobile hotspot is {state}.", data={"hotspot": state})
        state = self._backend.set_battery_saver(want_on)
        return ToolResult(reply=f"Battery saver is {state}.", data={"battery_saver": state})


def register_settings_tools(registry: ToolRegistry, manager: SettingsManager) -> None:
    """Register Phase 4 system settings tool onto the whitelisted registry."""
    registry.register(
        ToolSpec(
            name="set_setting",
            description="Control master volume, screen brightness, Windows light/dark theme, Wi-Fi, Bluetooth, airplane mode, hotspot, and battery saver.",
            handler=manager.execute,
            param_types={"setting": str, "action": str, "value": int, "value_str": str, "confirmed": bool},
            required=("setting", "action"),
        )
    )
