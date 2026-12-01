"""Phase 4 software installer via winget only (shell=False, strict confirmation, background install)."""

from __future__ import annotations

import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable

from rapidfuzz import fuzz

from jarvice.brain.context import PendingInteraction
from jarvice.brain.registry import ToolRegistry, ToolResult, ToolSpec
from jarvice.net import ConnectivityTracker, default_network

logger = logging.getLogger("jarvice.tools.installer")

_INSTALL_CONFIRM_TIMEOUT_S = 10.0


@dataclass(slots=True)
class WingetPackage:
    name: str
    pkg_id: str
    version: str = ""
    source: str = "winget"


def parse_winget_search_output(stdout: str, query: str) -> WingetPackage | None:
    """Parse winget tabular search stdout and return the exact or highest-scoring winget match."""
    lines = [l.rstrip() for l in (stdout or "").splitlines() if l.strip()]
    header_idx = -1
    sep_idx = -1
    for i, line in enumerate(lines):
        if "Name" in line and "Id" in line:
            header_idx = i
        elif header_idx >= 0 and set(line.replace(" ", "").replace("-", "")) == set() and line.count("-") >= 10:
            sep_idx = i
            break

    if header_idx < 0 or sep_idx < 0:
        return None

    hdr = lines[header_idx]
    col_id = hdr.find("Id")
    col_ver = hdr.find("Version")
    col_match = hdr.find("Match")
    col_src = hdr.find("Source")
    if col_id <= 0:
        return None

    parsed: list[WingetPackage] = []
    for row in lines[sep_idx + 1 :]:
        if len(row) <= col_id:
            continue
        name = row[:col_id].strip()
        end_id = col_ver if col_ver > col_id else len(row)
        pkg_id = row[col_id:end_id].strip()
        # Handle occasional wide/truncated tokens smoothly by splitting the tail if needed
        if " " in pkg_id:
            pkg_id = pkg_id.split()[0]
        if not name or not pkg_id:
            continue
        source = "winget"
        if col_src > col_id and len(row) > col_src:
            source = row[col_src:].strip() or "winget"
        elif col_match > col_id and "msstore" in row[col_match:].lower():
            source = "msstore"
        ver = ""
        if col_ver > col_id and len(row) > col_ver:
            tail_end = col_match if col_match > col_ver else (col_src if col_src > col_ver else len(row))
            ver = row[col_ver:tail_end].strip()
        parsed.append(WingetPackage(name=name, pkg_id=pkg_id, version=ver, source=source))

    if not parsed:
        return None

    q_low = " ".join(re.sub(r"[^a-z0-9+._\s-]", " ", query.lower()).split())

    def _score(pkg: WingetPackage) -> tuple[float, int]:
        n_low = pkg.name.lower()
        id_low = pkg.pkg_id.lower()
        src_bonus = 1 if pkg.source.lower() == "winget" else 0
        if n_low == q_low or id_low == q_low:
            return (200.0, src_bonus)
        if id_low.endswith(f".{q_low}"):
            return (180.0, src_bonus)
        if n_low.startswith(q_low + " "):
            return (150.0, src_bonus)
        return (float(fuzz.WRatio(q_low, n_low)), src_bonus)

    return max(parsed, key=_score)


def _default_winget_search(query: str) -> tuple[int, str, str]:
    res = subprocess.run(
        ["winget", "search", query, "--source", "winget", "--accept-source-agreements"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        timeout=15.0,
    )
    return res.returncode, res.stdout or "", res.stderr or ""


def _default_winget_install(pkg_id: str) -> tuple[int, str, str]:
    res = subprocess.run(
        [
            "winget",
            "install",
            "--id",
            pkg_id,
            "--exact",
            "--silent",
            "--accept-package-agreements",
            "--accept-source-agreements",
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        timeout=300.0,
    )
    return res.returncode, res.stdout or "", res.stderr or ""


class InstallerManager:
    """Confirmed winget app search and background silent installer."""

    def __init__(
        self,
        *,
        search_fn: Callable[[str], tuple[int, str, str]] = _default_winget_search,
        install_fn: Callable[[str], tuple[int, str, str]] = _default_winget_install,
        on_complete: Callable[[str], None] | None = None,
        network: ConnectivityTracker | None = None,
        async_install: bool = True,
    ) -> None:
        self._search_fn = search_fn
        self._install_fn = install_fn
        self._on_complete = on_complete
        self._network = network or default_network
        self._async_install = async_install
        self._active_threads: list[threading.Thread] = []

    def set_complete_callback(self, on_complete: Callable[[str], None]) -> None:
        self._on_complete = on_complete

    def install_app(
        self,
        name: str = "",
        pkg_id: str = "",
        confirmed: bool = False,
    ) -> ToolResult:
        """Search winget, confirm package install with exact 'yes', then run silently in background."""
        if self._network.is_currently_offline():
            return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)

        clean_name = (name or "").strip()
        clean_id = (pkg_id or "").strip()

        if not confirmed:
            if not clean_name and not clean_id:
                return ToolResult(
                    reply="Which app would you like me to install, boss?",
                    followup=PendingInteraction(
                        kind="slot_fill",
                        tool_name="install_app",
                        missing_param="name",
                        partial_args={},
                    ),
                )
            try:
                rc, out, err = self._search_fn(clean_name or clean_id)
            except FileNotFoundError:
                return ToolResult(reply="Winget isn't available on this PC, boss.", success=False)
            except Exception as exc:
                low = str(exc).lower()
                if any(tok in low for tok in ("network", "connection", "offline", "resolve")):
                    self._network.mark_offline(str(exc))
                    return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)
                return ToolResult(reply=f"Winget search failed, boss: {exc}", success=False)

            comb = f"{out}\n{err}".lower()
            if rc != 0 and any(tok in comb for tok in ("internet", "network", "resolve", "0x80072ee7")):
                self._network.mark_offline(comb[:120])
                return ToolResult(reply="I'm offline, boss", success=False, keep_boss=True)

            pkg = parse_winget_search_output(out, clean_name or clean_id)
            if pkg is None:
                return ToolResult(
                    reply=f"I couldn't find {clean_name or clean_id} in winget, boss.",
                    success=False,
                )

            return ToolResult(
                reply=f"Install {pkg.name}, boss? Say yes to confirm",
                followup=PendingInteraction(
                    kind="confirm",
                    tool_name="install_app",
                    partial_args={"name": pkg.name, "pkg_id": pkg.pkg_id},
                    expires_at=time.monotonic() + _INSTALL_CONFIRM_TIMEOUT_S,
                    max_reasks=0,
                ),
                keep_boss=True,
                data={"pkg_id": pkg.pkg_id, "name": pkg.name},
            )

        target_id = clean_id or clean_name
        display = clean_name or target_id

        def _worker() -> None:
            try:
                rc, _out, err = self._install_fn(target_id)
                if rc == 0:
                    msg = f"Finished installing {display}."
                else:
                    logger.warning("winget install %s exited rc=%d: %s", target_id, rc, err[:200])
                    msg = f"Failed to install {display}, exit code {rc}."
            except Exception as exc:
                logger.warning("winget install %s errored: %s", target_id, exc)
                msg = f"Failed to install {display}: {exc}"
            if self._on_complete is not None:
                try:
                    self._on_complete(msg)
                except Exception:
                    pass

        if self._async_install:
            t = threading.Thread(target=_worker, name=f"JarviceWinget-{target_id}", daemon=True)
            self._active_threads.append(t)
            t.start()
            return ToolResult(
                reply=f"Installing {display} in the background. I'll let you know when it finishes.",
                data={"pkg_id": target_id, "name": display, "started": True},
            )

        _worker()
        return ToolResult(
            reply=f"Finished installing {display}.",
            data={"pkg_id": target_id, "name": display, "started": True},
        )


def register_installer_tools(registry: ToolRegistry, manager: InstallerManager) -> None:
    """Register Phase 4 winget installer tool onto the whitelisted registry."""
    registry.register(
        ToolSpec(
            name="install_app",
            description="Search winget and install a verified package silently after spoken confirmation.",
            handler=manager.install_app,
            param_types={"name": str, "pkg_id": str, "confirmed": bool},
        )
    )
