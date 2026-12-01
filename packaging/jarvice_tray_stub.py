"""JarviceTray.exe: tiny windowless launcher (stdlib only, ~1-2 MB) for ``Jarvice.exe --background``.

A full second PyInstaller EXE would embed another copy of the whole Python archive (~18 MB). Instead this stub
starts the console build with CREATE_NO_WINDOW (no console window is ever shown; GetConsoleWindow() returns 0 in
the child), waits for it and returns its exit code, so autostart/shortcuts/Quit behave like one app.
"""

import os
import subprocess
import sys

CREATE_NO_WINDOW = 0x08000000


def main() -> int:
    app_dir = os.path.dirname(os.path.abspath(sys.executable))
    target = os.path.join(app_dir, "Jarvice.exe")
    args = sys.argv[1:]
    if "--background" not in args:
        args.insert(0, "--background")
    try:
        proc = subprocess.Popen(
            [target, *args],
            cwd=app_dir,
            creationflags=CREATE_NO_WINDOW,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
    except OSError as exc:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, f"Could not start Jarvice.exe:\n{exc}", "Jarvice", 0x10)
        return 1
    return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
