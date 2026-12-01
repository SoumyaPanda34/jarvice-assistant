"""PyInstaller entry point for Jarvice Lite.

Shared by dist\\Jarvice\\Jarvice.exe (console) and dist\\Jarvice\\JarviceTray.exe (windowed, no console).
JarviceTray.exe always behaves as ``Jarvice.exe --background``.
"""

import os
import sys

from jarvice.main import main

if __name__ == "__main__":
    args = sys.argv[1:]
    exe_name = os.path.basename(sys.executable).lower()
    if exe_name == "jarvicetray.exe" and "--background" not in args:
        args.insert(0, "--background")
    sys.exit(main(args))
