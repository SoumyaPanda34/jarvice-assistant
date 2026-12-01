"""Jarvice tray launcher for running from source without a console: pythonw.exe JarviceTray.pyw [--background]."""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from jarvice.main import main  # noqa: E402

args = sys.argv[1:]
if "--background" not in args:
    args.insert(0, "--background")
raise SystemExit(main(args))
