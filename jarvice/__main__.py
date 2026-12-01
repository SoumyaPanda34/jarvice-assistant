"""Allow running Jarvice via `python -m jarvice`."""

from jarvice.main import main

if __name__ == "__main__":
    raise SystemExit(main())
