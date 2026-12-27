"""Allow `python -m sentinel` invocation."""

from sentinel.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
