"""Allow ``python -m seb_9b_v2`` to run the server CLI."""

from .server import main

if __name__ == "__main__":
    raise SystemExit(main())
