"""Allow ``python -m mdv6`` to behave exactly like the ``mdv6`` console script."""

from __future__ import annotations

from mdv6.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
