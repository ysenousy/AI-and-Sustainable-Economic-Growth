"""Allow `python -m aise ...`."""

from .cli import main

raise SystemExit(main())
