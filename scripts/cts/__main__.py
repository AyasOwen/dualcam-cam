#!/usr/bin/env python3
"""Allow running `python3 -m cts ...` with scripts/ on PYTHONPATH."""

import os
import sys

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from cts_runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
