# SPDX-License-Identifier: Apache-2.0
"""Remove a deleted branch's DeepGEMM dispatch cache from shared storage."""

import json
import os
import sys
from pathlib import Path

# The isolated entry point uses only the checked-in component directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_deepgemm_dispatch import delete_branch


def main():
    if os.environ["GITHUB_EVENT_NAME"] != "delete":
        raise ValueError("expected a deletion event")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    delete_branch(event)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        print("::error::DeepGEMM branch cache cleanup failed", file=sys.stderr)
        raise SystemExit(2) from None
