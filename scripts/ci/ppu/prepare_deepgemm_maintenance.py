# SPDX-License-Identifier: Apache-2.0
"""Select the trusted, digest-pinned default image independently of the test image."""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_cluster_config import CONFIG_NAME, load_settings, staging_root
from recipe_image import resolve_target


def main():
    settings = load_settings(
        staging_root(Path(".ppu-infra")) / CONFIG_NAME,
        os.environ["PPU_CI_K8S_CONFIG_SHA256"],
    )
    image = resolve_target({**os.environ, **settings})
    if not image.get("expected_digest"):
        raise ValueError("Maintenance requires a pinned runtime")
    logs = tempfile.mkdtemp(prefix="dg-maintenance-", dir=os.environ["RUNNER_TEMP"])
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        for key, value in (("image", image["pull_ref"]), ("logs", logs)):
            print(f"::add-mask::{value}")
            print(f"{key}={value}", file=out)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError):
        raise SystemExit(
            "Unable to prepare operator cache maintenance runtime"
        ) from None
