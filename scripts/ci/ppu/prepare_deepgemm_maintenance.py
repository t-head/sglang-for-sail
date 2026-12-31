# SPDX-License-Identifier: Apache-2.0
"""Select the trusted, digest-pinned default image independently of the test image."""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_cluster_config import CONFIG_NAME, load_settings, staging_root
from recipe_image import resolve_target


def maintenance_image(env):
    # Never use the caller's test image tag or digest for a writable Pod.
    try:
        image = resolve_target(env)
    except ValueError:
        return None
    return image["pull_ref"] if image["expected_digest"] else None


def main():
    if sys.argv[1:] == ["--check"]:
        # The trusted worker launcher already loaded the pinned private settings.
        raise SystemExit(0 if maintenance_image(os.environ) else 1)
    if sys.argv[1:]:
        raise ValueError("Unsupported maintenance argument")
    settings = load_settings(
        staging_root(Path(".ppu-infra")) / CONFIG_NAME,
        os.environ["PPU_CI_K8S_CONFIG_SHA256"],
    )
    image = maintenance_image({**os.environ, **settings})
    if not image:
        print("::warning::Skipping cache maintenance without a pinned default image")
        return
    logs = tempfile.mkdtemp(prefix="dg-maintenance-", dir=os.environ["RUNNER_TEMP"])
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        for key, value in (("image", image), ("logs", logs)):
            print(f"::add-mask::{value}")
            print(f"{key}={value}", file=out)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError):
        raise SystemExit(
            "Unable to prepare operator cache maintenance runtime"
        ) from None
