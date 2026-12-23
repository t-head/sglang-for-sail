# SPDX-License-Identifier: Apache-2.0
"""Keep CPU tests independent of checked-in serving recipes and golden values."""

import atexit
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import ppu_recipe
import recipe_cluster_diagnostics
import recipe_publish
import recipe_runner
import recipe_select
from recipe_test_catalog import populate


def _materialize_catalog():
    # Only install serving YAML inside the temporary repository. The real repo
    # rejects serving recipes anywhere outside its canonical recipes directory.
    workspace = tempfile.TemporaryDirectory(prefix="ppu-recipe-tests-")
    atexit.register(workspace.cleanup)
    root = Path(workspace.name).resolve()
    source = Path(__file__).resolve().parent / "fixtures"
    for template in (source / "test").rglob("*"):
        if not template.is_file():
            continue
        dest = root / template.relative_to(source)
        if template.name.endswith(".yaml.in"):
            dest = dest.with_suffix("")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(template, dest)
    # The runner detects the benchmark module from the checkout before
    # trying to import sglang (unavailable in the CPU-only test environment).
    benchmark = Path("python/sglang/benchmark/serving.py")
    (root / benchmark).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(recipe_runner.REPO_ROOT / benchmark, root / benchmark)
    populate(root)
    return root


ROOT = _materialize_catalog()


@contextmanager
def use_catalog(root=ROOT):
    """Resolve test recipes, policies and golden files from the same tree."""
    ppu = root / "test/ppu"
    with (
        patch.multiple(
            ppu_recipe,
            REPO_ROOT=root,
            DEFAULT_RECIPES_ROOT=ppu / "recipes",
            DEFAULT_POLICY_ROOT=ppu / "policy",
            DEFAULT_MATRIX_DOC=ppu / "README.md",
            DEFAULT_AUTHORING_DOC=ppu / "AUTHORING.md",
        ),
        patch.multiple(
            recipe_select,
            REPO_ROOT=root,
            DEFAULT_POLICY_ROOT=ppu / "policy",
            _BASE_DEFAULT_POLICY_ROOT=ppu / "policy",
        ),
        patch.object(recipe_runner, "REPO_ROOT", root),
        patch.object(recipe_publish, "MODEL_POLICY_ROOT", ppu / "policy/models"),
        patch.object(
            recipe_cluster_diagnostics, "MODEL_POLICY_ROOT", ppu / "policy/models"
        ),
    ):
        yield root
