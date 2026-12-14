"""Private per-case evidence for the two-specialization experiment in PR 839."""

import io
import json
import os
import sys
import tempfile
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

runtime = Path(os.environ["PPU_CI_RECIPE_SOURCE_DIR"]) / ".ppu-deepgemm-runtime"
sys.path.insert(0, str(runtime))
from recipe_deepgemm_cache import keys, read_keys  # noqa: E402
from recipe_deepgemm_usage import track_usage  # noqa: E402


def report(kind, **fields):
    print(
        "PPU_CI_REFRESH " + json.dumps({"kind": kind, **fields}),
        file=sys.stderr,
        flush=True,
    )


@contextmanager
def trace(kind, name, n, k):
    cache = Path(os.environ["DG_JIT_CACHE_DIR"])
    before = keys(cache)
    with tempfile.TemporaryDirectory() as tmp:
        hits = Path(tmp) / "hits.json"
        # The observer also prints a whole-worker counter. Keep this window's
        # measurements labelled separately; file observation works across ranks.
        messages = io.StringIO()
        observer = track_usage(cache, hits)
        with redirect_stdout(messages):
            observer.__enter__()
        try:
            yield
        finally:
            with redirect_stdout(messages):
                observer.__exit__(None, None, None)
        report(
            kind,
            name=name,
            n=n,
            k=k,
            opened=sorted(read_keys(hits)) if hits.exists() else None,
            created=sorted(keys(cache) - before),
        )


def inventory(stage, output, tier):
    scopes = (
        sorted(p.name for p in stage.iterdir() if (p / "MODE").is_file())
        if tier == "light_perf"
        else [""]
    )
    for scope in scopes:
        baseline, export = stage / scope, output / scope
        manifest = export / "USED"
        report(
            "snapshot",
            case=scope or "fast_sanity",
            restored=sorted(keys(baseline)) if baseline.is_dir() else [],
            selected=sorted(read_keys(manifest)) if manifest.is_file() else None,
            incoming=sorted(keys(export)) if export.is_dir() else [],
        )


if __name__ == "__main__":
    inventory(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
