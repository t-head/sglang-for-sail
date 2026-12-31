# SPDX-License-Identifier: Apache-2.0
"""Plan isolated worker mounts on CPU. Only the maintenance Pods open the store."""

import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import operator_cache as cache
import operator_snapshot as snapshot

TIERS = {"fast_sanity", "model_sanity", "light_perf", "e2e_perf"}
BOARDS = {"ZW-M890P", "OAM-810E"}
INVOCATION = re.compile("[0-9a-f]{32}")
PLAN = Path(".deepgemm-maintenance.json")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def run_path(root, run, tier, op=snapshot.DeepGEMM):
    # The CPU container has no NAS mount. Check syntax only, never resolve here.
    require(
        re.fullmatch(r"(?:/[A-Za-z0-9_-][A-Za-z0-9_.-]*)+", root),
        "invalid snapshot root",
    )
    require(re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", run), "invalid attempt")
    require(tier in TIERS, "unexpected tier")
    return cache.operator_root(Path(root), op) / ".ci-runs" / run / tier


def case_path(base, board, model):
    require(
        board in BOARDS and re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model),
        "unexpected board or model",
    )
    return base / board / model


def from_env():
    env = os.environ
    return dict(
        root=env["PPU_CI_OPERATOR_CACHE_ROOT"],
        run=env["GITHUB_RUN_ID"] + "-" + env["GITHUB_RUN_ATTEMPT"],
        tier=env["TIER"],
    )


def eligible(env):
    source = env["PPU_CI_SOURCE_SHA"]
    if (
        not re.fullmatch("[0-9a-f]{40}", source)
        or env.get("PPU_CI_EXTERNAL_WHEEL")
        or env.get("PPU_CI_DEEPGEMM_PROTECTED_SHA") != source
    ):
        return False
    event = env["GITHUB_EVENT_NAME"]
    if event == "push":
        return (
            env["GITHUB_REF_PROTECTED"] == "true"
            and env["GITHUB_REF"].startswith("refs/heads/")
            and env["GITHUB_SHA"] == source
        )
    return event in ("schedule", "workflow_dispatch")


def outputs(**fields):
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        for name, value in fields.items():
            require(not re.search(r"[\r\n]", str(value)), "invalid output")
            if name not in ("eligible", "publish"):
                print(f"::add-mask::{value}")
            print(f"{name}={value}", file=out)


def stores(plan):
    root = Path(plan["root"])
    return {
        op: cache.operator_root(root, op) for op in cache.operators(plan["operators"])
    }


def scratch_paths(plan):
    return {
        op: run_path(plan["root"], plan["run"], plan["tier"], op)
        for op in cache.operators(plan["operators"])
    }


def worker_mounts(plan, board, model):
    mounts = []
    for op, base in scratch_paths(plan).items():
        case = case_path(base, board, model)
        mounts.append(f"{case}:/recipe-jit/{op.name}:rw")
        if op is snapshot.FlashInfer and board == "ZW-M890P":
            # FlashInfer resolves paths before writing Ninja commands. Mount
            # only a child of this attempt's writable scratch at the build prefix.
            mounts.append(f"{case}/offline:/tmp/axmerged:rw")
    return ",".join(mounts)


def setup():
    plan = from_env()
    plan["operators"] = os.environ.get("PPU_CI_OPERATOR_CACHES", "deepgemm")
    mounts = [f"{root}/v1:{root}/v1:rw" for root in stores(plan).values()]
    plan["source"] = os.environ["PPU_CI_SOURCE_SHA"]
    plan["eligible"] = eligible(os.environ)
    PLAN.write_text(json.dumps(plan))
    outputs(
        eligible=str(plan["eligible"]).lower(),
        publish_mount=",".join(mounts),
        cleanup_mount=",".join(
            f"{base.parent.parent}:/dg-ci-runs/{op.name}:rw"
            for op, base in scratch_paths(plan).items()
        ),
    )


def approved(plan, matrix, evidence):
    # Use only this attempt's already checked GitHub evidence. Never discover
    # publishable cases by walking worker-controlled directories.
    require(plan["eligible"], "unapproved source")
    tier = plan["tier"]
    attempt = plan["run"].split("-")[1]
    cases = []
    for entry in matrix["include"]:
        model = entry["model"]
        board = entry.get("board", "ZW-M890P")
        case_path(Path("."), board, model)
        record = evidence / f"{tier}-{model}-{attempt}" / "recipe.json"
        if not record.is_file():
            continue
        row = json.loads(snapshot.regular(record).read_bytes())
        invocation = row.get("cache_invocation")
        if not (
            row.get("outcome") == "pass"
            and row.get("source_sha") == plan["source"]
            and row.get("tier") == tier
            and row.get("model") == model
            and row.get("board", "ZW-M890P") == board
            and isinstance(invocation, str)
            and INVOCATION.fullmatch(invocation)
            and re.fullmatch("@sha256:[0-9a-f]{64}", row.get("runtime_image", ""))
        ):
            continue
        count = entry.get("nnodes", 1)
        require(type(count) is int and 0 < count <= 128, "invalid rank count")
        suffixes = [""]
        if tier == "light_perf":
            suffixes = [
                name
                for name in entry["light_perf_case_ids"].split()
                if re.fullmatch("[a-z0-9][a-z0-9_-]{0,127}", name)
                and row.get("case_status", {}).get(name) is True
            ]
        for rank in range(count):
            for name in suffixes:
                cases.append(
                    (board, model, rank, name, invocation, row["runtime_image"][1:])
                )
    return cases


def publish_operator(batches):
    """Publish one library's stores serially and report every failed store."""
    import publish_operator_snapshot as writer

    failed = 0
    for batch in batches.values():
        if not batch.entries:
            continue
        try:
            revision = writer.commit(batch, skip_unchanged=True)
            if revision is None:
                print(f"{batch.op.label} publication skipped (no new keys)", flush=True)
            else:
                print(f"{batch.op.label} publisher verified {revision}", flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            print(
                f"{batch.op.label} publication failed ({type(exc).__name__})",
                flush=True,
            )
            failed += 1
    return failed


def publish(plan):
    import publish_operator_snapshot as writer

    bases = scratch_paths(plan)
    require(
        plan["eligible"]
        and all(not os.access(base, os.W_OK) for base in bases.values()),
        "incorrect publisher permissions",
    )
    roots = stores(plan)
    for root in roots.values():
        require(
            root.resolve() == root
            and not os.access(root, os.W_OK)
            and os.access(root / "v1", os.W_OK),
            "incorrect publisher permissions",
        )
    # Rebuild a large snapshot once per operator, SDK, library and board.
    # Keep the approved case order for overlapping keys within this attempt.
    by_operator = {}
    failed = 0
    for board, model, rank, name, invocation, image in plan["cases"]:
        require(
            type(rank) is int
            and 0 <= rank < 128
            and INVOCATION.fullmatch(invocation)
            and snapshot.IMAGE.fullmatch(image)
            and (not name or re.fullmatch("[a-z0-9][a-z0-9_-]{0,127}", name)),
            "invalid case",
        )
        relative = Path("exports") / invocation / f"rank-{rank}" / name
        # All libraries share the first mount's exclusive reservation. A
        # duplicate worker cannot authorize a previous worker's files.
        slot = case_path(next(iter(bases.values())), board, model) / relative
        if slot.resolve() != slot or not slot.is_dir():
            continue
        try:
            (slot / ".duplicate").lstat()
        except FileNotFoundError:
            pass
        else:
            print("Duplicate operator worker. Skipping ambiguous exports.", flush=True)
            continue
        for op, root in roots.items():
            delta = case_path(bases[op], board, model) / relative / op.name
            if not os.path.lexists(delta / "BUILD"):
                continue
            try:
                require(not os.access(delta, os.W_OK), "unsafe export mount")
                store = cache.export_store(delta, root, board, op, image=image)
                batches = by_operator.setdefault(op, {})
                if store not in batches:
                    batches[store] = writer.Batch(store, op)
                batches[store].add(delta)
            except (OSError, ValueError, RuntimeError) as exc:
                print(
                    f"{op.label} publication skipped ({type(exc).__name__})", flush=True
                )
                failed += 1
    # Bound NAS traffic and wait for all writers before scratch cleanup.
    if by_operator:
        with ThreadPoolExecutor(max_workers=2) as pool:
            failed += sum(pool.map(publish_operator, by_operator.values()))
    require(not failed, "incomplete publication")


def clean(plan, mount=Path("/dg-ci-runs")):
    # This Pod has no writable snapshot mount. Refuse symlinks and remove
    # only the current tier, including outputs of failed or cancelled workers.
    failed = []
    for op, base in scratch_paths(plan).items():
        try:
            clean_tier(mount / op.name, base)
        except (OSError, ValueError, RuntimeError) as exc:
            failed.append(f"{op.name} ({type(exc).__name__})")
    require(not failed, f"operator cache cleanup failed: {', '.join(failed)}")


def clean_tier(mount, base):
    target = mount / base.parent.name / base.name
    require(
        mount.resolve() == mount
        and target.resolve() == target
        and shutil.rmtree.avoids_symlink_attacks,
        "unsafe cleanup target",
    )
    if os.path.lexists(target):
        shutil.rmtree(snapshot.directory(target))
    try:
        target.parent.rmdir()
    except (FileNotFoundError, OSError):
        # Other tiers in the same workflow may still be active.
        pass
    require(not os.path.lexists(target), "cleanup incomplete")
    print("Operator cache attempt scratch removed", flush=True)


def main(action):
    if action == "worker":
        plan = from_env()
        plan["operators"] = os.environ.get("PPU_CI_OPERATOR_CACHES", "deepgemm")
        print(worker_mounts(plan, os.environ["PPU_CI_BOARD"], os.environ["MODEL_KEY"]))
    elif action == "setup":
        setup()
    elif action == "approve":
        plan = json.loads(PLAN.read_text())
        require(
            eligible(os.environ) and plan["source"] == os.environ["PPU_CI_SOURCE_SHA"],
            "approval changed",
        )
        plan["cases"] = approved(
            plan, json.loads(os.environ["DG_MODELS"]), Path("evidence")
        )
        PLAN.write_text(json.dumps(plan))
        print(f"Operator cache approved exports: {len(plan['cases'])}")
        outputs(publish=str(bool(plan["cases"])).lower())
    elif action == "publish":
        publish(json.loads(PLAN.read_text()))
    elif action == "clean":
        plan = json.loads(PLAN.read_text())
        require(
            all(not os.access(r / "v1", os.W_OK) for r in stores(plan).values()),
            "writable snapshots during cleanup",
        )
        clean(plan)
    else:
        raise ValueError("unknown role")


if __name__ == "__main__":
    main(sys.argv[1])
