import argparse
import base64
import csv
import hashlib
import importlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from email.parser import Parser
from importlib import metadata
from pathlib import Path

BUILD_TARGETS = {"sglang", "sgl-kernel", "sglang-kernel"}
COMPAT_ADDITIONS = {"sailify", "blake3", "sgl-router"}
PINNED_ADDITIONS = {
    "sailify": "1.0.0",
    "blake3": "1.0.0",
    "sgl-eval": "0.1.2",
    "math-verify": "0.9.0",
    "latex2sympy2-extended": "1.11.0",
    "antlr4-python3-runtime": "4.9.3",
    "editdistance": "0.8.1",
    "sgl-router": "0.1.0",
    # Built from a pinned triton-lang/triton revision in build_and_test.sh;
    # PyPI publishes a different project under this name.
    "triton-kernels": "1.0.0",
}
# The release runtime predates these v1.0.1 requirements. Only replace an
# installed distribution if its version falls outside the framework constraint.
RECIPE_RUNTIME = {
    "meteorjson": (">=3.13.0,<4", "3.13.0"),
    "sgl-deepseek-recipe": ("==0.2.3", "0.2.3"),
    "urllib3": (">=2.3", "2.8.1"),
    "xgrammar": ("==0.2.9", "0.2.9"),
}
# Pinned additions built from git revisions instead of PyPI releases.
GIT_SOURCED_ADDITIONS = {"sailify", "triton-kernels"}
SAIL_ALIASES = {
    "deep-gemm-for-sail": "deep-gemm",
    "flash-attention-for-sail": "flash-attn",
    "flashinfer-for-sail": "flashinfer-python",
    "flashmla-for-sail": "flash-mla",
    "torch-for-sail": "torch",
    "triton-for-sail": "triton",
}
PLATFORM_PACKAGES = {
    "acext",
    "torch",
    "torchvision",
    "torchaudio",
    "torchao",
    "torch-memory-saver",
    "triton",
    "deep-gemm",
    "deep-ep",
    "flash-attn",
    "flash-attn-3",
    "flash-attn-4",
    "flash-mla",
    "flashinfer-python",
}

MXFP_MODULE = "triton_kernels/numerics_details/mxfp.py"


def verify_sail_kernel_wheel(wheel_dir):
    """Reject a SAIL artifact that only works with an image's legacy overlay."""
    wheels = sorted(wheel_dir.glob("sglang_kernel-*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"Expected one sglang-kernel wheel in {wheel_dir}")
    wheel = wheels[0]
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        records = [name for name in names if name.endswith(".dist-info/RECORD")]
        if MXFP_MODULE not in names or len(records) != 1:
            raise ValueError(f"SAIL wheel lacks its triton_kernels payload: {wheel}")
        entries = {
            row[0]: row[1:]
            for row in csv.reader(archive.read(records[0]).decode().splitlines())
            if row
        }
        for name in names:
            if not name.startswith("triton_kernels/") or not name.endswith(".py"):
                continue
            payload = archive.read(name)
            digest = (
                base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
                .decode()
                .rstrip("=")
            )
            if (name == MXFP_MODULE and not payload) or entries.get(name) != [
                f"sha256={digest}",
                str(len(payload)),
            ]:
                raise ValueError(f"Invalid vendored Python payload/RECORD: {name}")
    return wheel


def verify_installed_triton_kernels():
    """Require the imported MXFP4 implementation to belong to the new wheel."""
    dist = metadata.distribution("sglang-kernel")
    files = {str(path): path for path in dist.files or ()}
    recorded = files.get(MXFP_MODULE)
    if recorded is None or recorded.hash is None or recorded.hash.mode != "sha256":
        raise ValueError("Installed sglang-kernel does not own triton_kernels")
    module = importlib.import_module("triton_kernels.numerics_details.mxfp")
    path = Path(module.__file__).resolve(strict=True)
    if path != Path(dist.locate_file(recorded)).resolve(strict=True):
        raise ValueError(f"triton_kernels is shadowed by an external overlay: {path}")
    digest = (
        base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
        .decode()
        .rstrip("=")
    )
    if digest != recorded.hash.value or not callable(
        getattr(module, "downcast_to_mxfp", None)
    ):
        raise ValueError(f"Invalid installed MXFP4 quantization module: {path}")
    return path


def normalize_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def snapshot():
    packages = {}
    for dist in metadata.distributions():
        name = normalize_name(dist.metadata["Name"])
        if name not in packages:
            packages[name] = {
                "version": dist.version,
                "record": hashlib.sha256(
                    (dist.read_text("RECORD") or "").encode()
                ).hexdigest(),
            }
    return packages


def recipe_additions(packages):
    from packaging.specifiers import SpecifierSet

    # The SAIL kernel now owns triton_kernels. A second distribution would
    # overwrite its MXFP4 implementation with a different Triton revision.
    plan = {
        k: v
        for k, v in PINNED_ADDITIONS.items()
        if k != "triton-kernels" and k not in packages
    }
    for name, (constraint, pin) in RECIPE_RUNTIME.items():
        if name not in packages or not SpecifierSet(constraint).contains(
            packages[name]["version"], prereleases=True
        ):
            plan[name] = pin
    return plan


def validate_evaluators(packages, *, recipe=False):
    for name, version in PINNED_ADDITIONS.items():
        if recipe and name == "triton-kernels":
            continue
        if name in COMPAT_ADDITIONS or name not in packages:
            continue
        installed = packages[name]["version"]
        if installed != version:
            raise ValueError(
                f"Preinstalled {name}=={installed} does not match required "
                f"{name}=={version}; refusing to replace it."
            )


def missing_wheels(wheel_dir, packages, *, recipe=False):
    if not wheel_dir.is_dir():
        raise ValueError(f"Wheel directory does not exist: {wheel_dir}")
    available = {}
    for path in wheel_dir.resolve().glob("*.whl"):
        match = re.fullmatch(
            r"([^-]+)-([^-]+)-(?:[0-9][^-]*-)?[^-]+-[^-]+-[^-]+\.whl", path.name
        )
        if path.is_file() and match:
            key = (normalize_name(match[1]), match[2])
            available.setdefault(key, []).append(path)
    selected = []
    planned = (
        recipe_additions(packages)
        if recipe
        else {k: v for k, v in PINNED_ADDITIONS.items() if k not in packages}
    )
    for name, version in planned.items():
        matches = available.get((name, version), [])
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one wheel for {name}=={version} in {wheel_dir}; "
                f"found {len(matches)}."
            )
        selected.append(str(matches[0]))
    return selected


def is_platform_package(name):
    return (
        name in PLATFORM_PACKAGES
        or name in SAIL_ALIASES
        or name.startswith(("nvidia-", "cuda-"))
        or name.endswith("-for-sail")
    )


def read_wheel(path):
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version

    name, version, _, _ = parse_wheel_filename(path.name)
    with zipfile.ZipFile(path) as archive:
        # Vendored packages can carry their own nested .dist-info directories.
        # Only the top-level metadata describes the wheel being installed.
        entries = [
            n
            for n in archive.namelist()
            if n.endswith(".dist-info/METADATA") and n.count("/") == 1
        ]
        if len(entries) != 1:
            raise ValueError(f"Expected one METADATA entry in {path}")
        message = Parser().parsestr(archive.read(entries[0]).decode("utf-8"))
    if (
        normalize_name(message["Name"]) != name
        or Version(message["Version"]) != version
    ):
        raise ValueError(f"Wheel filename and metadata disagree: {path}")
    return message


def wheel_inventory(wheel_dir):
    wheels = {}
    for path in sorted(wheel_dir.glob("*.whl")):
        message = read_wheel(path)
        name = normalize_name(message["Name"])
        if name in wheels:
            raise ValueError(f"Multiple wheels for {name} in {wheel_dir}")
        wheels[name] = (path.resolve(), message)
    return wheels


def walk_dev_sail(root, load):
    from packaging.markers import default_environment
    from packaging.requirements import Requirement

    if "dev-sail" not in {
        normalize_name(extra) for extra in root.get_all("Provides-Extra", [])
    }:
        raise ValueError("The built SGLang wheel does not provide dev_sail")
    pending = [(Requirement("sglang[dev_sail]"), False)]
    pending.extend(
        # runtime_base supplies blake3 with a lower bound. The legacy installer
        # still pins it when the base image lacks the package.
        (Requirement(f"{n}=={v}"), False)
        for n, v in PINNED_ADDITIONS.items()
        if n != "blake3"
    )
    visited = set()
    environment = default_environment()
    while pending:
        requirement, strict = pending.pop()
        name = normalize_name(requirement.name)
        # Validate ordinary dependencies transitively without an upgrade allowlist.
        strict = strict or (name != "sglang" and not is_platform_package(name))
        if requirement.url:
            raise ValueError(f"Direct URL dependency is not supported: {requirement}")
        message = root if name == "sglang" else load(name, requirement, strict)
        if message is None:
            continue
        extras = {"", *(normalize_name(extra) for extra in requirement.extras)}
        for extra in sorted(extras):
            if (name, extra, strict) in visited:
                continue
            visited.add((name, extra, strict))
            for value in message.get_all("Requires-Dist", []):
                child = Requirement(value)
                if child.marker is None or child.marker.evaluate(
                    {**environment, "extra": extra}
                ):
                    child.marker = None
                    pending.append((child, strict))


def dev_sail_wheels(wheel_dir):
    built = wheel_inventory(wheel_dir)
    if "sglang" not in built:
        raise ValueError("Missing built SGLang wheel")
    return built["sglang"][1], wheel_inventory(wheel_dir / "runtime-deps")


def collect_dev_sail(wheel_dir):
    from packaging.requirements import Requirement

    root, wheels = dev_sail_wheels(wheel_dir)
    seen = set()
    while True:
        state = tuple(sorted((name, m["Version"]) for name, (_, m) in wheels.items()))
        if state in seen:
            raise ValueError("Offline dependency selection did not converge")
        seen.add(state)
        constraints = {}
        needed = set()

        def load(name, requirement, strict):
            if is_platform_package(name):
                return None
            if name in BUILD_TARGETS:
                raise ValueError(
                    f"Unexpected dependency on built package: {requirement}"
                )
            constraints.setdefault(name, set()).add(str(requirement))
            if name not in wheels:
                needed.add(name)
                return None
            message = wheels[name][1]
            if not requirement.specifier.contains(message["Version"], prereleases=True):
                needed.add(name)
                return None
            return message

        walk_dev_sail(root, load)
        if not needed:
            return
        requirements = sorted({r for name in needed for r in constraints[name]})
        with tempfile.TemporaryDirectory(dir=wheel_dir / "runtime-deps") as directory:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--index-url",
                    "https://pypi.org/simple",
                    "--no-deps",
                    "--no-build-isolation",
                    "--wheel-dir",
                    directory,
                    *requirements,
                ],
                check=True,
            )
            candidates = wheel_inventory(Path(directory))
            if candidates.keys() != needed:
                raise ValueError(
                    f"Expected exactly one replacement wheel for {sorted(needed)}"
                )
            for name in needed:
                path, message = candidates[name]
                for value in constraints[name]:
                    if not Requirement(value).specifier.contains(
                        message["Version"], prereleases=True
                    ):
                        raise ValueError(
                            f"Offline wheel {path.name} does not satisfy {value}"
                        )
            for name in sorted(needed):
                path, _ = candidates[name]
                if name in wheels:
                    wheels[name][0].unlink()
                path.replace(wheel_dir / "runtime-deps" / path.name)
        _, wheels = dev_sail_wheels(wheel_dir)


def missing_dev_sail(wheel_dir, packages, *, upgrade_all=False):
    from packaging.version import Version

    if upgrade_all:
        from packaging.utils import parse_wheel_filename

        selected = {}
        for path in sorted((wheel_dir / "runtime-deps").glob("*.whl")):
            name, version, _, _ = parse_wheel_filename(path.name)
            if (
                is_platform_package(name)
                or name in BUILD_TARGETS
                or (name == "sailify" and name in packages)
            ):
                continue
            if name not in packages or Version(packages[name]["version"]) != version:
                selected[name] = path.resolve(), str(version)
        return selected

    from packaging.requirements import Requirement

    root, wheels = dev_sail_wheels(wheel_dir)
    distributions = {}
    for dist in metadata.distributions():
        distributions.setdefault(normalize_name(dist.metadata["Name"]), dist.metadata)
    previous_constraints = {}
    previous_state = None
    seen = set()

    # Aggregate constraints and revisit the graph to discard replaced metadata.
    while True:
        constraints = {}
        candidates = {}
        selected = {}
        errors = []

        def load(name, requirement, strict):
            constraints.setdefault(name, set()).add(str(requirement))
            if is_platform_package(name):
                actual = SAIL_ALIASES.get(name, name)
                if actual not in packages:
                    errors.append(
                        f"Runtime image must preinstall {actual} for {requirement}"
                    )
                elif strict and not requirement.specifier.contains(
                    packages[actual]["version"], prereleases=True
                ):
                    errors.append(
                        f"Preinstalled {actual}=={packages[actual]['version']} "
                        f"does not satisfy {requirement}; update the runtime image."
                    )
                return None
            if name in BUILD_TARGETS:
                raise ValueError(
                    f"Unexpected dependency on built package: {requirement}"
                )
            if name in candidates:
                return candidates[name]
            requirements = {
                *previous_constraints.get(name, ()),
                str(requirement),
            }
            if name in packages and (
                name == "sailify"
                or all(
                    Requirement(value).specifier.contains(
                        packages[name]["version"], prereleases=True
                    )
                    for value in requirements
                )
            ):
                if name not in distributions:
                    raise ValueError(f"Missing installed metadata for {name}")
                message = distributions[name]
            elif name in wheels:
                path, message = wheels[name]
                selected[name] = path, message["Version"]
            else:
                message = None
                errors.append(f"Offline wheelhouse is missing {requirement}")
            candidates[name] = message
            return message

        walk_dev_sail(root, load)
        state = (
            tuple(sorted((n, tuple(sorted(r))) for n, r in constraints.items())),
            tuple(
                sorted((n, m["Version"] if m else None) for n, m in candidates.items())
            ),
        )
        if state == previous_state:
            # Validate only the final graph, excluding obsolete dependency edges.
            for name, message in candidates.items():
                if message is None or (name == "sailify" and name in packages):
                    continue
                for value in sorted(constraints[name]):
                    if not Requirement(value).specifier.contains(
                        message["Version"], prereleases=True
                    ):
                        origin = (
                            f"Offline wheel {wheels[name][0].name}"
                            if name in selected
                            else f"Preinstalled {name}=={message['Version']}"
                        )
                        errors.append(f"{origin} does not satisfy {value}")
            if errors:
                raise ValueError("\n".join(sorted(set(errors))))
            return selected
        if state in seen:
            raise ValueError("Runtime dependency selection did not converge")
        seen.add(state)
        previous_state = state
        previous_constraints = constraints


def check_snapshots(before, after, additions, *, protected_only=False):
    if protected_only:
        protected = {
            name
            for name in before.keys() | after.keys()
            if is_platform_package(name) or (name == "sailify" and name in before)
        }
        before = {
            name: package for name, package in before.items() if name in protected
        }
        after = {name: package for name, package in after.items() if name in protected}
        additions = {}
    if any(is_platform_package(name) or name in BUILD_TARGETS for name in additions):
        raise ValueError(
            "Dependency additions must not include platform or built packages"
        )
    changed = {}
    for name in before.keys() | after.keys() | additions.keys():
        if name in BUILD_TARGETS:
            continue
        if (
            name in additions
            and after.get(name, {}).get("version") == additions[name]
            and before.get(name, {}).get("version") != additions[name]
            and (name != "sailify" or name not in before)
        ):
            # Allow ordinary dependency version changes from the dev_sail plan.
            continue
        if before.get(name) != after.get(name) or (
            name in additions and after.get(name, {}).get("version") != additions[name]
        ):
            changed[name] = {"before": before.get(name), "after": after.get(name)}
    if changed:
        print("Unexpected dependency changes:", file=sys.stderr)
        print(json.dumps(changed, indent=2, sort_keys=True), file=sys.stderr)
        return 1
    if protected_only:
        print("PPU platform packages and preinstalled sailify are unchanged.")
    else:
        print("Only built packages, planned runtime upgrades and additions changed.")
    return 0


def find_triton_kernels_dir():
    spec = importlib.util.find_spec("triton_kernels")
    if spec is None or not spec.submodule_search_locations:
        return None
    for raw in spec.submodule_search_locations:
        candidate = Path(raw)
        if (
            candidate.is_dir()
            and not candidate.is_symlink()
            and any(candidate.rglob("*.py"))
        ):
            return candidate.resolve(strict=True)
    return None


def backup_triton_kernels(backup_dir):
    source = find_triton_kernels_dir()
    if source is None:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    dest = backup_dir / "triton_kernels"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        source,
        dest,
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    (backup_dir / "meta.json").write_text(
        json.dumps({"target": str(source)}) + "\n", encoding="utf-8"
    )


def restore_triton_kernels(backup_dir):
    meta_path = backup_dir / "meta.json"
    payload_dir = backup_dir / "triton_kernels"
    if not meta_path.is_file() or not payload_dir.is_dir():
        return
    importlib.invalidate_caches()
    if find_triton_kernels_dir() is not None:
        return
    target = Path(json.loads(meta_path.read_text(encoding="utf-8"))["target"])
    if (
        target.name != "triton_kernels"
        or not target.parent.is_dir()
        or target.is_symlink()
    ):
        raise ValueError(
            f"Refusing to restore triton_kernels into invalid path: {target}"
        )
    shutil.copytree(payload_dir, target, symlinks=False, dirs_exist_ok=True)
    importlib.invalidate_caches()
    if find_triton_kernels_dir() is None:
        raise RuntimeError(f"Failed to restore triton_kernels into {target}")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("snapshot")
    capture.add_argument("output", type=Path)
    check = commands.add_parser("check")
    check.add_argument("before", type=Path)
    check.add_argument("after", type=Path)
    check.add_argument("--additions", type=Path)
    check.add_argument(
        "--protected-only",
        action="store_true",
        help="Check only PPU platform packages and preinstalled sailify for changes",
    )
    collect = commands.add_parser("collect-dev-sail")
    collect.add_argument("wheel_dir", type=Path)
    dev_sail = commands.add_parser("missing-dev-sail")
    dev_sail.add_argument("wheel_dir", type=Path)
    dev_sail.add_argument("additions", type=Path)
    verify = commands.add_parser("verify-dev-sail")
    verify.add_argument("wheel_dir", type=Path)
    for command in (dev_sail, verify):
        command.add_argument(
            "--upgrade-all",
            action="store_true",
            help="Select ordinary offline wheels without validating dependency requirements",
        )
    requirements = commands.add_parser("requirements")
    wheels = commands.add_parser("missing-wheels")
    wheels.add_argument("wheel_dir", type=Path)
    for command in (requirements, wheels, check):
        command.add_argument("--recipe", action="store_true")
    sail_wheel = commands.add_parser("check-sail-kernel-wheel")
    sail_wheel.add_argument("wheel_dir", type=Path)
    commands.add_parser("check-triton-kernels")
    backup_tk = commands.add_parser("backup-triton-kernels")
    backup_tk.add_argument("backup_dir", type=Path)
    restore_tk = commands.add_parser("restore-triton-kernels")
    restore_tk.add_argument("backup_dir", type=Path)
    args = parser.parse_args()
    if args.command in ("check-sail-kernel-wheel", "check-triton-kernels"):
        try:
            path = (
                verify_sail_kernel_wheel(args.wheel_dir)
                if args.command == "check-sail-kernel-wheel"
                else verify_installed_triton_kernels()
            )
        except (ValueError, ImportError, OSError, zipfile.BadZipFile) as error:
            print(error, file=sys.stderr)
            return 1
        print(path)
        return 0
    if args.command == "backup-triton-kernels":
        backup_triton_kernels(args.backup_dir)
        return 0
    if args.command == "restore-triton-kernels":
        restore_triton_kernels(args.backup_dir)
        return 0
    if args.command == "snapshot":
        args.output.write_text(json.dumps(snapshot(), indent=2, sort_keys=True) + "\n")
        return 0
    if args.command in ("collect-dev-sail", "missing-dev-sail", "verify-dev-sail"):
        try:
            if args.command == "collect-dev-sail":
                collect_dev_sail(args.wheel_dir)
            else:
                packages = snapshot()
                selected = missing_dev_sail(
                    args.wheel_dir, packages, upgrade_all=args.upgrade_all
                )
                if args.command == "verify-dev-sail":
                    if selected:
                        raise ValueError(
                            "Installed dev_sail dependencies still require changes: "
                            + ", ".join(
                                f"{n}=={v}" for n, (_, v) in sorted(selected.items())
                            )
                        )
                    print("Installed dev_sail dependencies satisfy the wheel metadata.")
                    return 0
                args.additions.write_text(
                    json.dumps({n: v for n, (_, v) in selected.items()}, indent=2)
                    + "\n"
                )
                for path, _ in selected.values():
                    print(path)
        except (ValueError, KeyError, zipfile.BadZipFile) as error:
            print(error, file=sys.stderr)
            return 1
        return 0
    if args.command == "requirements":
        pins = recipe_additions({}) if args.recipe else PINNED_ADDITIONS
        for name, version in pins.items():
            if name not in GIT_SOURCED_ADDITIONS:
                print(f"{name}=={version}")
        return 0
    if args.command == "missing-wheels":
        try:
            packages = snapshot()
            validate_evaluators(packages, recipe=args.recipe)
            lines = missing_wheels(args.wheel_dir, packages, recipe=args.recipe)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        for line in lines:
            print(line)
        return 0

    before = json.loads(args.before.read_text())
    after = json.loads(args.after.read_text())
    additions = {}
    if args.recipe:
        additions = recipe_additions(before)
        # These distributions share the deepseek_recipe import path. Only
        # permit retiring the old one alongside its pinned replacement.
        if "sgl-deepseek-recipe" in additions and "deepseek-recipe" not in after:
            before.pop("deepseek-recipe", None)
    elif not args.protected_only:
        additions = (
            json.loads(args.additions.read_text())
            if args.additions
            else {
                n: v
                for n, v in PINNED_ADDITIONS.items()
                if n not in before and n in after
            }
        )
    try:
        return check_snapshots(
            before, after, additions, protected_only=args.protected_only
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
