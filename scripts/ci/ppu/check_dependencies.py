import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from email.parser import Parser
from importlib import metadata
from pathlib import Path

BUILD_TARGETS = {"sglang", "sgl-kernel", "sglang-kernel"}
PINNED_ADDITIONS = {
    "sailify": "1.0.0",
    "sgl-eval": "0.1.2",
    "math-verify": "0.9.0",
    "latex2sympy2-extended": "1.11.0",
    "antlr4-python3-runtime": "4.9.3",
    "editdistance": "0.8.1",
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


def validate_evaluators(packages):
    for name, version in PINNED_ADDITIONS.items():
        if name == "sailify" or name not in packages:
            continue
        installed = packages[name]["version"]
        if installed != version:
            raise ValueError(
                f"Preinstalled {name}=={installed} does not match required "
                f"{name}=={version}; refusing to replace it."
            )


def missing_wheels(wheel_dir, packages):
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
    for name, version in PINNED_ADDITIONS.items():
        if name in packages:
            continue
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
        or name.startswith(("nvidia-", "cuda-"))
        or name.endswith("-for-sail")
    )


def wheel_inventory(wheel_dir):
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version

    wheels = {}
    for path in sorted(wheel_dir.glob("*.whl")):
        name, version, _, _ = parse_wheel_filename(path.name)
        with zipfile.ZipFile(path) as archive:
            entries = [
                entry
                for entry in archive.namelist()
                if entry.endswith(".dist-info/METADATA") and entry.count("/") == 1
            ]
            if len(entries) != 1:
                raise ValueError(f"Expected one top-level METADATA entry in {path}")
            message = Parser().parsestr(archive.read(entries[0]).decode("utf-8"))
        if (
            normalize_name(message["Name"]) != name
            or Version(message["Version"]) != version
        ):
            raise ValueError(f"Wheel filename and metadata disagree: {path}")
        if name in wheels:
            raise ValueError(f"Multiple wheels for {name} in {wheel_dir}")
        wheels[name] = path.resolve(), message
    return wheels


def walk_dev_sail(root, load):
    from packaging.markers import default_environment
    from packaging.requirements import Requirement

    extras = {normalize_name(extra) for extra in root.get_all("Provides-Extra", [])}
    if not {"all-sail", "test"} <= extras:
        raise ValueError("The built SGLang wheel must provide all_sail and test")
    pending = [Requirement("sglang[all_sail,test]")]
    pending.extend(
        Requirement(f"{name}=={version}") for name, version in PINNED_ADDITIONS.items()
    )
    visited = set()
    environment = default_environment()
    while pending:
        requirement = pending.pop()
        name = normalize_name(requirement.name)
        if requirement.url:
            raise ValueError(f"Direct URL dependency is not supported: {requirement}")
        message = root if name == "sglang" else load(name, requirement)
        if message is None:
            continue
        for extra in sorted(
            {"", *(normalize_name(extra) for extra in requirement.extras)}
        ):
            if (name, extra) in visited:
                continue
            visited.add((name, extra))
            for value in message.get_all("Requires-Dist", []):
                child = Requirement(value)
                if child.marker is None or child.marker.evaluate(
                    {**environment, "extra": extra}
                ):
                    child.marker = None
                    pending.append(child)


def collect_dev_sail(wheel_dir):
    from packaging.requirements import Requirement

    built = wheel_inventory(wheel_dir)
    if "sglang" not in built:
        raise ValueError("Missing built SGLang wheel")
    root = built["sglang"][1]
    runtime_dir = wheel_dir / "runtime-deps"
    runtime_dir.mkdir(exist_ok=True)
    seen = set()
    while True:
        wheels = wheel_inventory(runtime_dir)
        state = tuple(
            (name, message["Version"]) for name, (_, message) in sorted(wheels.items())
        )
        if state in seen:
            raise ValueError("Offline dependency selection did not converge")
        seen.add(state)
        constraints = {}
        needed = set()

        def load(name, requirement):
            # Platform wheels belong to the release image, never to public PyPI.
            if is_platform_package(name):
                return None
            if name in BUILD_TARGETS:
                raise ValueError(
                    f"Unexpected dependency on built package: {requirement}"
                )
            constraints.setdefault(name, set()).add(str(requirement))
            if name not in wheels or not requirement.specifier.contains(
                wheels[name][1]["Version"], prereleases=True
            ):
                needed.add(name)
                return None
            return wheels[name][1]

        walk_dev_sail(root, load)
        if not needed:
            return
        requirements = sorted({value for name in needed for value in constraints[name]})
        with tempfile.TemporaryDirectory(dir=runtime_dir) as directory:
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
                raise ValueError(f"Expected exactly one wheel for {sorted(needed)}")
            for name in needed:
                path, message = candidates[name]
                if any(
                    not Requirement(value).specifier.contains(
                        message["Version"], prereleases=True
                    )
                    for value in constraints[name]
                ):
                    raise ValueError(
                        f"Offline wheel {path.name} does not satisfy {sorted(constraints[name])}"
                    )
            for name in sorted(needed):
                path, _ = candidates[name]
                if name in wheels:
                    wheels[name][0].unlink()
                path.replace(runtime_dir / path.name)


def missing_dev_sail(wheel_dir, packages):
    from packaging.version import Version

    selected = []
    for name, (path, message) in wheel_inventory(wheel_dir / "runtime-deps").items():
        if (
            is_platform_package(name)
            or name in BUILD_TARGETS
            or (name == "sailify" and name in packages)
        ):
            continue
        if name not in packages or Version(packages[name]["version"]) != Version(
            message["Version"]
        ):
            selected.append(str(path))
    return selected


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("snapshot")
    capture.add_argument("output", type=Path)
    check = commands.add_parser("check")
    check.add_argument("before", type=Path)
    check.add_argument("after", type=Path)
    check.add_argument("--protected-only", action="store_true")
    for name in ("collect-dev-sail", "missing-dev-sail"):
        command = commands.add_parser(name)
        command.add_argument("wheel_dir", type=Path)
    commands.add_parser("requirements")
    wheels = commands.add_parser("missing-wheels")
    wheels.add_argument("wheel_dir", type=Path)
    args = parser.parse_args()
    if args.command == "snapshot":
        args.output.write_text(json.dumps(snapshot(), indent=2, sort_keys=True) + "\n")
        return 0
    if args.command in ("collect-dev-sail", "missing-dev-sail"):
        try:
            if args.command == "collect-dev-sail":
                collect_dev_sail(args.wheel_dir)
            else:
                for path in missing_dev_sail(args.wheel_dir, snapshot()):
                    print(path)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
            print(error, file=sys.stderr)
            return 1
        return 0
    if args.command == "requirements":
        for name, version in PINNED_ADDITIONS.items():
            if name != "sailify":
                print(f"{name}=={version}")
        return 0
    if args.command == "missing-wheels":
        try:
            packages = snapshot()
            validate_evaluators(packages)
            lines = missing_wheels(args.wheel_dir, packages)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        for line in lines:
            print(line)
        return 0

    before = json.loads(args.before.read_text())
    after = json.loads(args.after.read_text())
    if args.protected_only:
        protected = {
            name
            for name in before.keys() | after.keys()
            if is_platform_package(name) or (name == "sailify" and name in before)
        }
        before = {name: value for name, value in before.items() if name in protected}
        after = {name: value for name, value in after.items() if name in protected}
    changed = {
        name: {"before": before.get(name), "after": after.get(name)}
        for name in before.keys() | after.keys()
        if name not in BUILD_TARGETS
        and not (
            name not in before
            and name in PINNED_ADDITIONS
            and after[name]["version"] == PINNED_ADDITIONS[name]
        )
        and before.get(name) != after.get(name)
    }
    if changed:
        print("Unexpected dependency changes:", file=sys.stderr)
        print(json.dumps(changed, indent=2, sort_keys=True), file=sys.stderr)
        return 1
    if args.protected_only:
        print("PPU platform packages and preinstalled sailify are unchanged.")
    else:
        print("All preinstalled dependencies other than build targets are unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
