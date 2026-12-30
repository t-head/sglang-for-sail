# SPDX-License-Identifier: Apache-2.0
"""One-time, fail-closed repair of the five verified initial snapshot imports."""

import hashlib
import json
import os
import re
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

REVISION = "v000000000001"
TARGET = "snapshots/" + REVISION
ROOT_FILE = Path(".cache-component/inspection-root")
ROOT_SHA = "7ff911dcddc8d776d197296d1fb8ced0430b4541eda269dcbd6b7abcedc6d384"
EXPECTED = {
    "deepgemm": {
        "entries": 21634,
        "sha256": {
            "manifest.json": "4ac96bd94f7771ba4fab25629e27568c60a6aeed967c66bb4d459af9b77488ec",
            "seed.json": "e84ce93e65639d8dd8ef1eeb6b4e6097c3b79ca81de0c11d7fd39651de85475a",
        },
        "store_sha": "2e818ef6d7c1ea6ddb32359270846764b9bf04b475ee0db83294d93d48133544",
    },
    "rtc": {
        "entries": 159,
        "sha256": {
            "manifest.json": "880c465534e6b504b962294d270cdccfadbe6196d384c518eb0b8933678a56f8",
            "seed.json": "d06e3d8dbe0e1f779ed0edb067f013e9396d645f50ba48173600fe7c2c69135d",
        },
        "store_sha": "946194e67af39a07d9be612e67081f8b70eee26f107d0c891af877f69f4ef2d8",
    },
    "triton": {
        "entries": 9176,
        "sha256": {
            "manifest.json": "0b6b7f60fc33f45b4724d90d6b851d448f166beb793c40b21ebb824f787c4254",
            "seed.json": "bb66297899f3704fff24cee56ae00f5c49a4c2a37f9f7d63e9a5b7e651527dee",
            "links.json": "ec051a0386dde68e5cadded1fc3c17627f6091484f5ed7a457544689949a37d5",
        },
        "store_sha": "45643d318e85903767145d2d1238acb951f0e7ac3f4b04eb374afa8a8cece754",
    },
    "flashinfer": {
        "entries": 25,
        "sha256": {
            "manifest.json": "14834be699b9059fc08ba90017d9685b63dde36d3986648c578536a81ed33ddf",
            "seed.json": "f94831c016ddb5a4e80d5430e2e52e9e94a6c79eb5fc0668f422bf53d8c11b20",
        },
        "store_sha": "77b4a4348149df3073e3acaf354b07bd9fae798d4569a60c49520cc5fc44be00",
    },
    "tilelang": {
        "entries": 9,
        "sha256": {
            "manifest.json": "0f0e4459ba7b95be7498bd2e4a856f64675a86ba066607de82d2b77b08e61674",
            "seed.json": "cc0af246a6f937a16d43e55804f505593b4e7ece10b7378752f69cc53b367a90",
        },
        "store_sha": "a95bc8bab92b1bfbf4d4c4b063ee298e6fe7f7fc41ce91eabbdf8e128830c40b",
    },
}


def check(value, reason):
    if not value:
        raise ValueError(reason)


def signature(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def configured_root():
    root = Path(ROOT_FILE.read_text().strip())
    check(signature(root) == ROOT_SHA, "unexpected operator root")
    return root


def approved_store(root, name, relative):
    check(signature(relative) == EXPECTED[name]["store_sha"], "wrong import")
    return root / relative


def mounts(logs, job):
    check(re.fullmatch("[a-z0-9-]+", job), "unexpected job name")
    text = (logs / job / "monitor.log").read_text(errors="replace")
    records = re.findall(r"IMPORT_READY ([a-z]+) ([a-zA-Z0-9+._/-]{1,220})", text)
    root = configured_root()
    stores = {name: approved_store(root, name, rel) for name, rel in records}
    check(stores.keys() == EXPECTED.keys(), "incomplete preflight")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print("volumes=" + ",".join(f"{p}:{p}:rw" for p in stores.values()), file=out)
    print("Validated all five imports and selected only their board directories")


def directory(path):
    check(
        stat.S_ISDIR(path.lstat().st_mode) and path.resolve() == path,
        "invalid directory",
    )
    return path


def checked_file(path, checksum):
    check(stat.S_ISREG(path.lstat().st_mode), "unexpected file type")
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == checksum, "checksum mismatch")
    return data


def missing(path, target):
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    check(os.readlink(path) == target, "conflicting link")
    return False


def inspect(store, op, snap, aliases, pointers):
    name = op.name
    info = EXPECTED[name]
    versions = directory(store / "snapshots")
    check([p.name for p in versions.iterdir()] == [REVISION], "unexpected revisions")
    rev = directory(versions / REVISION)
    check(not os.path.lexists(rev / ".pending"), "pending import")
    cache = directory(rev / "cache")
    docs = {p: json.loads(checked_file(rev / p, h)) for p, h in info["sha256"].items()}
    keys = docs["manifest.json"]
    links = docs.get("links.json", {})
    check(len(keys) == info["entries"], "wrong entry count")
    pointer = store / "current"
    inactive = missing(pointer, TARGET)

    def verify(item):
        key, files = item
        op.validate(key, files)
        folder = snap.entry_dir(cache, op, key)
        todo = []
        linked = 0
        for filename, digest in files.items():
            path = folder / filename
            target = links.get(key + "/" + filename)
            if target is None:
                checked_file(path, digest)
            else:
                check(
                    name == "triton"
                    and path.suffix == ".cubin"
                    and target == path.with_suffix(".hgbin").name
                    and files.get(target) == digest,
                    "invalid alias",
                )
                if missing(path, target):
                    todo.append((path, target))
                linked += 1
        return len(files), linked, todo

    count = linked = 0
    before = len(aliases)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for files, links_seen, todo in pool.map(verify, keys.items()):
            count += files
            linked += links_seen
            aliases.extend(todo)
    check(
        count == docs["seed.json"]["entries"] and linked == len(links),
        "incomplete import",
    )
    if inactive:
        pointers.append((pointer, TARGET))
    else:
        check(len(aliases) == before, "refuse to modify active snapshot")
    print(
        "IMPORT_CHECK",
        name,
        count - linked,
        len(aliases) - before,
        int(inactive),
        flush=True,
    )


def create(links):
    for path, target in links:
        # O_EXCL semantics. Never replace a path, even after a concurrent change.
        path.symlink_to(target)
        check(os.readlink(path) == target and path.exists(), "invalid result")


def run(mode, root, impl):
    check(mode in ("preflight", "apply", "verify"), "invalid mode")
    snap = impl.snapshot
    directory(root)
    check(not os.access(root, os.W_OK), "root must remain read-only")
    stores = {}
    for name in EXPECTED:
        op = snap.OPERATORS[name]
        store = impl.store_for(root / name, impl.runtime_build(op), "ZW-M890P", op)
        relative = store.relative_to(root)
        directory(approved_store(root, name, relative))
        check(os.access(store, os.W_OK) == (mode == "apply"), "bad board mount")
        stores[name] = store

    pointers, aliases = [], []
    with ExitStack() as locks:
        for store in stores.values():
            guard = store / ".publishing"
            if mode == "apply":
                guard.mkdir(mode=0o700)
                locks.callback(guard.rmdir)
            else:
                check(not os.path.lexists(guard), "publisher active")
        for name, store in stores.items():
            inspect(store, snap.OPERATORS[name], snap, aliases, pointers)
        if mode == "preflight":
            for name, store in stores.items():
                print("IMPORT_READY", name, store.relative_to(root), flush=True)
            return
        if mode == "apply":
            create(aliases)
        else:
            check(not pointers and not aliases, "missing links after repair")
        for name, store in stores.items():
            snap.manifest(store, REVISION, snap.OPERATORS[name])
        if mode == "apply":
            create(pointers)
        for store in stores.values():
            check(snap.current(store) == REVISION, "unexpected current")
    print("IMPORT_DONE", mode, len(aliases), len(pointers), flush=True)


def main():
    mode = sys.argv[1]
    if mode == "mounts":
        mounts(Path(sys.argv[2]), sys.argv[3])
        return
    if mode == "report":
        job = sys.argv[3]
        check(re.fullmatch("[a-z0-9-]+", job), "invalid job")
        text = (Path(sys.argv[2]) / job / "monitor.log").read_text(errors="replace")
        for name, n, a, p in re.findall(
            r"IMPORT_CHECK ([a-z]+) ([0-9]{1,6}) ([0-9]{1,5}) ([01])", text
        ):
            if name in EXPECTED:
                print(
                    f"{name} verified_files={n} missing_aliases={a} missing_pointer={p}"
                )
        events = re.findall(r"IMPORT_DONE (apply|verify) ([0-9]{1,5}) ([0-5])", text)
        for phase, aliases, pointers in events:
            print(f"{phase} successful, aliases={aliases} pointers={pointers}")
        check(
            any(phase == sys.argv[4] for phase, _, _ in events), "incomplete operation"
        )
        return
    sys.path.insert(0, str(Path(".cache-component/scripts/ci/ppu/deepgemm").resolve()))
    import operator_cache as impl

    run(mode, configured_root(), impl)


if __name__ == "__main__":
    main()
