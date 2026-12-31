# SPDX-License-Identifier: Apache-2.0
"""Portable native JIT directories, publication boundaries and relocation."""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import operator_cache as cache
import operator_snapshot as snap
import publish_operator_snapshot as writer
import snapshot_pod as pod

NATIVE = (snap.Triton, snap.FlashInfer, snap.TileLang)
ALL = "deepgemm,rtc,triton,flashinfer,tilelang"
BOARD = "ZW-M890P"
SDK = "2.2.2-abcdef"
IMAGE = "sha256:" + "a" * 64
INVOCATION = "c" * 32


def build(op):
    value = SDK + "\n" + (f"1.0+{op.name}\n" if op.package else "")
    return value + (IMAGE + "\n" if op is snap.FlashInfer else "")


def fixture(root, op, i, payload=b"data"):
    if op is snap.Triton:
        key = chr(ord("A") + i) * 52
    elif op is snap.FlashInfer:
        key = f".cache/flashinfer/0.6.18/89/cached_ops/group_{i}"
    else:
        key = f"0.1.12_ppu/linux-x86_64/kernels/{i:064x}"
    folder = root / "cache" / key
    folder.mkdir(parents=True)
    if op is snap.Triton:
        (folder / "a.hgbin").write_bytes(payload)
        (folder / "a.cubin").symlink_to("a.hgbin")
        (folder / "a.json").write_text(json.dumps({"cache_dir": str(folder)}))
        children = {name: str(folder / name) for name in ("a.hgbin", "a.json")}
        (folder / "__grp__a.json").write_text(json.dumps({"child_paths": children}))
    elif op is snap.FlashInfer:
        (folder / "build.ninja").write_text(f"build {folder}/a.so: link a.o\n")
        (folder / "a.so").write_bytes(payload)
    else:
        (folder / "executable.so").write_bytes(payload)
        (folder / "params.pkl").write_bytes(b"never deserialize")
    return key


class NativeCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "operators"
        for mock in (
            patch.object(cache, "runtime_build", side_effect=build),
            patch.dict(os.environ, PPU_CI_BOARD=BOARD, PPU_CI_FLASHINFER_IMAGE=IMAGE),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def store(self, op):
        return cache.store_for(self.root / op.name, build(op), BOARD, op)

    def prepare(self, parent, op):
        with patch.object(os, "access", side_effect=lambda path, mode: mode != os.W_OK):
            cache.seed_shared(self.root / op.name, parent, parent / "baseline", op)

    def test_cold_start_with_only_a_read_only_operator_parent(self):
        self.root.mkdir()
        for op in cache.operators(ALL):
            with self.subTest(op=op.name):
                private = self.base / op.name
                baseline = private / "baseline"
                with (
                    patch.object(os, "access", return_value=True),
                    self.assertRaises(PermissionError),
                ):
                    cache.seed_shared(self.root / op.name, private, baseline, op)
                self.assertFalse(baseline.exists())
                self.prepare(private, op)
                self.assertEqual((baseline / "BUILD").read_text(), build(op))
                self.assertEqual((baseline / "CURRENT").read_text(), "")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cold_delta_relocation_incremental_publication_and_rollback(self):
        self.root.mkdir()
        for op in NATIVE:
            with self.subTest(op=op.name):
                root = self.base / op.name
                store = self.store(op)
                cold = root / "cold"
                self.prepare(cold, op)
                key = fixture(cold, op, 1)
                export = root / "export"
                cache.export_delta(cold, export, cold / "baseline", op)
                cache.publish_shared(export, self.root / op.name, BOARD, op)
                initial = snap.current(store)
                self.assertEqual(
                    store.relative_to(self.root).parts,
                    (op.name, "v1", SDK, "1.0+" + op.name, BOARD)
                    + (("images", IMAGE[7:]) if op is snap.FlashInfer else ()),
                )
                warm = root / "warm"
                self.prepare(warm, op)
                group = warm / "cache" / key
                if op is snap.Triton:
                    self.assertEqual(os.readlink(group / "a.cubin"), "a.hgbin")
                    self.assertEqual(
                        json.loads((group / "a.json").read_bytes())["cache_dir"],
                        str(group),
                    )
                    paths = json.loads((group / "__grp__a.json").read_bytes())[
                        "child_paths"
                    ]
                    self.assertEqual(paths["a.hgbin"], str(group / "a.hgbin"))
                    self.assertEqual(
                        json.loads((store / "current/links.json").read_bytes()),
                        {key + "/a.cubin": "a.hgbin"},
                    )
                elif op is snap.FlashInfer:
                    self.assertIn(str(group), (group / "build.ninja").read_text())
                else:
                    self.assertEqual(
                        (group / "params.pkl").read_bytes(), b"never deserialize"
                    )
                delta = root / "delta"
                cache.export_delta(warm, delta, warm / "baseline", op)
                self.assertFalse(delta.exists())
                new = fixture(warm, op, 2)
                cache.export_delta(warm, delta, warm / "baseline", op)
                self.assertEqual(set(writer.inspect_input(delta, op)), {new})
                second = writer.publish(store, delta, op)
                self.assertEqual(writer.publish(store, delta, op), second)
                old, entries = snap.manifest(store, initial, op)
                latest, updated = snap.manifest(store, second, op)
                self.assertEqual(set(updated), {key, new})
                name = next(n for n in entries[key] if not n.endswith(".cubin"))
                self.assertTrue((old / key / name).samefile(latest / key / name))
                self.assertEqual(snap.restore(store, root / "later", op), 2)
                writer.rollback(store, initial, op)
                self.assertEqual(snap.restore(store, root / "rolled", op), 1)
                self.assertFalse((root / "rolled/cache" / new).exists())
                self.assertFalse(
                    cache.store_for(
                        self.root / op.name, build(op), "OAM-810E", op
                    ).exists()
                )

    def test_pod_path_never_reuses_another_invocations_files(self):
        def allocate(rank):
            return Path(
                subprocess.check_output(
                    [
                        "bash",
                        "-euc",
                        'source "$1/worker.sh"; _deepgemm_private_workdir "$2" "$3"',
                        "test",
                        Path(__file__).resolve().parent,
                        self.base,
                        rank,
                    ],
                    text=True,
                ).strip()
            )

        primary = allocate("0")
        self.assertEqual(primary, self.base / "worker-0")
        self.assertNotEqual(allocate("0"), primary)
        self.assertNotEqual(allocate("1"), primary)
        self.assertNotEqual(allocate(""), primary)
        primary.rmdir()
        self.assertEqual(allocate("0"), primary)
        primary.rmdir()
        primary.symlink_to(self.base)
        self.assertNotEqual(allocate("0"), primary)
        self.assertTrue(primary.is_symlink())

    def test_flashinfer_uses_verified_image_for_restore_and_publish(self):
        op = snap.FlashInfer
        root = self.root / op.name
        source = self.base / "export"
        key = fixture(source, op, 1)
        (source / "BUILD").write_text(build(op))
        other = "sha256:" + "b" * 64
        with self.assertRaisesRegex(ValueError, "verified runtime"):
            cache.export_store(source, root, BOARD, op, image=other)
        with self.assertRaisesRegex(ValueError, "pinned runtime"):
            snap.namespace(root, SDK, "1.0+flashinfer", BOARD, op)
        store = cache.export_store(source, root, BOARD, op, image=IMAGE)
        writer.publish(store, source, op)
        other_store = cache.store_for(root, build(op).replace(IMAGE, other), BOARD, op)
        self.assertNotEqual(store, other_store)
        with patch.object(
            cache, "runtime_build", return_value=build(op).replace(IMAGE, other)
        ):
            private = self.base / "new-image"
            self.prepare(private, op)
            self.assertFalse((private / "cache" / key).exists())
            self.assertEqual((private / "baseline/CURRENT").read_text(), "")
            fixture(private, op, 1, b"new image")
            delta = self.base / "new-build"
            cache.export_delta(private, delta, private / "baseline", op)
            writer.publish(other_store, delta, op)
        self.assertEqual((store / "current/cache" / key / "a.so").read_bytes(), b"data")
        self.assertEqual(
            (other_store / "current/cache" / key / "a.so").read_bytes(), b"new image"
        )

    def test_flashinfer_bootstraps_only_a_matching_verified_offline_seed(self):
        op = snap.FlashInfer
        store = self.store(op)
        legacy = store.parent.parent
        source = self.base / "offline"
        key = fixture(source, op, 1)
        writer.publish(legacy, source, op)
        index = legacy / "current/manifest.json"
        seed = legacy / "current/seed.json"
        record = dict(
            image=IMAGE,
            operator=op.name,
            sdk=SDK,
            version="1.0+flashinfer",
            board=BOARD,
            manifest_sha256=snap.digest(index),
        )
        # An unlabelled legacy delta cannot be attributed to this image.
        self.assertIsNone(snap.flashinfer_seed(store))
        for field in (
            "image",
            "board",
            "sdk",
            "version",
            "operator",
            "manifest_sha256",
        ):
            seed.write_text(json.dumps({**record, field: "unknown"}))
            self.assertIsNone(snap.flashinfer_seed(store))
        seed.write_text(json.dumps(dict(record, manifest_sha256="0" * 64)))
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            self.prepare(self.base / "bad", op)
        self.assertFalse((self.base / "bad/baseline/BUILD").exists())
        seed.write_text(json.dumps(record))
        worker = self.base / "worker"
        self.prepare(worker, op)
        self.assertEqual((worker / "baseline/CURRENT").read_text(), key)
        new = fixture(worker, op, 2)
        delta = self.base / "delta"
        cache.export_delta(worker, delta, worker / "baseline", op)
        self.assertEqual(set(writer.inspect_input(delta, op)), {new})
        writer.publish(store, delta, op)
        self.assertEqual(
            set(snap.restore_entries(store, self.base / "hot", op)), {key, new}
        )
        self.assertEqual(snap.digest(index), record["manifest_sha256"])
        self.assertFalse((legacy / "current/cache" / new).exists())
        self.assertFalse(
            (legacy / "current/cache" / key / "a.so").samefile(
                store / "current/cache" / key / "a.so"
            )
        )

    def test_flashinfer_partial_module_can_finish_on_a_later_worker(self):
        op = snap.FlashInfer
        store = self.store(op)
        self.root.mkdir()
        cold = self.base / "cold"
        self.prepare(cold, op)
        key = fixture(cold, op, 1)
        binary = cold / "cache" / key / "a.so"
        binary.unlink()
        delta = self.base / "partial"
        cache.export_delta(cold, delta, cold / "baseline", op)
        self.assertFalse(delta.exists())
        with self.assertRaisesRegex(ValueError, "no kernels"):
            writer.publish(store, cold, op)

        binary.symlink_to("build.ninja")
        cache.export_delta(cold, delta, cold / "baseline", op)
        self.assertFalse(delta.exists())
        binary.unlink()
        binary.touch()
        good = fixture(cold, op, 2)
        generated = key.replace("cached_ops", "generated")
        (cold / "cache" / generated).mkdir(parents=True)
        (cold / "cache" / generated / "a.cu").write_text("source")
        cache.export_delta(cold, delta, cold / "baseline", op)
        self.assertEqual(set(writer.inspect_input(delta, op)), {good, generated})
        writer.publish(store, delta, op)

        second = self.base / "second"
        self.prepare(second, op)
        self.assertEqual(fixture(second, op, 1), key)
        complete = self.base / "complete"
        cache.export_delta(second, complete, second / "baseline", op)
        self.assertEqual(set(writer.inspect_input(complete, op)), {key})
        writer.publish(store, complete, op)
        self.prepare(self.base / "hot", op)
        self.assertEqual((self.base / "hot/cache" / key / "a.so").read_bytes(), b"data")

    def test_flashinfer_repairs_only_unfinished_legacy_modules(self):
        op = snap.FlashInfer
        store = self.store(op)
        seed = self.base / "seed"
        key = fixture(seed, op, 1)
        good = fixture(seed, op, 2)
        initial = writer.publish(store, seed, op)
        # Reproduce an offline revision recorded before Ninja finished linking.
        old = store / "snapshots" / initial
        index = old / "manifest.json"
        entries = json.loads(index.read_bytes())
        del entries[key]["a.so"]
        (old / "cache" / key / "a.so").unlink()
        index.write_text(json.dumps(entries))
        private = self.base / "worker"
        self.prepare(private, op)
        self.assertEqual((private / "baseline/CURRENT").read_text(), good)
        (private / "cache" / key / "a.so").write_bytes(b"linked")
        delta = self.base / "delta"
        cache.export_delta(private, delta, private / "baseline", op)
        batch = writer.Batch(store, op)
        batch.add(delta)
        self.assertEqual(set(batch.entries), {key})
        revision = writer.commit(batch, skip_unchanged=True)
        self.assertNotEqual(initial, revision)
        self.assertIsNone(writer.commit(batch, skip_unchanged=True))
        self.assertFalse((old / "cache" / key / "a.so").exists())
        self.assertTrue(
            (old / "cache" / good / "a.so").samefile(
                store / "current/cache" / good / "a.so"
            )
        )
        hot = self.base / "hot"
        self.prepare(hot, op)
        self.assertEqual((hot / "cache" / key / "a.so").read_bytes(), b"linked")
        cache.export_delta(hot, self.base / "redundant", hot / "baseline", op)
        self.assertFalse((self.base / "redundant").exists())

    def test_flashinfer_preserves_build_times_through_all_three_copies(self):
        self.root.mkdir()
        op = snap.FlashInfer
        private = self.base / "worker-0/flashinfer"
        self.prepare(private, op)
        key = fixture(private, op, 1)
        folder = private / "cache" / key
        for name in ("a.o", ".ninja_log", ".ninja_deps"):
            (folder / name).write_bytes(b"data")
        times = {}
        for i, path in enumerate(sorted(folder.iterdir())):
            ns = 1700000000123456789 + i * 100000001
            os.utime(path, ns=(ns, ns))
            times[path.name] = path.stat().st_mtime_ns
        delta = self.base / "export"
        cache.export_delta(private, delta, private / "baseline", op)
        store = self.store(op)
        writer.publish(store, delta, op)
        shutil.rmtree(private)
        self.prepare(private, op)
        for root in (delta, store / "current", private):
            group = root / "cache" / key
            self.assertEqual(
                {p.name: p.stat().st_mtime_ns for p in group.iterdir()}, times
            )
        self.assertFalse(
            (folder / "a.so").samefile(store / "current/cache" / key / "a.so")
        )

    @unittest.skipUnless(
        shutil.which("ninja") and shutil.which("cc"), "requires Ninja and cc"
    )
    def test_flashinfer_real_ninja_reuses_objects_but_checks_headers_and_flags(self):
        self.check_ninja_reuse(imported=False)

    @unittest.skipUnless(
        shutil.which("ninja") and shutil.which("cc"), "requires Ninja and cc"
    )
    def test_flashinfer_import_restores_original_ninja_identity(self):
        self.check_ninja_reuse(imported=True)

    def check_ninja_reuse(self, *, imported):
        self.root.mkdir()
        op = snap.FlashInfer
        private = self.base / "worker-0/flashinfer"
        self.prepare(private, op)
        alias = self.base / "moved/offline"
        workspace = private / "cache"
        if imported:
            workspace.mkdir(parents=True, exist_ok=True)
            (alias / "native").mkdir(parents=True)
            workspace = alias / "native/flashinfer"
            workspace.mkdir()
        key = ".cache/flashinfer/0.6.18/89/cached_ops/mod"
        folder = workspace / key
        folder.mkdir(parents=True)
        header = self.base / "input.h"
        header.write_text("#define VALUE 1\n")
        source = self.base / "kernel.c"
        source.write_text('#include "input.h"\nint f(void) {return VALUE;}\n')
        spec = folder / "build.ninja"
        spec.write_text(f"""rule compile
  command = cc -fPIC -MMD -MF $out.d -c $in -o $out
  depfile = $out.d
  deps = gcc
rule link
  command = cc -shared $in -o $out
build {folder}/mod.o: compile {source}
build {folder}/mod.so: link {folder}/mod.o
default {folder}/mod.so
""")

        def ninja(*args):
            return subprocess.check_output(["ninja", *args], cwd=folder, text=True)

        ninja()
        original_mtime = (folder / "mod.o").stat().st_mtime_ns
        if imported:
            (private / "cache").rmdir()
            workspace.rename(private / "cache")
        delta = self.base / "export"
        cache.export_delta(private, delta, private / "baseline", op)
        writer.publish(self.store(op), delta, op)
        shutil.rmtree(private)
        if imported:
            shutil.rmtree(alias / "native")
            obj = self.store(op) / "current/cache" / key / "mod.o"
            # A transfer rewrote the object's timestamp but kept its content.
            os.utime(obj, ns=(original_mtime + 1000000000,) * 2)
            private = self.base / "moved/worker-0"
            with patch.dict(os.environ, PPU_CI_FLASHINFER_ALIAS_ROOT=str(alias)):
                self.prepare(private, op)
                # Another concurrent worker must not claim or replace this alias.
                other = self.base / "moved/worker-1"
                self.prepare(other, op)
                self.assertFalse((other / "USE_BUILD_PATH").exists())
                self.assertIn(
                    str(other), (other / "cache" / key / "build.ninja").read_text()
                )
            self.assertTrue((private / "USE_BUILD_PATH").is_file())
            (private / "cache").rename(workspace)
            # The SDK canonicalizes all output paths on each invocation.
            self.assertEqual(workspace.resolve(), workspace)
            canonical = spec.read_text().replace(str(folder), str(folder.resolve()))
            self.assertEqual(spec.read_text(), canonical)
            self.assertEqual((folder / "mod.o").stat().st_mtime_ns, original_mtime)
            self.assertEqual(obj.stat().st_mtime_ns, original_mtime + 1000000000)
            self.assertIn("(VALID)", ninja("-t", "deps"))
        else:
            self.prepare(private, op)
        self.assertIn("no work to do", ninja())
        original = spec.read_text()
        spec.write_text(original.replace("-fPIC", "-fPIC -DOTHER"))
        self.assertIn("-DOTHER", ninja("-n"))
        spec.write_text(original)
        header.write_text("#define VALUE 2\n")
        self.assertIn("kernel.c", ninja("-n"))

    def test_flashinfer_unrecognized_or_incomplete_ninja_data(self):
        magic = b"# ninjadeps\n\x04\x00\x00\x00"
        for data in (b"bad", magic + b"\x01", magic + b"\x08" + bytes(11)):
            self.assertEqual(snap.FlashInfer.object_times(data, self.base, {"x.o"}), {})

    def test_concurrent_overlap_conflicts_and_retention(self):
        for op in NATIVE:
            with self.subTest(op=op.name):
                store = self.store(op)
                base = self.base / op.name
                shared = fixture(base / "initial", op, 0)
                writer.publish(store, base / "initial", op)
                old = snap.manifest(store, snap.current(store), op)[1][shared]
                jobs = []
                for n in range(1, 5):
                    job = base / str(n)
                    fixture(job, op, 0, b"keep original")
                    fixture(job, op, n)
                    jobs.append(job)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    revisions = list(
                        pool.map(lambda job: writer.publish(store, job, op), jobs)
                    )
                self.assertEqual(len(set(revisions)), 4)
                self.assertEqual(len(writer.revisions(store / "snapshots")), 3)
                self.assertEqual(snap.restore(store, base / "restored", op), 5)
                self.assertEqual(
                    snap.manifest(store, snap.current(store), op)[1][shared], old
                )

    def test_read_offline_layout_with_launcher_autotune_locks_and_generated_sources(
        self,
    ):
        src = self.base / "warmup"
        for i, name in enumerate(("launcher.so", "group.autotune.json")):
            d = src / "cache" / (chr(65 + i) * 52)
            d.mkdir(parents=True)
            (d / name).write_text("{}")
        writer.publish(self.store(snap.Triton), src, snap.Triton)
        self.assertEqual(
            snap.restore(self.store(snap.Triton), self.base / "tr", snap.Triton), 2
        )
        op = snap.FlashInfer
        src = self.base / "warmup-fi"
        key = fixture(src, op, 1)
        version = (src / "cache" / key).parents[1]
        for name in (
            "cached_ops/tmp/a.lock",
            "flashinfer_jit.log",
            "generated/group_1/a.cu",
        ):
            path = version / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"source" if name.endswith(".cu") else b"")
        writer.publish(self.store(op), src, op)
        self.assertEqual(snap.restore(self.store(op), self.base / "fi", op), 4)

    def test_reject_path_escape_redirected_links_and_bad_index(self):
        for op in NATIVE:
            for key in ("../bad", "/absolute", "a/../../b"):
                with self.assertRaises(ValueError):
                    op.validate(key, {"a.so"})
        op = snap.Triton
        src = self.base / "input"
        key = fixture(src, op, 0)
        alias = src / "cache" / key / "a.cubin"
        alias.unlink()
        alias.symlink_to("../../bad")
        with self.assertRaises(ValueError):
            writer.publish(self.store(op), src, op)
        alias.unlink()
        alias.symlink_to("a.hgbin")
        writer.publish(self.store(op), src, op)
        (self.store(op) / "current/links.json").write_text("{}")
        with self.assertRaises(ValueError):
            snap.restore(self.store(op), self.base / "private", op)
        self.assertFalse((self.base / "private/cache").exists())

    def test_nested_parent_links_and_corruption_disable_restore(self):
        for op in (snap.TileLang, snap.FlashInfer):
            root = self.base / op.name
            k = fixture(root, op, 1)
            store = self.store(op)
            rev = writer.publish(store, root, op)
            group = store / "current/cache" / k
            nested = group.parent
            other = root / "outside"
            nested.rename(other)
            nested.symlink_to(other)
            with self.assertRaises(ValueError):
                snap.restore(store, root / "private", op)
            nested.unlink()
            other.rename(nested)
            binary = next(group.glob("*.so"))
            binary.unlink()
            binary.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                writer.rollback(store, rev, op)
            with self.assertRaises(ValueError):
                snap.restore(store, root / "private", op)
            self.assertFalse((root / "private/cache").exists())

    def test_five_mounts_and_private_worker_overrides_before_import(self):
        plan = dict(root=str(self.root), operators=ALL)
        self.assertEqual(
            set(pod.stores(plan).values()), {self.root / n for n in ALL.split(",")}
        )
        source = self.base / ".ppu-deepgemm-seed"
        source.mkdir()
        (source / "ROOT").write_text(plan["root"])
        (source / "OPERATORS").write_text(ALL)
        env = {
            **os.environ,
            "TMPDIR": str(self.base),
            "PPU_CI_DEEPGEMM_SEED_MODE": "shared",
            "TRITON_CACHE_DIR": "/old",
            "FLASHINFER_WORKSPACE_BASE": "/old",
            "TILELANG_CACHE_DIR": "/old",
        }
        # Missing runtime libraries or an inaccessible store must still isolate every case.
        script = """
source_dir=$PWD
artifact_dir=$PWD/out
cleanup_dirs=()
source "$1/worker.sh"
deepgemm_worker_prepare
test "$TRITON_CACHE_DIR" = "$operator_work/triton/cache"
test "$TILELANG_CACHE_DIR" = "$operator_work/tilelang/cache"
test "$FLASHINFER_WORKSPACE_BASE" = "$operator_work/flashinfer/cache"
test -d "$TILELANG_TMP_DIR"
first=$operator_work
deepgemm_worker_prepare
test "$first" != "$operator_work"
test ! -e "$artifact_dir"
"""
        subprocess.run(
            ["bash", "-euc", script, "test", Path(__file__).resolve().parent],
            cwd=self.base,
            env=env,
            check=True,
        )

    def test_pod_operator_work_and_exports_use_only_their_mount(self):
        stage = self.base / ".ppu-deepgemm-seed"
        stage.mkdir()
        (stage / "POD").touch()
        (stage / "INVOCATION").write_text(INVOCATION + "\n")
        (stage / "IMAGE").write_text(IMAGE + "\n")
        (stage / "ROOT").write_text(str(self.root))
        (stage / "OPERATORS").write_text(ALL + "\n")
        mounts = self.base / "mounts"
        for op in ALL.split(","):
            (mounts / op).mkdir(parents=True)
        component = self.base / "scripts"
        component.mkdir()
        here = Path(__file__).resolve().parent
        for f in ("operator_cache.py", "native_cache.py", "operator_snapshot.py"):
            shutil.copyfile(here / f, component / f)
        (component / "worker.sh").write_text(
            (here / "worker.sh").read_text().replace("/recipe-jit", str(mounts))
        )
        script = """
source_dir=$PWD
artifact_dir=$PWD/out
cleanup_dirs=()
source "$1/worker.sh"
deepgemm_worker_prepare prefill
test "$PPU_CI_FLASHINFER_IMAGE" = "$(cat .ppu-deepgemm-seed/IMAGE)"
test "$cache_export" = "$2/exports/$(cat .ppu-deepgemm-seed/INVOCATION)/rank-2/prefill"
test "$DG_JIT_CACHE_DIR" = "$2/deepgemm/worker-2-prefill"
test "$TRITON_CACHE_DIR" = "$2/triton/worker-2-prefill/cache"
test "$ALIPPU_CONFIG_PATH" = "$2/rtc/worker-2-prefill/config"
test "$FLASHINFER_WORKSPACE_BASE" = "$2/flashinfer/worker-2-prefill/cache"
test "$TILELANG_TMP_DIR" = "$2/tilelang/worker-2-prefill/tmp"
test "${#cleanup_dirs[@]}" = 5
deepgemm_worker_prepare decode
test "$TILELANG_CACHE_DIR" = "$2/tilelang/worker-2-decode/cache"
# A failed attempt left a directory only on the fourth mount.
occupied="$2/flashinfer/worker-2-repeat"
mkdir "$occupied"
touch "$occupied/another-worker"
deepgemm_worker_prepare repeat
name=${operator_work##*/}
test "$name" != worker-2-repeat
test "$FLASHINFER_WORKSPACE_BASE" = "$2/flashinfer/$name/cache"
test -e "$occupied/another-worker"
test "${#cleanup_dirs[@]}" = 15
for op in deepgemm rtc triton flashinfer tilelang; do
    test -d "$2/$op/$name"
    if [[ "$op" != flashinfer ]]; then test ! -e "$2/$op/worker-2-repeat"; fi
done
# A repeated call under the same receipt must invalidate older deltas
# before it runs, even if it later produces no new kernels.
deepgemm_worker_prepare prefill
test "$seed_mode" = shared
test -d "$2/deepgemm/exports/$(cat .ppu-deepgemm-seed/INVOCATION)/rank-2/prefill/.duplicate"
"""
        subprocess.run(
            ["bash", "-euc", script, "test", component, mounts],
            cwd=self.base,
            env={
                **os.environ,
                "PPU_CI_DEEPGEMM_SEED_MODE": "shared_update",
                "PPU_CI_NODE_RANK": "2",
            },
            check=True,
        )
        private = mounts / "deepgemm/worker-2-prefill"
        dest = mounts / f"exports/{INVOCATION}/rank-2/prefill"
        for name in ALL.split(","):
            work = mounts / name / "worker-2-prefill"
            self.assertTrue(work.is_dir())
            self.assertEqual(cache.workspace(private, name), work)
            self.assertEqual(cache.baseline_dir(private, name), work / "baseline")
            self.assertEqual(
                cache.export_dir(private, dest, name),
                mounts / name / f"exports/{INVOCATION}/rank-2/prefill" / name,
            )

    def test_flashinfer_teardown_preserves_workload_status_and_other_exports(self):
        # Run the actual workload wrapper. Replay the exported argv in this
        # process so the runtime build probe uses the same fake SDK as prepare.
        script = r"""
source "$1/worker.sh"
seed_mode=shared_update
operator_work=$PWD/work
cache_export=$PWD/export
flashinfer_relocated=$operator_work/flashinfer
python3() {
    if [[ "$3" == */operator_cache.py ]]; then
        printf '%s\n' "${@:3}" > args
    else
        command python3 "$@"
    fi
}
# BSD mv does not support -T. The target is absent on a successful move.
mv() { [[ ! -e "$4" ]] && command mv "$3" "$4"; }
deepgemm_worker_run -- bash -c "exit $2"
"""
        for failure, status in (
            ("move", 0),
            ("rmdir", 0),
            ("none", 17),
            ("move", 17),
            ("rmdir", 17),
        ):
            with self.subTest(failure=failure, status=status):
                root = self.base / f"{failure}-{status}"
                private = root / "work"
                private.mkdir(parents=True)
                (private / "OPERATORS").write_text("flashinfer,triton")
                for op in (snap.FlashInfer, snap.Triton):
                    baseline = cache.baseline_dir(private, op.name)
                    baseline.mkdir(parents=True)
                    (baseline / "BUILD").write_text(build(op))
                    (baseline / "CURRENT").touch()
                    fixture(private / op.name, op, 1)
                native = private / "offline/native"
                native.mkdir(parents=True)
                workspace = private / "flashinfer/cache"
                workspace.rename(native / "flashinfer")
                if failure == "move":
                    workspace.mkdir()
                    (workspace / "occupied").touch()
                elif failure == "rmdir":
                    (native / "busy").touch()
                result = subprocess.run(
                    [
                        "bash",
                        "-euc",
                        script,
                        "test",
                        Path(__file__).resolve().parent,
                        str(status),
                    ],
                    cwd=root,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, status, result.stderr)
                if failure != "none":
                    self.assertIn("FlashInfer", result.stderr)
                if failure == "move":
                    self.assertTrue((workspace / "occupied").exists())
                    self.assertTrue((native / "flashinfer").is_dir())
                else:
                    self.assertTrue((workspace / ".cache/flashinfer").is_dir())
                    if failure == "rmdir":
                        self.assertTrue((native / "busy").exists())
                    else:
                        self.assertFalse(native.exists())
                args = root / "args"
                if status:
                    self.assertFalse(args.exists())
                    continue
                with patch("sys.argv", args.read_text().splitlines()):
                    cache.main()
                self.assertTrue((root / "export/triton/BUILD").exists())
                self.assertEqual(
                    (root / "export/flashinfer/BUILD").exists(), failure == "rmdir"
                )

    def test_maintenance_combines_only_approved_exports_by_namespace(self):
        plan = dict(
            root=str(self.root),
            operators=ALL,
            tier="light_perf",
            run="12-1",
            eligible=True,
            cases=[
                [BOARD, "model", 0, "prefill", INVOCATION, IMAGE],
                [BOARD, "model", 0, "decode", INVOCATION, IMAGE],
            ],
        )
        bases = pod.scratch_paths(plan)
        writable = {root / "v1" for root in pod.stores(plan).values()}
        for i, case in enumerate(("prefill", "decode", "unapproved")):
            (
                bases[snap.DeepGEMM]
                / BOARD
                / f"model/exports/{INVOCATION}/rank-0"
                / case
            ).mkdir(parents=True)
            for op in NATIVE:
                delta = (
                    bases[op]
                    / BOARD
                    / f"model/exports/{INVOCATION}/rank-0"
                    / case
                    / op.name
                )
                fixture(delta, op, i)
                (delta / "BUILD").write_text(build(op))
        with patch.object(os, "access", side_effect=lambda p, m: Path(p) in writable):
            pod.publish(plan)
            # A second run captured the same deltas before these commits.
            with (
                patch.object(writer, "verify") as verify,
                patch.object(snap, "triton_links") as links,
                patch.object(writer, "select") as select,
            ):
                pod.publish(plan)
                verify.assert_not_called()
                links.assert_not_called()
                select.assert_not_called()
        for op in NATIVE:
            store = self.store(op)
            self.assertEqual(writer.revisions(store / "snapshots"), ["v000000000001"])
            self.assertEqual(snap.restore(store, self.base / "result" / op.name, op), 2)
        for base in bases.values():
            pod.clean_tier(base.parent.parent, base)
            self.assertFalse(base.exists())

    def test_maintenance_overlaps_two_operators_and_isolates_commit_failure(self):
        plan = dict(
            root=str(self.root),
            operators=ALL,
            tier="fast_sanity",
            run="12-1",
            eligible=True,
            cases=[[BOARD, "model", 0, "", INVOCATION, IMAGE]],
        )
        bases = pod.scratch_paths(plan)
        writable = {root / "v1" for root in pod.stores(plan).values()}
        (bases[snap.DeepGEMM] / BOARD / f"model/exports/{INVOCATION}/rank-0").mkdir(
            parents=True
        )
        for op in NATIVE:
            delta = bases[op] / BOARD / f"model/exports/{INVOCATION}/rank-0" / op.name
            fixture(delta, op, 0)
            (delta / "BUILD").write_text(build(op))

        # The first two commits must overlap even if one of them fails.
        barrier = threading.Barrier(2, timeout=5)
        commit = writer.commit

        def synchronize(batch, **kwargs):
            if batch.op in (snap.Triton, snap.FlashInfer):
                barrier.wait()
            if batch.op is snap.FlashInfer:
                raise OSError("unavailable store")
            return commit(batch, **kwargs)

        with (
            patch.object(os, "access", side_effect=lambda p, m: Path(p) in writable),
            patch.object(pod, "ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool,
            patch.object(writer, "commit", side_effect=synchronize),
            self.assertRaisesRegex(ValueError, "incomplete publication"),
        ):
            pod.publish(plan)
        pool.assert_called_once_with(max_workers=2)
        self.assertFalse(self.store(snap.FlashInfer).exists())
        for op in (snap.Triton, snap.TileLang):
            self.assertEqual(snap.restore(self.store(op), self.base / op.name, op), 1)

    def test_native_delta_skips_incomplete_keys_and_counts_only_exported_keys(self):
        self.root.mkdir()
        for op, filename in (
            (snap.Triton, "launcher.so"),
            (snap.TileLang, "params.pkl"),
            (snap.FlashInfer, "kernel.o"),
        ):
            with self.subTest(op=op.name):
                private = self.base / op.name
                self.prepare(private, op)
                bad = fixture(private, op, 1)
                (private / "cache" / bad / filename).write_bytes(b"")
                delta = private / "export"
                with patch("builtins.print") as log:
                    cache.export_delta(private, delta, private / "baseline", op)
                log.assert_any_call(f"{op.label} shared export_keys=0", flush=True)
                self.assertFalse(delta.exists())
                good = fixture(private, op, 2)
                with patch("builtins.print") as log:
                    cache.export_delta(private, delta, private / "baseline", op)
                log.assert_any_call(f"{op.label} shared export_keys=1", flush=True)
                self.assertEqual(set(writer.inspect_input(delta, op)), {good})
                self.assertFalse((delta / "cache" / bad).exists())

    def test_triton_delta_rejects_broken_groups_without_losing_valid_aliases(self):
        self.root.mkdir()
        op = snap.Triton
        private = self.base / "worker"
        self.prepare(private, op)
        good, missing, invalid, redirected = (fixture(private, op, i) for i in range(4))
        src = private / "cache"
        (src / missing / "a.json").unlink()  # still listed in child_paths
        (src / invalid / "a.json").write_text("{")
        alias = src / redirected / "a.cubin"
        alias.unlink()
        alias.symlink_to(src / good / "a.hgbin")
        delta = self.base / "export"
        cache.export_delta(private, delta, private / "baseline", op)
        self.assertEqual(set(writer.inspect_input(delta, op)), {good})
        self.assertEqual(os.readlink(delta / "cache" / good / "a.cubin"), "a.hgbin")

    def test_native_delta_skips_a_vanished_file_but_propagates_storage_errors(self):
        self.root.mkdir()
        op = snap.TileLang
        private = self.base / "worker"
        self.prepare(private, op)
        gone, good = (fixture(private, op, i) for i in range(2))
        delta = self.base / "export"
        copy = snap.copy_artifact

        def disappear(src, dst, files, operator):
            if src.parent.name == Path(gone).name and src.name == "params.pkl":
                src.unlink()
            copy(src, dst, files, operator)

        with (
            patch.object(snap, "copy_artifact", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            cache.export_delta(private, delta, private / "baseline", op)
        self.assertFalse(delta.exists())
        with patch.object(snap, "copy_artifact", side_effect=disappear):
            cache.export_delta(private, delta, private / "baseline", op)
        self.assertEqual(set(writer.inspect_input(delta, op)), {good})

    def test_unknown_group_child_cannot_poison_an_active_revision(self):
        op = snap.Triton
        root = self.base / "input"
        key = fixture(root, op, 1)
        store = self.store(op)
        rev = writer.publish(store, root, op)
        group = root / "cache" / key / "__grp__a.json"
        group.write_text(
            json.dumps({"child_paths": {"../outside": "/old/cache/outside"}})
        )
        with self.assertRaises(ValueError):
            writer.publish(store, root, op)
        self.assertEqual(snap.current(store), rev)
        self.assertEqual(snap.restore(store, self.base / "copy", op), 1)
