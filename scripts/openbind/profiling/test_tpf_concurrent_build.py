"""Exercise CPU masks, private publication and clock validation without CUDA."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_concurrent_build as cb
from scripts.openbind.profiling import tpf_dual_prefix

ENV = dict(
    SLURM_JOB_NUM_NODES="1",
    SLURM_NTASKS="8",
    SLURM_CPUS_PER_TASK="8",
    SLURM_GPUS_ON_NODE="8",
    SLURM_STEP_ID="batch",
    CUDA_VISIBLE_DEVICES="3,1,2,0,4,5,6,7",
)


def example():
    path = cb.rerun.ROOT / "docs/research/profiling/hopper-20261225"
    data = cb._read(path / "tpf-parallel-pipeline.json")
    for k in ("experiment", "manifest_sha256", "job_id"):
        del data[k]
    row = dict(
        version=1,
        job_id=10011,
        **cb.SCOPE,
        allocation_cores=32,
        start_ns=10**13,
        build_start_ns=10**13 + 10**9,
        build_end_ns=10**13 + 107 * 10**9,
        published_ns=10**13 + 108 * 10**9,
        pipeline=data,
    )
    pins = {
        k: v for name in cb.dual.BUILDERS for k, v in data[name]["text_sha256"].items()
    }
    return row, pins


class Placement(unittest.TestCase):
    def test_mask(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        allowed = set(range(16, 80))
        for cpu in allowed:
            folder = root / f"cpu{cpu}" / "topology"
            folder.mkdir(parents=True)
            (folder / "physical_package_id").write_text(str(cpu % 32 // 16))
            (folder / "core_id").write_text(str(cpu % 16))
        slots, count = cb.select(allowed, root)
        self.assertEqual(count, 32)
        self.assertEqual(slots, set(range(16, 80, 4)))
        with self.assertRaises(ValueError):
            cb.select(allowed - {78}, root)
        (folder / "core_id").write_text("1")
        with self.assertRaises(ValueError):
            cb.select(allowed, root)

    def test_narrow_only(self):
        allowed = set(range(64))
        selected = set(range(16))
        with (
            patch.dict(sys.modules),
            patch.dict(os.environ, ENV, clear=True),
            patch.object(cb, "select", return_value=(selected, 32)),
            patch.object(cb.os, "sched_getaffinity", side_effect=[allowed, selected]),
            patch.object(cb.os, "sched_setaffinity") as bind,
        ):
            sys.modules.pop("torch", None)
            self.assertEqual(cb.restrict(), 32)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(os.environ["SLURM_CPUS_PER_TASK"], "8")
            bind.assert_called_once_with(0, selected)
        selected.remove(0)
        selected.add(64)
        with (
            patch.dict(sys.modules),
            patch.dict(os.environ, ENV, clear=True),
            patch.object(cb, "select", return_value=(selected, 32)),
            patch.object(cb.os, "sched_getaffinity", return_value=allowed),
            patch.object(cb.os, "sched_setaffinity") as bind,
        ):
            sys.modules.pop("torch", None)
            with self.assertRaises(ValueError):
                cb.restrict()
            bind.assert_not_called()

    def test_allocation(self):
        for bad in (
            dict(SLURM_JOB_NUM_NODES="2"),
            dict(SLURM_CPUS_PER_TASK="16"),
            dict(SLURM_STEP_ID="0"),
            dict(SLURM_NTASKS="1"),
            dict(SLURM_GPUS_ON_NODE="1"),
            dict(CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,0"),
            dict(CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,GPU-invalid"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cb.device(ENV | bad)
        ids = [f"GPU-aaaaaabc-1234-5678-1234-12345678901{i}" for i in range(8)]
        env = dict(ENV, CUDA_VISIBLE_DEVICES=",".join(ids))
        self.assertEqual(cb.device(env), ids[0])


class Handoff(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.target, self.attempt = self.tmp / "joint", self.tmp / "attempt"
        for path in (self.target, self.attempt):
            path.mkdir(mode=0o700)
        self.enterContext(
            patch.dict(os.environ, TMPDIR=str(self.tmp), OF3_TPF_JOINT=str(self.target))
        )
        self.row, self.pins = example()
        self.pipeline = self.row["pipeline"]
        self.receipt = cb._receipts(self.row, self.pins)
        self.build = self.attempt / "joint-build.json"
        self.clock = self.attempt / "concurrent-build.json"

    def fake(self, work):
        for name, builder in cb.dual.BUILDERS.items():
            stage = work / next(iter(builder.KEYS))
            stage.mkdir(mode=0o700)
            hashes = {}
            for key, stem in builder.NAMES.items():
                path = stage / (stem + builder.SUFFIX)
                path.write_text(stem)
                path.chmod(0o400)
                hashes[key] = builder.sr.digest(path)
            data = dict(receipt=self.receipt[name], binary_sha256=hashes)
            cb._write(stage / "build.json", data)
            (stage / "build.json").chmod(0o400)
        return self.pipeline

    def invoke(self, make):
        fixture = SimpleNamespace(build=make, validate=cb._offline())
        times = [self.row[k] for k in cb.STAMPS]
        with (
            patch.object(cb, "restrict", return_value=32),
            patch.object(cb, "_payload", return_value=fixture),
            patch.object(cb, "monotonic_ns", side_effect=times[1:]),
        ):
            cb.run(self.attempt, self.pins, 10011, times[0])

    def test_private_publication(self):
        self.invoke(self.fake)
        self.assertEqual(cb._read(self.build), self.receipt)
        self.assertEqual(cb._read(self.clock), self.row)
        self.assertEqual(cb.dual._verify(self.target, self.pins), self.receipt)
        self.assertEqual(set(self.tmp.iterdir()), {self.attempt, self.target})
        with self.assertRaises(ValueError):
            self.invoke(self.fake)

    def test_failure_before_handoff(self):
        def rejected(work):
            self.fake(work)
            raise RuntimeError("Failed fresh verification")

        with self.assertRaises(RuntimeError):
            self.invoke(rejected)
        self.assertFalse(self.build.exists() or self.clock.exists())
        self.assertEqual(set(self.tmp.iterdir()), {self.attempt, self.target})
        self.assertFalse(any(self.target.iterdir()))

    def test_changed_library_and_wrong_location(self):
        def tamper(work):
            self.fake(work)
            path = next((work / "input").glob("*.so"))
            path.chmod(0o600)
            path.write_text("changed")
            path.chmod(0o400)
            return self.pipeline

        with self.assertRaises(ValueError):
            self.invoke(tamper)
        self.assertFalse(any(self.target.iterdir()))
        self.assertFalse(self.build.exists() or self.clock.exists())
        alias = self.tmp / "alias"
        alias.symlink_to(self.target)
        with (
            patch.dict(os.environ, OF3_TPF_JOINT=str(alias)),
            self.assertRaises(ValueError),
        ):
            self.invoke(self.fake)
        nested = self.attempt / "nested"
        nested.mkdir(mode=0o700)
        with (
            patch.dict(os.environ, OF3_TPF_JOINT=str(nested)),
            self.assertRaises(ValueError),
        ):
            self.invoke(self.fake)

    def test_clocks_and_public_evidence(self):
        pub = cb.summary(self.row, self.pins, 10011)
        self.assertFalse(set(cb.STAMPS) & pub.keys())
        self.assertEqual(pub["elapsed_s"], 108)
        self.assertEqual(pub["build_s"], 106)
        self.assertEqual(pub["handoff_s"], 1)
        self.assertEqual(pub["setup_s"], 1)
        self.assertNotIn(str(self.tmp), json.dumps(pub))
        for path, value in [
            (("job_id",), 10012),
            (("start_ns",), 0),
            (("visible_gpus",), True),
            (("allocation_threads",), 16),
            (("allocation_cores",), 31),
            (("builder_cores",), 9),
            (("build_start_ns",), self.row["build_end_ns"] - 100),
            (("published_ns",), self.row["build_end_ns"]),
            (("pipeline", "attention", "pinned"), 0),
            (("pipeline", "multiplication", "copies"), 1),
            (("pipeline", "load_s"), 0.0),
            (("pipeline", "checked_affinities"), 7),
            (("pipeline", "inspections"), []),
            (("extra",), "private"),
        ]:
            changed = deepcopy(self.row)
            obj = changed
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                cb.validate(changed, self.pins, 10011)
        with self.assertRaises(ValueError):
            cb.validate(self.row, self.pins | dict(output="f" * 64), 10011)


class Staging(unittest.TestCase):
    def test_package_paths_and_imports(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        folder = tpf_dual_prefix.stage(root / "dual")
        self.assertEqual(cb.stage(folder), cb.FILES)
        payload = folder / cb.FILES[1]
        self.assertEqual(cb.rerun.sha(payload), cb.PAYLOAD)
        self.assertIn("start_new_session=False,", payload.read_text())
        self.assertNotIn("os.killpg(", payload.read_text())
        self.assertIn("tpf_concurrent_payload", payload.read_text())
        self.assertIn('b"Verified four fresh imports', payload.read_text())
        with self.assertRaises(ValueError):
            cb.stage(folder)
        row, _ = example()
        script = """import json, sys
from scripts.openbind.profiling import tpf_concurrent_build as cb
from scripts.openbind.profiling import tpf_joint_build as adapter
p = cb._payload()
assert "torch" not in sys.modules
assert p.attention is not adapter and p.attention is cb.dual.attention
assert p.triangle is cb.dual.triangle
cb.validate(json.load(sys.stdin), cb.rerun.TPF_JOINT_TEXT, 10011)
"""

        def execute():
            return subprocess.run(
                [sys.executable, "-BS", "-c", script],
                cwd=folder.parents[2],
                text=True,
                input=json.dumps(row),
                capture_output=True,
            )

        proc = execute()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload.write_text(payload.read_text() + "\n")
        self.assertNotEqual(execute().returncode, 0)
