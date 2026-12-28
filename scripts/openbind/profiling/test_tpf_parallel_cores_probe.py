"""Validate Slurm masks, per-compiler binding and frozen CUDA checks offline."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_parallel_cores_probe as cores
from scripts.openbind.profiling.test_tpf_parallel_build import example


class Cores(unittest.TestCase):
    def test_distinct_cores_with_siblings(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cpus = set(range(16))
        for cpu in cpus:
            folder = root / f"cpu{cpu}" / "topology"
            folder.mkdir(parents=True)
            (folder / "physical_package_id").write_text(str((cpu % 8) // 4))
            (folder / "core_id").write_text(str(cpu % 4))
        slots, count = cores.choose(cpus, root)
        self.assertEqual((slots, count), (list(range(8)), 8))
        with self.assertRaises(ValueError):
            cores.choose(cpus - {15}, root)
        (root / "cpu15/topology/core_id").write_text("0")
        with self.assertRaises(ValueError):
            cores.choose(cpus, root)

    def test_restore_affinity_on_failure(self):
        def fail(*args):
            raise RuntimeError

        with (
            patch.object(cores.os, "sched_getaffinity", side_effect=[{1, 2}, {1}]),
            patch.object(cores.os, "sched_setaffinity") as set_mask,
        ):
            with self.assertRaises(RuntimeError):
                cores.bound(fail, None, None, 1)
            self.assertEqual(
                [x.args[1] for x in set_mask.call_args_list], [{1}, {1, 2}]
            )

    def test_no_mask_expansion(self):
        with (
            patch.object(cores.os, "sched_getaffinity", return_value={1, 2}),
            patch.object(cores.os, "sched_setaffinity") as set_mask,
        ):
            with self.assertRaises(ValueError):
                cores.bound(None, None, None, 0)
            set_mask.assert_not_called()

    def test_private_snapshot(self):
        folder = cores.stage(
            Path(self.enterContext(tempfile.TemporaryDirectory())) / "stage"
        )
        self.assertEqual(cores.manifest(folder), cores.SNAPSHOT)
        with self.assertRaises(ValueError):
            cores.manifest(folder, "worker-6")
        row = dict(
            example(),
            version=3,
            cpu_count=16,
            available_cores=8,
            checked_affinities=8,
            experiment=cores.NAME,
            job_id=10009,
            manifest_sha256=cores.SNAPSHOT,
        )
        self.assertIs(cores.validate(folder, row, 10009), row)
        for change in (
            dict(available_cores=7),
            dict(checked_affinities=7),
            dict(cpu_count=8),
            dict(version=2),
        ):
            with self.assertRaises(ValueError):
                cores.validate(folder, dict(row, **change), 10009)
        batch = (folder / "hopper.sbatch").read_text()
        for part in (
            "--cpus-per-task=16",
            "--time=00:10:00",
            "--cpu-bind=cores",
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--no-requeue",
        ):
            self.assertIn(part, batch)
        script = folder / cores.prior.PROBE
        self.assertIn("os.sched_getaffinity(proc.pid)=={slot}", script.read_text())
        script.write_text(script.read_text() + "\n")
        with self.assertRaises(ValueError):
            cores.manifest(folder)
