"""Exercise the eight-device Slurm snapshot and offline startup reader."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_trimul_probe as previous
from scripts.openbind.profiling import tpf_parallel_restore_probe as probe
from scripts.openbind.profiling.test_tpf_parallel_restore import example


class ParallelProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(previous, "probe", probe._runner),
            patch.object(previous, "example", example),
        ):
            previous.Probe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text(f"{probe.NAME} 768 worker-2\n")
        cls.gpu = (cls.snapshot / "job.log").read_text()
        (cls.snapshot / "job.log").write_text(cls.gpu * 8)

    read = previous.Probe.read

    def test_validated_budget(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual(
            probe.validate(self.folder, row, 9991),
            dict(
                job_id=9991,
                experiment=probe.NAME,
                manifest_sha256=self.pin,
                **example(),
            ),
        )
        row["trials"][1]["init"]["wall_s"] = 5.0
        row["trials"][2]["load"]["wall_s"] = 24.0
        text = probe.report(self.folder, row, 9991)
        self.assertIn("2/3 fit the estimated", text)
        self.assertIn("-0.800 | 0.240", text)
        self.assertIn("0/2 complete library files matched", text)
        with self.assertRaises(ValueError):
            probe.validate(self.folder, row | dict(manifest_sha256=probe.PRIOR), 9991)
        row["trials"][0]["load"]["workers"].pop()
        with self.assertRaises(ValueError):
            probe.validate(self.folder, row, 9991)

    def test_inventory(self):
        path = self.snapshot / "job.log"
        before = path.read_text()
        try:
            for wrong in (
                self.gpu * 7,
                self.gpu * 9,
                before.replace("700.", "600.", 1),
            ):
                path.write_text(wrong)
                result = self.read()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
        finally:
            path.write_text(before)

    def test_isolation(self):
        tools = self.snapshot / "scripts/openbind/profiling"
        script = (tools / "hopper.sbatch").read_text()
        for key in (
            "--nodes=1",
            "--time=00:20:00",
            "--ntasks=1",
            "--cpus-per-task=64",
            "--mem=256G",
            "--gres=gpu:nvidia_h100_80gb_hbm3:8",
            "profiling.tpf_parallel_restore | tee check.log",
        ):
            self.assertIn(key, script)
        self.assertIn('available "$4"', self.script)
        self.assertTrue((tools / probe.PROBE).is_file())
        self.assertTrue((tools / probe.single.PROBE).is_file())
        self.assertFalse((tools / "tpf_joint_route.py").exists())
        self.assertFalse(any(self.snapshot.rglob("*.so")))
        self.assertFalse(any(self.snapshot.rglob("*.pt")))
