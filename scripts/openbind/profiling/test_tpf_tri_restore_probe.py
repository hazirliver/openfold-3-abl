"""Exercise private staging and both startup margins with synthetic CPU data."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_trimul_probe as previous
from scripts.openbind.profiling import tpf_tri_restore_probe as probe
from scripts.openbind.profiling.test_tpf_parallel_restore import example


def synthetic():
    row = example()
    row["text_sha256"] = probe.prefix.pins()
    for field in ("file_bytes", "file_sha256"):
        files = row[field]
        files["input"] = files.pop("forward")
        files["output"] = files.pop("backward")
    return row


class Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(previous, "probe", probe._runner),
            patch.object(previous, "example", synthetic),
        ):
            previous.Probe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text(f"{probe.NAME} 768 worker-2\n")
        log = cls.snapshot / "job.log"
        log.write_text(log.read_text() * 8)

    read = previous.Probe.read

    def test_isolated_payload(self):
        tools = self.snapshot / "scripts/openbind/profiling"
        script = (tools / "hopper.sbatch").read_text()
        self.assertIn("--time=00:20:00", script)
        self.assertIn("--gres=gpu:nvidia_h100_80gb_hbm3:8", script)
        self.assertIn('available "$4"', self.script)
        self.assertIn("tpf_parallel_restore | tee check.log", script)
        self.assertTrue((tools / "tpf_tri_build.py").is_file())
        self.assertFalse((tools / "tpf_joint_build.py").exists())
        self.assertFalse(any(self.snapshot.rglob("*.so")))
        self.assertFalse(any(self.snapshot.rglob("*.pt")))

    def test_margins(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(probe.budgets(), [30, 22])
        data["trials"][0]["load"]["wall_s"] = 26.0
        data["trials"][1]["init"]["wall_s"] = 5.0
        report = probe.report(self.folder, data, 9991)
        self.assertIn("2/3 were below both", report)
        self.assertIn("-0.800 | 0.240", report)

    def test_mixed_runs(self):
        row = json.loads(self.read().stdout)
        for changes in (
            dict(text_sha256=example()["text_sha256"]),
            dict(file_bytes=example()["file_bytes"]),
            dict(experiment=probe.parallel.NAME),
            dict(manifest_sha256=probe.PRIOR),
        ):
            with self.subTest(changes), self.assertRaises(ValueError):
                probe.validate(self.folder, row | changes, 9991)
        row["trials"][1]["load"]["workers"].pop()
        with self.assertRaises(ValueError):
            probe.validate(self.folder, row, 9991)
