"""Rehearse the independent CUDA build using a synthetic two-copy proof."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_trimul_probe as previous
from scripts.openbind.profiling import tpf_tri_build as build
from scripts.openbind.profiling import tpf_tri_build_probe as probe


def example():
    return build._receipt(
        dict(input="a" * 64, output="b" * 64), dict(input=0, output=0), False
    )


class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(previous, "probe", probe._runner),
            patch.object(previous, "example", example),
        ):
            previous.Probe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text(f"{probe.NAME} 768 worker-2\n")

    read = previous.Probe.read

    def test_export(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(
            probe.validate(self.folder, data, 9991),
            dict(
                job_id=9991,
                experiment=probe.NAME,
                manifest_sha256=self.pin,
                **example(),
            ),
        )
        data["replica_sha256"]["input"] = "c" * 64
        with self.assertRaises(ValueError):
            probe.validate(self.folder, data, 9991)

    def test_staging(self):
        script = (self.folder / "hopper.sbatch").read_text()
        self.assertIn("export OF3_TPF_TRI=", script)
        self.assertIn("profiling.tpf_tri_build | tee check.log", script)
        self.assertIn("#SBATCH --time=00:20:00", script)
        self.assertNotEqual(self.pin, probe.PIN)
