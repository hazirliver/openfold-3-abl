"""Exercise cold/restore evidence and the one-H100 dry launcher without SSH."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_trimul_probe as previous
from scripts.openbind.profiling import tpf_build_restore as restore
from scripts.openbind.profiling import tpf_build_restore_probe as probe


def example():
    files = dict(forward="a" * 64, backward="b" * 64, manifest="c" * 64)
    return dict(
        version=1,
        crop=768,
        text_sha256=restore.PINS.copy(),
        file_sha256=files,
        file_bytes=dict(forward=1000000, backward=2000000, manifest=1536),
        cold_build_s=325.0,
        cold_verify_s=1.0,
        restores=[
            dict(
                trial=i,
                stage_s=1.0,
                init_s=2.0,
                verify_s=1.0,
                load_s=0.25,
                process_s=4.0,
                file_sha256=files.copy(),
            )
            for i in range(1, 6)
        ],
    )


class RestoreProbe(unittest.TestCase):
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
        for key, bad in (
            ("manifest_sha256", "a" * 64),
            ("experiment", "tpf-trimul"),
            ("job_id", 9992),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.validate(self.folder, data | {key: bad}, 9991)
        data["restores"][2]["file_sha256"]["forward"] = "d" * 64
        with self.assertRaises(ValueError):
            probe.validate(self.folder, data, 9991)

    def test_budget(self):
        data = json.loads(self.read().stdout)
        # At equality the trial has no benefit over a 200-update allocation.
        data["restores"][2]["stage_s"] = 19.0
        result = probe.report(self.folder, data, 9991)
        self.assertIn("4/5 trials fit the estimated 20 s margin", result)
        self.assertIn("Median local staging was 1.0000 s", result)
        self.assertIn("maximum was 19.0000 s", result)

    def test_private_only(self):
        script = (
            self.snapshot / "scripts/openbind/profiling/hopper.sbatch"
        ).read_text()
        self.assertIn('export OF3_TPF_RESTORE="$scratch"', script)
        self.assertIn("profiling.tpf_build_restore | tee check.log", script)
        self.assertIn("#SBATCH --time=00:20:00", script)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", script)
        files = {p.name for p in self.snapshot.rglob("*.py")}
        self.assertIn("tpf_joint_build.py", files)
        self.assertNotIn("tpf_joint_route.py", files)
        self.assertNotIn("tpf_trimul.py", files)
        self.assertFalse(any(self.snapshot.rglob("*.so")))
