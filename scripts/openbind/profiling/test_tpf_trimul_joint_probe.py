"""Exercise joint staging with synthetic payloads in a local temporary tree."""

import json
import subprocess
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_tpf_trimul_probe as previous
from scripts.openbind.profiling import tpf_trimul_joint_probe as joint
from scripts.openbind.profiling.test_tpf_trimul_joint import fixture


class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The real joint reader checks synthetic timings and machine counters.
        with (
            patch.object(previous, "probe", joint._runner),
            patch.object(previous, "example", fixture),
        ):
            previous.Probe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text(f"{joint.NAME} 768 worker-2\n")

    read = previous.Probe.read

    def test_export(self):
        ready = self.read()
        self.assertEqual(ready.returncode, 0, ready.stderr)
        expected = dict(
            experiment=joint.NAME, job_id=9991, manifest_sha256=self.pin, **fixture()
        )
        self.assertEqual(json.loads(ready.stdout), expected)
        self.assertIs(joint.validate(self.folder, expected, 9991), expected)
        for change in (
            dict(experiment="tpf-trimul"),
            dict(manifest_sha256=joint.MANIFEST_9707),
            dict(input_machine={}),
            dict(output_machine={}),
            dict(job_id=9992),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                joint.validate(self.folder, expected | change, 9991)
        log = self.result / "check.log"
        for data in (
            fixture() | dict(input_machine={}),
            fixture() | dict(output_machine={}),
            previous.example(),
        ):
            with temporary_text(log, json.dumps(data) + "\n"):
                self.assertNotEqual(self.read().returncode, 0)

    def test_preserve_valid_miss(self):
        negative = fixture()
        negative["input_machine"]["input"].update(LDL=1, stack=4)
        negative["eligible"] = False
        with temporary_text(self.result / "check.log", json.dumps(negative) + "\n"):
            read = self.read()
            self.assertEqual(read.returncode, 0, read.stderr)
            result = joint.validate(self.folder, json.loads(read.stdout), 9991)
            self.assertFalse(result["eligible"])

    def test_isolation(self):
        self.assertEqual(joint.original.NAME, "tpf-trimul")
        self.assertEqual(rerun.sha(Path(joint.original.__file__)), joint.PROBE)
        self.assertNotEqual(self.pin, joint.MANIFEST_9707)
        for name in joint.original.FILES.split():
            self.assertEqual(
                rerun.sha(self.folder / name), rerun.sha(rerun.HERE / name)
            )
        src = self.snapshot / "scripts/openbind/profiling"
        for name in (*joint.EXTRA, "tpf_trimul.py", "tpf_trimul_variant.py"):
            with self.subTest(name=name), temporary_text(src / name, "# changed\n"):
                result = self.read()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)

    def test_job(self):
        batch = (self.folder / "hopper.sbatch").read_text()
        self.assertIn("#SBATCH --time=00:20:00", batch)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", batch)
        self.assertIn('profiling.tpf_trimul_joint "$scratch" | tee check.log', batch)
        self.assertNotIn("capture", batch)
        self.assertEqual(self.script.count('available "$4"'), 2)
        self.assertIn("squeue -a -h -t PENDING", self.script)
        self.assertIn("sinfo -p main -N -h -t idle", self.script)
        for node in ("worker-11", "worker-1,worker-2", "auto"):
            with self.assertRaises(ValueError):
                joint.run(self.folder, node, "submit")
        text = self.folder / "hopper_probe.sh"
        for experiment, crop in (("tpf-trimul", "768"), (joint.NAME, "384")):
            attempt = subprocess.run(
                ["bash", text, "dry", experiment, crop, "worker-2"], capture_output=True
            )
            self.assertNotEqual(attempt.returncode, 0)


@contextmanager
def temporary_text(path, value):
    before = path.read_bytes()
    try:
        path.write_text(value)
        yield
    finally:
        path.write_bytes(before)


if __name__ == "__main__":
    unittest.main()
