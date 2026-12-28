"""Rehearse a synthetic trimul snapshot and its export without GPUs or SSH."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import tpf_trimul as payload
from scripts.openbind.profiling import tpf_trimul_probe as probe


def example():
    machine = dict(
        registers=128,
        stack=272,
        static_shared=0,
        local=0,
        HMMA=156,
        LDL=62,
        STL=61,
        LDGSTS=6,
        HGMMA=0,
    )
    samples = {
        arm: [[0.5, 0.4, 1.3, 2.8] for _ in payload.ORDERS] for arm in payload.ARMS
    }
    return payload.validate(
        dict(
            **payload.PROTOCOL,
            tools=dict(nvcc="12.8.0", cuobjdump="12.8.0"),
            machine={arm: machine.copy() for arm in payload.ARMS},
            samples_ms=samples,
            binary_sha256=dict(wheel=payload.WHEEL, stock="a" * 64, wide="b" * 64),
            **payload.summary(samples),
        )
    )


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        folder = cls.folder = probe.stage(root / "private")
        cls.pin = probe.manifest(folder, "worker-10")
        cls.reader = probe.emit(folder)
        cmd = probe._cmd(folder, "worker-2", "dry")
        text = (folder / "hopper_probe.sh").read_text()
        # Stop before the SSH boundary and save the actual locally produced tar.
        local = text.split("if [[ $action == dry ]];", 1)[0] + 'tar czf "$5" .\n'
        tar = root / "dry.tar.gz"
        subprocess.run(
            ["bash", "-c", local, *cmd[1:], tar], check=True, capture_output=True
        )
        cls.archive = tar.read_bytes()
        cls.script = text.split("<<'REMOTE'\n", 1)[1].split("\nREMOTE\n")[0]
        cls.snapshot = root / "snapshot"
        cls.snapshot.mkdir()
        subprocess.run(["tar", "xzf", tar], cwd=cls.snapshot, check=True)
        (cls.snapshot / "id").write_text("9991\n")
        (cls.snapshot / "selection").write_text("tpf-trimul 768 worker-2\n")
        (cls.snapshot / "job.log").write_text(
            f"{probe.checks.GPU}, 555.32.0, 700.00 W\n"
        )
        cls.result = cls.snapshot / "results-9991"
        cls.result.mkdir()
        (cls.result / "check.log").write_text(json.dumps(example()) + "\n")
        (cls.result / "verified").touch()

    def read(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", self.result.name],
            input=self.reader,
            cwd=self.snapshot,
            capture_output=True,
            text=True,
        )

    def test_reader(self):
        read = self.read()
        self.assertEqual(read.returncode, 0, read.stderr)
        expected = dict(
            experiment="tpf-trimul",
            job_id=9991,
            manifest_sha256=self.pin,
            **example(),
        )
        self.assertEqual(json.loads(read.stdout), expected)
        self.assertIs(probe.validate(self.folder, expected, 9991), expected)
        for change in (
            dict(manifest_sha256="0" * 64),
            dict(job_id=9992),
            dict(checks=expected["checks"] | dict(bitwise=False)),
            dict(capture_job=8138),
            dict(crop=384),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.validate(self.folder, expected | change, 9991)

    def test_changed_sources_and_records(self):
        for file in (
            self.snapshot / "scripts/openbind/profiling/tpf_trimul_variant.py",
            self.result / "check.log",
            self.snapshot / "job.log",
        ):
            with self.subTest(name=file.name):
                initial = file.read_bytes()
                try:
                    file.write_bytes(initial + initial)
                    result = self.read()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(result.stdout)
                finally:
                    file.write_bytes(initial)

    def test_job(self):
        text = (self.folder / "hopper.sbatch").read_text()
        self.assertIn("#SBATCH --time=00:20:00", text)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", text)
        self.assertIn('profiling.tpf_trimul "$scratch" | tee check.log', text)
        self.assertNotIn("capture", text)
        for node in ("worker-11", "worker-1,worker-2", "auto"):
            with self.assertRaises(ValueError):
                probe.run(self.folder, node, "submit")

    def test_placement(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "pilot.env").write_text('STAGE="$PWD"\n')
        (stage / "profiling").mkdir()
        env = stage / "env"
        env.mkdir()
        for name in ("runtime-8399.tar", "runtime-8399.sha256", "installed-8399.txt"):
            (env / name).write_text("turbopairformer==0.1.3.post1\n")
        for name, body in {
            "sinfo": 'echo "$IDLE gpu:nvidia_h100_80gb_hbm3:8"',
            "squeue": '[[ $* == *"PENDING -w worker-2"* ]] && echo "$PENDING"',
            "sbatch": '[[ $* == *"--time=00:20:00 -w worker-2"* '
            "&& -z ${SBATCH_GPUS:-} ]]\necho 9991",
        }.items():
            path = stage / name
            path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
            path.chmod(0o700)
        for idle, pending, ok in (
            ("worker-2", "9990", False),
            ("worker-1", "", False),
            ("worker-2", "", True),
        ):
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    self.script,
                    "bash",
                    stage,
                    "tpf-trimul",
                    "768",
                    "worker-2",
                ],
                input=self.archive,
                env=dict(
                    PATH=f"{stage}:/usr/bin:/bin",
                    SBATCH_GPUS="8",
                    IDLE=idle,
                    PENDING=pending,
                ),
                capture_output=True,
            )
            self.assertEqual(result.returncode == 0, ok, result.stderr)
            self.assertEqual(len(list((stage / "profiling").iterdir())), int(ok))


if __name__ == "__main__":
    unittest.main()
