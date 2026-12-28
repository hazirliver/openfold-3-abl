"""Verify both synthetic build paths and the private archive without Slurm."""

import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import rerun, tpf_stack, tpf_stack_combo
from scripts.openbind.profiling import test_tpf_stack_probe as stack
from scripts.openbind.profiling import tpf_stack_combo_probe as probe
from scripts.openbind.profiling.test_tpf_stack_combo import example
from scripts.openbind.profiling.test_tpf_trimul_joint_probe import temporary_text


class ComboProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(stack, "probe", probe),
            patch.object(stack, "example", example),
        ):
            stack.StackProbe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text("tpf-stack-combo 768 worker-2\n")
        receipt = probe.calibration() | dict(pinned=1)
        (cls.result / "attention-build.log").write_text(json.dumps(receipt) + "\n")

    read = stack.StackProbe.read

    def test_scope(self):
        self.assertNotEqual(self.pin, probe.PRIOR)
        self.assertEqual(stack.probe._runner.NAME, "tpf-stack")
        self.assertEqual(
            probe.calibration()["text_sha256"], tpf_stack_combo.ATTENTION_PINS
        )
        src = self.snapshot / stack.TOOLS
        for path in (
            *rerun.tpf_joint_files(rerun.HERE),
            rerun.HERE / "tpf_joint_timing.py",
            rerun.HERE / "tpf_stack.py",
            rerun.HERE / probe.PROBE,
        ):
            if path.name != "hopper_checks.py":
                self.assertEqual(rerun.sha(src / path.name), rerun.sha(path))
        self.assertFalse(any(self.snapshot.rglob("*.pt")))
        self.assertFalse(any(self.snapshot.rglob("*.so")))
        self.assertEqual(self.script.count('available "$4"'), 2)
        self.assertIn("squeue -a -h -t PENDING", self.script)
        self.assertIn("sinfo -p main -N -h -t idle", self.script)
        self.assertEqual(self.script.count("sbatch --parsable --time=00:20:00"), 1)
        batch = (src / "hopper.sbatch").read_text()
        pins = tpf_stack_combo.ATTENTION_PINS
        for part in (
            "#SBATCH --time=00:20:00",
            "#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1",
            "#SBATCH --no-requeue",
            "umask 077",
            'export OF3_TPF_TRI="$scratch"\n'
            "python -B -m scripts.openbind.profiling.tpf_tri_build --expect "
            f"{tpf_stack.PINS['input']} {tpf_stack.PINS['output']} >build.log\n"
            'joint=$(mktemp -d "$base/attention.XXXXXXXX")\n'
            'export OF3_TPF_JOINT="$joint"\n'
            "python -B -m scripts.openbind.profiling.tpf_joint_build --expect "
            f"{pins['forward']} {pins['backward']} >attention-build.log\n"
            "python -B -m scripts.openbind.profiling.tpf_stack_combo | tee check.log\n"
            "touch verified",
        ):
            self.assertIn(part, batch)

    def test_commands(self):
        cmd = [sys.executable, "-BS", "-m", probe.__name__]
        for arg, expected in (
            ("worker-2", f"{self.pin}  hopper.sha256\ndry {probe.NAME} 768 worker-2"),
            ("--emit", self.reader),
        ):
            with self.subTest(arg=arg):
                out = subprocess.check_output([*cmd, arg], text=True, cwd=rerun.ROOT)
                self.assertEqual(out.rstrip(), expected.rstrip())
        ready = self.read()
        self.assertEqual(ready.returncode, 0, ready.stderr)
        checked = subprocess.check_output(
            [*cmd, "--validate", "9991"],
            input=ready.stdout,
            text=True,
            cwd=rerun.ROOT,
        )
        self.assertEqual(
            json.loads(checked),
            dict(
                job_id=9991,
                experiment=probe.NAME,
                manifest_sha256=self.pin,
                **example(),
            ),
        )

    def test_source_guards(self):
        with patch.object(subprocess, "run", side_effect=AssertionError("command")):
            for name in (
                *probe.stack.graph.GUARDS,
                "tpf_joint_build.py",
                "tpf_joint_timing.py",
                "tpf_joint_route.py",
                "tpf_tri_build.py",
                "tpf_stack.py",
                probe.PROBE,
                "../turbo.py",
            ):
                with (
                    self.subTest(name=name),
                    temporary_text(self.folder / name, "# changed\n"),
                    self.assertRaises(ValueError),
                ):
                    probe.run(self.folder, "worker-2", "submit")
            for node in ("worker-11", "worker-1,worker-2", "auto"):
                with self.assertRaises(ValueError):
                    probe.run(self.folder, node, "submit")

    def test_archive_guards(self):
        tri, attention = self.result / "build.log", self.result / "attention-build.log"
        for path, value in (
            (self.snapshot / "selection", "tpf-stack 768 worker-2\n"),
            (tri, attention.read_text()),
            (attention, tri.read_text()),
            (attention, json.dumps(probe.calibration())),
            (attention, attention.read_text() * 2),
            (self.result / "check.log", json.dumps(example() | dict(crop=384))),
            (self.snapshot / stack.TOOLS / "tpf_joint_route.py", "# changed\n"),
            (self.snapshot / stack.TOOLS / probe.PROBE, "# changed\n"),
        ):
            with self.subTest(path=path), temporary_text(path, value):
                read = self.read()
                self.assertNotEqual(read.returncode, 0)
                self.assertFalse(read.stdout)


if __name__ == "__main__":
    unittest.main()
