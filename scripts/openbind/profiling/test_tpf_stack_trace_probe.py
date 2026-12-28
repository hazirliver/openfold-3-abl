"""Rehearse the 9782 diagnostic on a disposable archive without a GPU."""

import hashlib
import json
import subprocess
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_tpf_stack_combo_probe as previous
from scripts.openbind.profiling import tpf_stack_trace_probe as probe
from scripts.openbind.profiling.test_tpf_stack_trace import example
from scripts.openbind.profiling.test_tpf_trimul_joint_probe import temporary_text


class TraceProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.multiple(previous.stack, probe=probe, example=example):
            previous.stack.StackProbe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text(f"{probe.NAME} 768 worker-2\n")
        proof = probe.combo.calibration() | dict(pinned=1)
        (cls.result / "attention-build.log").write_text(json.dumps(proof) + "\n")

    read = previous.ComboProbe.read

    def test_commands(self):
        with patch.multiple(previous, probe=probe, example=example):
            previous.ComboProbe.test_commands(self)

    def test_scope(self):
        self.assertEqual(probe.combo._runner.NAME, "tpf-stack-combo")
        self.assertNotEqual(self.pin, probe.PRIOR)
        src = self.snapshot / previous.stack.TOOLS
        self.assertEqual(rerun.sha(src / "monitor.py"), probe.MONITOR)
        for name in (probe.PROBE, probe.combo.PROBE):
            self.assertEqual(rerun.sha(src / name), rerun.sha(rerun.HERE / name))
        self.assertEqual(self.script.count('available "$4"'), 2)
        self.assertEqual(self.script.count("sbatch --parsable --time=00:20:00"), 1)
        script = (src / "hopper.sbatch").read_text()
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", script)
        self.assertIn("profiling.tpf_stack_trace | tee check.log", script)
        original = script.replace(probe.NAME, probe.combo.NAME).replace(
            "profiling.tpf_stack_trace", "profiling.tpf_stack_combo"
        )
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(), probe.BATCH)

    def test_guards(self):
        with patch.object(subprocess, "run", side_effect=AssertionError("command")):
            for name in ("monitor.py", probe.PROBE, probe.combo.PROBE, "hopper.sbatch"):
                with (
                    temporary_text(self.folder / name, "# changed\n"),
                    self.assertRaises(ValueError),
                ):
                    probe.run(self.folder, "worker-2", "submit")
            with self.assertRaises(ValueError):
                probe.validate(self.folder, example(), 9782)
        src = self.snapshot / previous.stack.TOOLS
        for path, value in (
            (src / "monitor.py", "# changed\n"),
            (src / probe.PROBE, "# changed\n"),
            (self.result / "build.log", "{}"),
            (self.result / "attention-build.log", "{}"),
            (self.result / "check.log", json.dumps(example() | dict(source_job=9781))),
            (self.snapshot / "selection", "tpf-stack-combo 768 worker-2\n"),
        ):
            with self.subTest(path=path), temporary_text(path, value):
                read = self.read()
                self.assertNotEqual(read.returncode, 0)
                self.assertFalse(read.stdout)


if __name__ == "__main__":
    unittest.main()
