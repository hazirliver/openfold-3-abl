"""Exercise the alternate schedule with both pinned build receipts on CPU."""

import hashlib
import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_tpf_stack_combo_probe as previous
from scripts.openbind.profiling import tpf_stack_swap_probe as probe
from scripts.openbind.profiling.test_tpf_stack_swap import example
from scripts.openbind.profiling.test_tpf_trimul_joint_probe import temporary_text


class ScheduleProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.multiple(previous.stack, probe=probe, example=example):
            previous.stack.StackProbe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text(f"{probe.NAME} 768 worker-2\n")
        proof = probe.trace.combo.calibration() | dict(pinned=1)
        (cls.result / "attention-build.log").write_text(json.dumps(proof) + "\n")

    read = previous.ComboProbe.read

    def test_commands(self):
        with patch.multiple(previous, probe=probe, example=example):
            previous.ComboProbe.test_commands(self)

    def test_scope(self):
        self.assertNotEqual(self.pin, probe.PRIOR)
        self.assertEqual(probe.trace._runner.NAME, "tpf-stack-trace")
        src = self.snapshot / previous.stack.TOOLS
        for name in ("monitor.py", probe.PROBE, probe.trace.PROBE):
            self.assertEqual(rerun.sha(src / name), rerun.sha(rerun.HERE / name))
        self.assertEqual(self.script.count('available "$4"'), 2)
        script = (src / "hopper.sbatch").read_text()
        self.assertIn("profiling.tpf_stack_swap | tee check.log", script)
        original = script.replace(probe.NAME, probe.trace.NAME).replace(
            "profiling.tpf_stack_swap", "profiling.tpf_stack_trace"
        )
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(), probe.BATCH)

    def test_guards(self):
        with self.assertRaises(ValueError):
            probe.validate(self.folder, example(), 9785)
        src = self.snapshot / previous.stack.TOOLS
        for path, value in (
            (src / probe.trace.PROBE, "# changed\n"),
            (src / probe.PROBE, "# changed\n"),
            (self.result / "build.log", "{}"),
            (self.result / "attention-build.log", "{}"),
            (self.result / "check.log", json.dumps(example() | dict(swap_job=9782))),
            (self.snapshot / "selection", "tpf-stack-trace 768 worker-2\n"),
        ):
            with self.subTest(path=path), temporary_text(path, value):
                read = self.read()
                self.assertNotEqual(read.returncode, 0)
                self.assertFalse(read.stdout)


if __name__ == "__main__":
    unittest.main()
