"""Run the generated storage comparison on a small synthetic checkpoint."""

import subprocess
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.openbind.profiling import test_tpf_replay_cache as old
from scripts.openbind.profiling import tpf_replay_share as build


class Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.folder = build.stage(tmp / "checkout")
        spec = spec_from_file_location("synthetic_share", cls.folder / build.PAYLOAD)
        cls.module = module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_gate(self):
        probe = self.module
        for amount, passed in ((0.16, False), (0.17, True)):
            data = old.example()
            data["dispatch"] = deepcopy(probe.PROOF)
            data["allocations"] = {
                k: deepcopy(data["allocations"]["cache"]) for k in probe.ARMS
            }
            sample = dict(
                copy=[[2.0, 10.0, 12.0, 13.0]] * 24,
                share=[[2.0, 10.0 - amount, 12.0 - amount, 13.0]] * 24,
            )
            data["timings"].update(
                orders=probe.ORDERS, samples_ms=sample, **probe.summary(sample)
            )
            self.assertEqual(probe.validate(data)["timings"]["screen_passed"], passed)
            data["dispatch"]["share"]["shared"] = 2
            with self.assertRaises(ValueError):
                probe.validate(data)
        with self.assertRaises(ValueError):
            probe.validate(old.example())

    def test_dry(self):
        shell = self.folder / "hopper_probe.sh"
        res = subprocess.check_output(
            ["bash", str(shell), "dry", build.NAME, "8138", "worker-3"], text=True
        )
        self.assertIn("dry tpf-replay-share 8138 worker-3", res)
        self.assertIn(
            "#SBATCH --time=00:10:00", (self.folder / "hopper.sbatch").read_text()
        )
        self.assertIn("squeue -a -h -t PENDING", shell.read_text())
        with self.assertRaises(ValueError):
            build.run(self.folder, "worker-1,worker-2", "submit")

    @unittest.skipUnless(find_spec("torch"), "Needs torch")
    def test_storage(self):
        fake = old.CheckpointTest("test_nonreentrant_replay")
        fake.setUp()
        self.addCleanup(fake.tearDown)
        probe = self.module
        outputs = []
        rng = fake.torch.get_rng_state()
        for arm in probe.ARMS:
            values, proof, _ = probe.trial(
                fake.modules, fake.op, fake.inputs, fake.dy, arm, verify=True
            )
            outputs.append(values)
            self.assertEqual(proof, probe.PROOF[arm] | dict(retained_bytes=8448))
        probe.sr.exact(*outputs)
        self.assertEqual(fake.fwd.call_count, 2)
        self.assertEqual(fake.bwd.call_count, 2)
        self.assertTrue(fake.torch.equal(rng, fake.torch.get_rng_state()))
