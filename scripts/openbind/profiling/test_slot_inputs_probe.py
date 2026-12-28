"""Test the five-update packed-input observer in the regular replay runner."""

import json
import subprocess
import unittest

from scripts.openbind.profiling import rerun, suite, tpf_slot_inputs
from scripts.openbind.profiling import test_residual_probe as probe
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_tpf_slot_inputs import example


class SlotInputsTest(probe._KernelProbe, unittest.TestCase):
    label = "slot"
    settings = {"slot_check": True, "slot_inputs": True}
    trial = tpf_slot_inputs
    command = [*probe.SlotProbeTest.command, "--slot-inputs"]

    @staticmethod
    def receipts(rank):
        return [
            dict(step=i, rank=rank, proof=example(r))
            for i, r in enumerate(probe.RECYCLES, 201)
        ]

    def test_stage_and_scope(self):
        result = subprocess.run(
            [*self.command, "--candidate-smoke"],
            text=True,
            capture_output=True,
            check=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        rerun.validate_slot_probe(plan)
        self.assertEqual(plan["slot_inputs_sha256"], rerun.SLOT_INPUTS)
        self.assertEqual(plan["slot_observer_sha256"], rerun.SLOT_OBSERVER)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        for bad in ("slot_inputs_sha256", "slot_observer_sha256"):
            with self.assertRaises(ValueError):
                rerun.validate_slot_probe(plan | {bad: "0" * 64})
        for remove in ("--slot-check", "--candidate-smoke"):
            cmd = [s for s in (*self.command, "--candidate-smoke") if s != remove]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)

    def test_checked_operands(self):
        self.check()
        rows = suite.slot_proofs(self.plan, self.attempt)
        self.assertEqual(len(rows), 40)
        self.assertEqual(sum(row["input_content_checks"] for row in rows), 6400)
        data = self.receipts(7)
        data[3]["proof"]["verified_bias"] -= 1
        for bad in (data, probe.SlotProbeTest.receipts(7)):
            with replaced(self.proof, self.proof.read_text(), json.dumps(bad)):
                self.check(valid=False)
