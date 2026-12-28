"""Staged validation of ordered attention addition probes on stock training."""

import json
import subprocess
import unittest

from scripts.openbind.profiling import rerun, suite
from scripts.openbind.profiling import test_bmm_probe as bmm
from scripts.openbind.profiling import verify_bias_adds as trial
from scripts.openbind.profiling.test_residual_probe import _KernelProbe


class AddsProbeTest(_KernelProbe, unittest.TestCase):
    label = "adds"
    command = [*bmm.BmmProbeTest.command, "--adds-check"]
    settings = {"adds_check": True}
    trial = trial

    @staticmethod
    def receipts(rank):
        from scripts.openbind.profiling.test_verify_bias_adds import example

        return [
            dict(rank=rank, step=s, proof=example(rank, s)) for s in range(201, 206)
        ]

    def test_smoke(self):
        result = subprocess.run(
            [*self.command, "--candidate-smoke"],
            capture_output=True,
            check=True,
            text=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        rerun.validate_adds(plan)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["patch_sha256"], rerun.STACK_PLACEMENT_PATCH)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertEqual(len(suite.adds_proofs(plan, self.attempt)), 40)
        (cmd,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-t 00:15:00", cmd)
        self.check()

    def test_reject(self):
        for key in rerun.adds_helpers("adds_control_sha256" in self.plan):
            with self.assertRaises(ValueError):
                rerun.validate_adds(self.plan | {key + "_sha256": "0" * 64})
        for flags in (
            [],
            ["--candidate-smoke", "--slot-check"],
            ["--candidate-smoke", "--gate-parity"],
            ["--candidate-phases"],
        ):
            with self.subTest(flags=flags):
                self.assertNotEqual(
                    subprocess.run(
                        self.command + flags, capture_output=True
                    ).returncode,
                    0,
                )
        before = self.proof.read_bytes()
        try:
            self.proof.write_text(json.dumps(self.receipts(0)))
            self.check(valid=False)
        finally:
            self.proof.write_bytes(before)


class AddsControlTest(AddsProbeTest):
    from scripts.openbind.profiling import verify_adds_control as trial

    command = [*AddsProbeTest.command, "--adds-control"]
    settings = dict(adds_check=True, adds_control=True)

    @staticmethod
    def receipts(rank):
        from scripts.openbind.profiling.test_verify_adds_control import example

        return [
            dict(rank=rank, step=s, proof=example(rank, s)) for s in range(201, 206)
        ]

    def test_requires_parent_flag(self):
        cmd = [*bmm.BmmProbeTest.command, "--candidate-smoke", "--adds-control"]
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
