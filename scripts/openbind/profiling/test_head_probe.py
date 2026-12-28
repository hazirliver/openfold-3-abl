"""Staged validation of head-major projection probes on stock training."""

import json
import subprocess
import unittest

from scripts.openbind.profiling import rerun, suite
from scripts.openbind.profiling import test_bmm_probe as bmm
from scripts.openbind.profiling import verify_head_joint as joint
from scripts.openbind.profiling import verify_head_projection as trial
from scripts.openbind.profiling.test_residual_probe import _KernelProbe


class HeadProbeTest(_KernelProbe, unittest.TestCase):
    label = "head"
    command = [*bmm.BmmProbeTest.command, "--head-check"]
    settings = {"head_check": True}
    trial = trial

    @staticmethod
    def receipts(rank):
        from scripts.openbind.profiling.test_verify_head_projection import example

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
        rerun.validate_head(plan)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["patch_sha256"], rerun.STACK_PLACEMENT_PATCH)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertEqual(len(suite.head_proofs(plan, self.attempt)), 40)
        (cmd,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-t 00:15:00", cmd)
        self.check()

    def test_reject(self):
        for key in rerun.head_helpers(self.settings.get("head_joint", False)):
            with self.assertRaises(ValueError):
                rerun.validate_head(self.plan | {key + "_sha256": "0" * 64})
        for flags in (
            [],
            ["--candidate-smoke", "--slot-check"],
            ["--candidate-smoke", "--adds-check"],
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


class JointProbeTest(HeadProbeTest):
    command = [*HeadProbeTest.command, "--head-joint"]
    settings = {"head_check": True, "head_joint": True}
    trial = joint

    @staticmethod
    def receipts(rank):
        from scripts.openbind.profiling.test_verify_head_joint import example

        return [
            dict(rank=rank, step=s, proof=example(rank, s)) for s in range(201, 206)
        ]

    def test_joint_requires_check_and_separate_proofs(self):
        result = subprocess.run(
            [*bmm.BmmProbeTest.command, "--head-joint", "--candidate-smoke"],
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        with self.assertRaises(ValueError):
            trial.validate(self.receipts(0)[0]["proof"])
        with self.assertRaises(ValueError):
            joint.validate(HeadProbeTest.receipts(0)[0]["proof"])
