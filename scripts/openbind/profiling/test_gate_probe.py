"""Dry replay and worker wiring for a five-update activation shape observation."""

import json
import subprocess
import unittest

from scripts.openbind.profiling import gate_observer, rerun, suite
from scripts.openbind.profiling import test_bmm_probe as bmm
from scripts.openbind.profiling.test_gate_observer import example
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_residual_probe import RECYCLES, _KernelProbe


class GateProbeTest(_KernelProbe, unittest.TestCase):
    label = "gate"
    trial = gate_observer
    command = [*bmm.BmmProbeTest.command, "--gate-check"]
    settings = {"gate_check": True}

    @staticmethod
    def receipts(rank):
        return [
            dict(rank=rank, step=s, proof=example(recycles=n))
            for s, n in enumerate(RECYCLES, 201)
        ]

    def test_schedule(self):
        self.check()
        proofs = suite.gate_proofs(self.plan, self.attempt)
        self.assertEqual(len(proofs), 40)
        self.assertTrue(all(p["matches"] for p in proofs))
        rows = self.receipts(7)
        for broken in (
            rows[:-1],
            rows[::-1],
            [dict(rows[0], proof=rows[1]["proof"]), *rows[1:]],
        ):
            with replaced(self.proof, self.proof.read_text(), json.dumps(broken)):
                self.check(valid=False)

    def test_plan(self):
        result = subprocess.run(
            [*self.command, "--candidate-smoke"],
            capture_output=True,
            check=True,
            text=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        rerun.validate_gate_probe(plan)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["gate_observer_sha256"], rerun.GATE_OBSERVER)
        for change in (
            dict(stop=244),
            dict(nodes=2, per_node=4),
            dict(gate_observer_sha256="0" * 64),
            dict(slot_observer_sha256=rerun.SLOT_OBSERVER),
        ):
            with self.assertRaises(ValueError):
                rerun.validate_gate_probe(plan | change)
        for flags in (
            [],
            ["--candidate-smoke", "--slot-check"],
            ["--candidate-smoke", "--residual-check"],
        ):
            self.assertEqual(
                subprocess.run(self.command + flags, capture_output=True).returncode, 2
            )


class GateParityTest(_KernelProbe, unittest.TestCase):
    from scripts.openbind.profiling import gate_trial as trial

    label = "gate-parity"
    command = [*bmm.BmmProbeTest.command, "--gate-parity"]
    settings = {"gate_parity": True}

    @staticmethod
    def receipts(rank):
        from scripts.openbind.profiling.test_gate_trial import example as parity

        return [
            dict(rank=rank, step=s, proof=parity(recycles=n))
            for s, n in enumerate(RECYCLES, 201)
        ]

    def test_arm_and_helpers(self):
        result = subprocess.run(
            [*self.command, "--candidate-smoke"],
            capture_output=True,
            check=True,
            text=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan, self.plan)
        rerun.validate_gate_trial(plan)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        tools = self.root / "candidate/src/scripts/openbind/profiling"
        rerun.check_gate_trial_files(tools)
        self.check()
        for k in ("gate_trial_sha256", "gate_kernel_sha256"):
            with self.assertRaises(ValueError):
                rerun.validate_gate_trial(plan | {k: "0" * 64})
        for flags in (
            [],
            ["--candidate-smoke", "--gate-check"],
            ["--candidate-smoke", "--residual-check"],
        ):
            self.assertEqual(
                subprocess.run(self.command + flags, capture_output=True).returncode, 2
            )

    def test_incomplete(self):
        bad = self.receipts(7)
        bad[-1]["proof"]["verified_grads"] -= 1
        with replaced(self.proof, self.proof.read_text(), json.dumps(bad)):
            self.check(valid=False)
