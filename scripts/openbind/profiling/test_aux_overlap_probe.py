"""Check the five-update replay and independent sweep of all eight receipts."""

import json
import subprocess
import unittest

from scripts.openbind.profiling import (
    aux_overlap_report,
    rerun,
    suite,
    verify_aux_overlap,
)
from scripts.openbind.profiling import test_bmm_probe as bmm
from scripts.openbind.profiling.test_residual_probe import _KernelProbe
from scripts.openbind.profiling.test_verify_aux_overlap import example


class AuxOverlapTest(_KernelProbe, unittest.TestCase):
    label = "overlap"
    command = [*bmm.BmmProbeTest.command, "--aux-overlap"]
    settings = {"aux_overlap": True}
    trial = verify_aux_overlap

    @staticmethod
    def receipts(rank):
        return [
            dict(rank=rank, step=s, proof=example(rank, s)) for s in range(201, 206)
        ]

    def test_only_short_replay(self):
        out = subprocess.check_output([*self.command, "--candidate-smoke"], text=True)
        plan = json.JSONDecoder().raw_decode(out)[0]
        self.assertEqual(plan, self.plan)
        rerun.validate_aux_overlap(plan)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["patch_sha256"], rerun.STACK_PLACEMENT_PATCH)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        self.assertEqual(plan["stop"], 205)
        self.assertEqual(len(suite.aux_overlap_proofs(plan, self.attempt)), 40)
        (cmd,) = (self.root / "submission/commands").read_text().splitlines()
        self.assertIn("-t 00:15:00", cmd)
        self.check()

    def test_reject(self):
        for change in (
            dict(aux_overlap_sha256="0" * 64),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(kernel_window_sha256=rerun.KERNEL_WINDOW_SHA256),
            dict(stop=244),
        ):
            with self.assertRaises(ValueError):
                rerun.validate_aux_overlap(self.plan | change)
        for flags in (
            [],
            ["--candidate-smoke", "--tpf-joint-check"],
            ["--candidate-smoke", "--adds-check"],
            ["--candidate-smoke", "--stack-loop"],
            ["--candidate-phases", "--threaded-receive", "--aux-queue"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run(self.command + flags, capture_output=True)
                self.assertNotEqual(result.returncode, 0)

    def test_validate_proof_positions(self):
        before = self.proof.read_bytes()
        rows = json.loads(before)
        rows[-1]["proof"] = rows[0]["proof"]
        try:
            self.proof.write_text(json.dumps(rows))
            self.check(valid=False)
        finally:
            self.proof.write_bytes(before)

    def test_clock_summary(self):
        rows = suite.aux_overlap_proofs(self.plan, self.attempt)
        result = aux_overlap_report.summarize(9599, rows)
        self.assertEqual(result["totals"]["joins"], 40)
        self.assertEqual(result["totals"]["rng_checks"], 80)
        self.assertEqual(
            result["spans_ms"]["overlap"]["median"], rows[0]["overlap_ns"] / 1e6
        )
        for invalid in (rows[:39], rows[::-1], [rows[0]] * 40):
            with self.assertRaises(ValueError):
                aux_overlap_report.summarize(9599, invalid)
