"""Live diagnostic staging, input prefix and proof rejection without Slurm."""

import json
import subprocess
import unittest

from scripts.openbind.profiling import rerun, suite, tpf_joint_route
from scripts.openbind.profiling import test_residual_probe as probe
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_tpf_joint_build import example as build
from scripts.openbind.profiling.test_tpf_joint_route import example


class JointProbe(probe._KernelProbe, unittest.TestCase):
    label = "joint"
    settings = {"tpf_joint_check": True}
    trial = tpf_joint_route
    command = [*probe.bmm.BmmProbeTest.command, "--tpf-joint-check"]

    @staticmethod
    def receipts(rank):
        return [
            dict(step=i, rank=rank, proof=example(r))
            for i, r in enumerate(probe.RECYCLES, 201)
        ]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.build = cls.attempt / "joint-build.json"
        row = build(pinned=True)
        row.update(
            text_sha256=rerun.TPF_JOINT_TEXT, replica_sha256=rerun.TPF_JOINT_TEXT
        )
        cls.build.write_text(json.dumps(row))

    def test_scope(self):
        root = rerun.ROOT / "docs/research/profiling/hopper-20261225"
        evidence = json.loads((root / "tpf-joint-build-768.json").read_bytes())
        self.assertEqual(evidence["job_id"], 9556)
        self.assertEqual(evidence["records"][0]["text_sha256"], rerun.TPF_JOINT_TEXT)
        cmd = [*self.command, "--candidate-smoke"]
        data = subprocess.check_output(cmd, text=True)
        self.assertEqual(json.JSONDecoder().raw_decode(data)[0], self.plan)
        self.assertEqual(self.plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(
            self.plan["jobs"], [["candidate", "candidate-smoke", "markers"]]
        )
        job = (self.attempt / "job").read_text()
        key = 'source "$ATTEMPT/tools/prebuild.sh"'
        self.assertEqual(job.count(key), 1)
        self.assertLess(job.index(key), job.index("\nsrun -N"))
        self.assertIn(
            "tpf_joint_build.build", (self.attempt / "tools/prebuild.sh").read_text()
        )
        for bad in (self.command, [*cmd, "--slot-check"], [*cmd, "--stack-loop"]):
            self.assertEqual(subprocess.run(bad, capture_output=True).returncode, 2)
        for key in ("tpf_joint_sha256", "tpf_joint_text"):
            with self.assertRaises(ValueError):
                rerun.validate_tpf_joint(self.plan | {key: None})

    def test_coverage_and_binary(self):
        self.check()
        proofs = suite.tpf_joint_proofs(self.plan, self.attempt)
        self.assertEqual(len(proofs), 40)
        self.assertEqual(sum(r["forward"] for r in proofs), 14976)
        self.assertEqual(sum(r["backward"] for r in proofs), 4160)
        self.assertEqual(sum(r["stock16_backward"] for r in proofs), 640)
        for key in (
            "checked_forward",
            "backward_tensors",
            "stock16_forward",
            "rng_checks",
        ):
            rows = self.receipts(7)
            rows[-1]["proof"][key] -= 1
            with (
                self.subTest(key=key),
                replaced(self.proof, self.proof.read_text(), json.dumps(rows)),
            ):
                self.check(valid=False)
        for key in ("pinned", "text_sha256", "machine"):
            bad = json.loads(self.build.read_bytes())
            bad[key] = 0
            with (
                self.subTest(key=key),
                replaced(self.build, self.build.read_text(), json.dumps(bad)),
            ):
                self.check(valid=False)

    def test_changed_source(self):
        folder = self.root / "candidate/src/scripts/openbind/profiling"
        rerun.tpf_joint_files(folder)
        for name in ("tpf_joint_route.py", "tpf_joint_build.py", "tpf_pv_variant.py"):
            path = folder / name
            with (
                replaced(path, path.read_text(), "# changed\n"),
                self.assertRaises(ValueError),
            ):
                rerun.tpf_joint_files(folder)
