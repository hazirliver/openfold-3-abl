"""Check synthetic gate timing boundaries and anonymous export."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_output_gate as probe
from scripts.openbind.profiling.test_hopper_checks import stage

try:
    import torch
except ImportError:
    torch = None


class TestCheckOutputGate(unittest.TestCase):
    def test_export(self):
        row = dict(
            **probe.receipt.metadata(),
            sweeps={key: dict(y=1, da=0, do=0) for key in ("unit", "varying")},
            kernels={},
            cases=[],
            summary=None,
        )
        data = dict(job_id=1234, experiment="output-gate", crop=768, records=[row])
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(probe.checks.SOURCES, {"output-gate": probe.FILES}),
        ):
            root = Path(d).resolve()
            out = stage(root, data)
            (root / "selection").write_text("output-gate 768 worker-3\n")
            (out / "check.log").write_text(json.dumps(row))
            digest = hashlib.sha256((root / "hopper.sha256").read_bytes()).hexdigest()
            self.assertEqual(
                probe.export(root, 1234, digest), dict(data, manifest_sha256=digest)
            )
            for job, identity in ((1235, digest), (1234, "a" * 64)):
                with self.assertRaises(ValueError):
                    probe.export(root, job, identity)
            (root / "scripts/openbind/profiling/output_gate.py").write_text("")
            with self.assertRaises(ValueError):
                probe.export(root, 1234, digest)

    @unittest.skipUnless(torch, "requires PyTorch")
    def test_vector_sweep(self):
        result = probe.sweeps(lambda a, o: o * a.sigmoid(), "cpu")
        self.assertTrue(all(v == 0 for case in result.values() for v in case.values()))
        shifted = probe.sweeps(lambda a, o: o * (a.sigmoid() + 1), "cpu")
        self.assertEqual(shifted["unit"]["y"], 65280)
        self.assertEqual(shifted["unit"]["do"], 65280)

    @unittest.skipUnless(torch, "requires PyTorch")
    def test_replay(self):
        def fn(x, o, w):
            return o * torch.nn.functional.linear(x, w.bfloat16()).sigmoid()

        data = probe.draw("cpu", (1, 8, 8, 128))
        plain = probe.step(fn, "plain", data)
        replay = probe.step(fn, "checkpoint", data)
        inference = probe.step(fn, "no_grad", data)
        probe.same(plain, replay)
        probe.same(plain[:1], inference)
        self.assertEqual(plain[-1].dtype, torch.float32)

    @unittest.skipUnless(torch, "requires PyTorch")
    def test_signed_zero(self):
        for t in (torch.bfloat16, torch.float32):
            a = torch.zeros(2, dtype=t)
            self.assertEqual(probe.mismatches(["a"], [a], [-a]), dict(a=2))
