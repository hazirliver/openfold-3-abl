"""Reject wrong-arm, raw-source and incomplete synthetic VJP receipts."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_output_leaf as probe
from scripts.openbind.profiling.test_hopper_checks import stage
from scripts.openbind.profiling.test_output_gate_receipt import example


class CheckLeaf(unittest.TestCase):
    def test_export(self):
        old = example()
        proof = dict(
            ptx_wgmma=0,
            sass_hgmma=0,
            registers=32,
            shared_bytes=0,
            spills=0,
            local_ops=0,
        )
        row = dict(old, **probe.metadata(), vjp_kernel=proof)
        with self.assertRaises(ValueError):
            probe.validate(dict(row, vjp_kernel=dict(proof, spills=1)))
        with self.assertRaises(ValueError):
            probe.validate(old)
        with self.assertRaises(ValueError):
            probe.previous.validate(row)
        probe.previous.receipt.validate(old)
        with self.assertRaises(ValueError):
            probe.previous.receipt.validate(row)
        record = dict(job_id=9751, experiment=probe.EXPERIMENT, crop=768, records=[row])
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(probe.checks.SOURCES, {probe.EXPERIMENT: probe.FILES}),
        ):
            root = Path(d).resolve()
            out = stage(root, record)
            (root / "selection").write_text("output-leaf 768 worker-7\n")
            (out / "check.log").write_text(json.dumps(row))
            digest = hashlib.sha256((root / "hopper.sha256").read_bytes()).hexdigest()
            self.assertEqual(
                probe.export(root, 9751, digest), dict(record, manifest_sha256=digest)
            )
            for job, pin in ((9750, digest), (9751, "b" * 64)):
                with self.assertRaises(ValueError):
                    probe.export(root, job, pin)
            (root / "scripts/openbind/profiling/output_gate_leaf.py").write_text(
                "changed"
            )
            with self.assertRaises(ValueError):
                probe.export(root, 9751, digest)
