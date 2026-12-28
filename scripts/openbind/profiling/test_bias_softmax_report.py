"""Bind the softmax-only probe to its exact H100, inputs and manifest."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import bias_softmax_report as reader
from scripts.openbind.profiling.test_check_bias_softmax import example
from scripts.openbind.profiling.test_hopper_checks import stage


class Report(unittest.TestCase):
    def test_replay(self):
        row = example()
        data = dict(job_id=9800, experiment=reader.EXPERIMENT, crop=768, records=[row])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(reader.checks.SOURCES, {reader.EXPERIMENT: reader.FILES}),
        ):
            root = Path(directory).resolve()
            out = stage(root, data)
            (root / "selection").write_text("bias-softmax 768 worker-3\n")
            (out / "check.log").write_text(json.dumps(row))
            digest = hashlib.sha256((root / "hopper.sha256").read_bytes()).hexdigest()
            result = reader.export(root, 9800, digest)
            self.assertEqual(result, dict(data, manifest_sha256=digest))
            for change in (
                dict(job_id=9801),
                dict(manifest_sha256="0" * 64),
                dict(crop=384),
                dict(records=[row, row]),
                dict(records=[]),
                dict(experiment="bias-adds"),
            ):
                with self.assertRaises(ValueError):
                    reader.validate(result | change, 9800, digest)
            for path, bad in (
                (root / "selection", "bias-adds 768 worker-3\n"),
                (root / "job.log", "NVIDIA H100 80GB HBM3, 580.0, 450 W\n"),
                (root / "scripts/openbind/profiling/bias_softmax.py", "altered"),
                (out / "check.log", '{"experiment":0,"experiment":1}'),
            ):
                content = path.read_bytes()
                with self.subTest(path.name), self.assertRaises(ValueError):
                    path.write_text(bad)
                    reader.export(root, 9800, digest)
                path.write_bytes(content)
