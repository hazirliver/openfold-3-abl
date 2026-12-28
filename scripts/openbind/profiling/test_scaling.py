"""Scaling reports require verified runs and matched fixed-batch data."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import scaling


class ScalingTest(unittest.TestCase):
    def test_layout_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in scaling.LAYOUTS:
                n, g = map(int, name.split("x"))
                path = root / f"{name}-384"
                path.mkdir()
                plan = dict(
                    nodes=n,
                    per_node=g,
                    crop=384,
                    changes={},
                    candidate_backend="native",
                    manifests={"baseline/core": "x", "candidate/core": "x"},
                )
                timing = dict(seconds=1, speed=1, tokens=100, peak=1)
                run = dict(
                    plan=plan,
                    timings={"native": [timing]},
                    quality={"selection": {"native": 1}},
                )
                summary = dict(
                    complete=True,
                    finite=True,
                    world_size=n * g,
                    distinct_devices=n * g,
                    seconds_per_update=1,
                    provenance=dict(data="a", runtime="b", source=str(n * g)),
                    input_hashes=str(n * g),
                )
                (path / "comparison.json").write_text(json.dumps(run))
                (path / "native-summary.json").write_text(json.dumps(summary))
            scaling.build(root)
            self.assertIn("2.000×", (root / "scaling.html").read_text())
            self.assertEqual(len((root / "scaling.csv").read_text().splitlines()), 4)
            target = root / "2x4-384/native-summary.json"
            bad = json.loads(target.read_text())
            bad["input_hashes"] = "wrong"
            target.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "replay"):
                scaling.build(root)
