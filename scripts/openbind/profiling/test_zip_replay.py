"""Synthetic checks for bounded vs staged CPU receipts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import zip_replay as replay


class ReplayTest(unittest.TestCase):
    def test_install_and_stop(self):
        class Data:
            def create_msa_features(self, value):
                if reader._BoundedArchive == "native":
                    stats["native_members"] += 1
                return value

        original = Data.create_msa_features
        reader = SimpleNamespace(_BoundedArchive="bounded")
        stats = replay.ZERO.copy()
        fake = SimpleNamespace(stats=lambda: stats.copy(), wrap=lambda cls: "native")
        modules = {
            "zip_stream": fake,
            "openfold3.core.data.io.sequence.msa": reader,
            "openfold3.core.data.framework.single_datasets.base_of3": SimpleNamespace(
                BaseOF3Dataset=Data
            ),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            seen = []
            for side in ("baseline", "candidate"):
                replay.install(
                    0,
                    original=seen.append,
                    folder=Path(tmp),
                    rank=0,
                    side=side,
                    stop=44,
                )
                for step in range(50):
                    self.assertEqual(Data().create_msa_features(step), step)
                self.assertEqual(reader._BoundedArchive, "bounded")
                self.assertIs(Data.create_msa_features, original)
                for n in (20, 44):
                    r = json.loads((Path(tmp) / f"{side}-0-{n}.json").read_bytes())
                    self.assertEqual(
                        r["native_members"], 0 if side == "baseline" else n
                    )
            self.assertEqual(stats["native_members"], 44)
            self.assertEqual(seen, [0, 0])

    def test_timed_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in (20, 44, 200):
                for side in ("baseline", "candidate"):
                    for rank in range(8):
                        totals = dict.fromkeys(
                            replay.FIELDS, n if side == "candidate" else 0
                        )
                        row = dict(
                            rank=rank,
                            count=n,
                            elapsed_ns=n * 1000,
                            cpu_ns=n * 900,
                            **totals,
                        )
                        path = root / f"{side}-{rank}-{n}.json"
                        path.write_text(json.dumps(row))
                if n == 20:
                    with self.assertRaises(ValueError):
                        replay.summarize(root, 44)
                else:
                    result = replay.summarize(root, n)
                    window = result["221_244"]
                    self.assertEqual(window["candidate"]["total"]["native_ns"], 8 * 24)
                    self.assertEqual(
                        window["baseline"]["total"]["elapsed_ns"], 8 * 24 * 1000
                    )
                    self.assertEqual(
                        result[f"221_{200 + n}"]["candidate"]["total"]["native_ns"],
                        8 * (n - 20),
                    )
            with self.assertRaises(ValueError):
                replay.summarize(root, 44)
            for change in (
                dict(rank=4),
                dict(count=44),
                dict(extra=1),
                dict(elapsed_ns=0),
                dict(native_members=44),
                dict(native_output_bytes=0),
                dict(native_ns=True),
            ):
                path.write_text(json.dumps({**row, **change}))
                with self.assertRaises(ValueError):
                    replay.summarize(root, 200)
