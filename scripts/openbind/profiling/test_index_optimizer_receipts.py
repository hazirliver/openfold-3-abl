"""Exercise the local and streamed indexed optimizer checks without PyTorch."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import index_optimizer_receipts as receipts


class OptimizerReceipts(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.summary = dict(
            updates=40,
            sums=120,
            ema_fields=195600,
            resets=40,
            disabled_steps=7,
            clipped=2,
            disabled_masks=[0, 1, 6, 24, 192],
            clipped_masks=[1, 0, 0, 0, 128],
        )
        for rank in range(8):
            folder = self.root / f"rank-{rank}"
            folder.mkdir()
            pairs = []
            for i in range(5):
                disabled = 243 if self.summary["disabled_masks"][i] & (1 << rank) else 0
                opt = dict(
                    rank=rank,
                    step=201 + i,
                    exact=1,
                    parameters=4147,
                    elements=368293788,
                    disabled=disabled,
                    missing=0,
                    clipped=int((i, rank) in ((0, 0), (4, 7))),
                    active=4147 - disabled,
                    reset=1,
                    samples=8,
                    reductions=3,
                    full=3904 if i else 4147,
                    zero=0,
                    sparse=243 if i else 0,
                    fields=4890,
                    updated=4890,
                    bytes=2286125420,
                )
                pairs.append(dict(rank=rank, step=201 + i, optimizer=opt))
            self.path = folder / "update-checks.json"
            self.path.write_text(json.dumps(pairs))
        self.original = self.path.read_text()

    def test_readers(self):
        self.assertEqual(receipts.verify(self.root), self.summary)
        namespace = {}
        exec(receipts.emit(), namespace)
        self.assertEqual(namespace["verify"](self.root), self.summary)
        self.assertEqual(receipts.validate(self.summary), self.summary)
        self.path.write_text(self.original.replace('"rank": 7', '"rank": 6'))
        with self.assertRaises(ValueError):
            namespace["verify"](self.root)

    def test_last_rank(self):
        for change in (
            {"rank": 6},
            {"step": 204},
            {"exact": True},
            {"reset": 0},
            {"parameters": 4146},
            {"elements": 1},
            {"reductions": 2},
            {"samples": 16},
            {"clipped": 2},
            {"active": 4147},
            {"active": 3903, "missing": 1},
            {"disabled": 0, "active": 4147},
            {"full": 4147, "sparse": 0},
            {"zero": 1},
            {"updated": 4889},
            {"bytes": 2286125419},
            {"extra": 1},
        ):
            rows = json.loads(self.original)
            rows[-1]["optimizer"].update(change)
            self.path.write_text(json.dumps(rows))
            with self.subTest(change=change), self.assertRaises(ValueError):
                receipts.verify(self.root)

    def test_structure(self):
        rows = json.loads(self.original)
        for text in (
            json.dumps(rows[:-1]),
            json.dumps(rows[:-1] + [dict(rows[-1], rank=6)]),
            json.dumps(rows[:-1] + [dict(rank=7, step=205)]),
            self.original.replace('"exact": 1', '"exact": 0, "exact": 1'),
        ):
            self.path.write_text(text)
            with self.assertRaises(ValueError):
                receipts.verify(self.root)

    def test_files(self):
        for extra in ("optimizer-checks.json", "receiver.json"):
            path = self.path.with_name(extra)
            path.touch()
            with self.assertRaises(ValueError):
                receipts.verify(self.root)
            path.unlink()
        extra = self.root / "rank-8"
        extra.mkdir()
        path = extra / self.path.name
        path.touch()
        with self.assertRaises(ValueError):
            receipts.verify(self.root)
        path.unlink()
        moved = self.path.rename(self.root / "copy.json")
        with self.assertRaises(ValueError):
            receipts.verify(self.root)
        self.path.symlink_to(moved)
        with self.assertRaises(ValueError):
            receipts.verify(self.root)

    def test_local(self):
        for change in (
            {"updates": 40.0},
            {"sums": 119},
            {"ema_fields": 195599},
            {"resets": 39},
            {"disabled_steps": 8},
            {"disabled_masks": [1, 0, 6, 24, 192]},
            {"disabled_masks": [0, 0, 7, 24, 192]},
            {"clipped_masks": [1, 0, 0, 0, 256]},
            {"clipped_masks": [True, 0, 0, 0, 128]},
            {"clipped": 0},
            {"unexpected": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                receipts.validate(self.summary | change)
        no_clip = self.summary | dict(clipped=0, clipped_masks=[0] * 5)
        self.assertEqual(receipts.validate(no_clip), no_clip)


if __name__ == "__main__":
    unittest.main()
