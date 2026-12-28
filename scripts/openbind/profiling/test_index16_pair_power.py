"""Rehearse the isolated power export and validate its numerical gates on CPU."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import index16_pair_power as power
from scripts.openbind.profiling import rerun, test_index16_pair, test_stack16
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.summarize import load_run


def synthetic(stage):
    """Use the fixed recycle schedule and make the second node distinguishable."""
    fixture = test_stack16.fixture

    def with_draws(*args):
        folder, run = fixture(*args)
        for path in (run / "metrics").glob("rank-*.jsonl"):
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            for row, count in zip(rows[1:-2], power.boards.DRAWS, strict=True):
                row["microbatches"][0]["recycles"] = count
            test_stack16.lines(path, rows)
        write(run / "summary.json", load_run(run)[0])
        return folder, run

    with patch.object(test_stack16, "fixture", with_draws):
        root, _, _ = test_index16_pair.paired(stage, power.CAMPAIGN, power.JOBS)
    for rank in range(8, 16):
        file = root / "observations" / pair.KEYS[1] / f"gpu-{rank:05d}.json"
        row = pair.read(file)
        for tick in row["samples"]:
            tick.update(watts=608, mj=(tick["t"] - 100000) * 600000, gpu=95)
        write(file, row)
    raw = collect(
        root,
        "import json\nfrom pathlib import Path\n"
        "from scripts.openbind.profiling import index16_pair as pair\n"
        f"print(json.dumps(pair.extract(Path.cwd(),*{power.JOBS!r}),allow_nan=False))",
    )
    if raw.returncode:
        raise AssertionError(raw.stderr)
    timing = json.loads(raw.stdout)
    matrix = [[[30.0] * 16 for _ in range(12)] for _ in power.JOBS]
    blocks = dict(
        crop=768,
        jobs=list(power.JOBS),
        rank_seconds=matrix,
        **power.paired_blocks.summarize(matrix, [2.0, 2.0], world=16),
    )
    return root, timing, blocks


def collect(root, code):
    return subprocess.run(
        [sys.executable, "-BS", "-"],
        cwd=root,
        env=dict(PYTHONPATH="candidate/src"),
        input=code,
        text=True,
        capture_output=True,
    )


class Staged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.timing, cls.blocks = synthetic(stage)
        # The synthetic timing fixture has artificial token counts and lacks
        # the two private placement guards inserted by the archived launcher.
        cls.enterClassContext(
            patch.object(power, "_receipts", return_value=(cls.timing, cls.blocks))
        )
        cls.enterClassContext(patch.object(power, "MATRIX", ""))
        with patch.object(power, "PLAN", rerun.sha(cls.root / "plan.json")):
            cls.code = power.emit()
        result = collect(cls.root, cls.code)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.data = json.loads(result.stdout)

    def test_source(self):
        self.assertEqual(rerun.sha(rerun.HERE / "index16_pair.py"), power.READER)
        self.assertIn(power.PLAN, power.emit())
        self.assertIn("pair.extract(root, *JOBS)", self.code)
        self.assertIn("JOBS = (9888, 9889)", self.code)
        for token in (str(self.root), "one,two", "device", "example", "rank-"):
            self.assertNotIn(token, json.dumps(self.data))
        path = self.root / "candidate/src/scripts/openbind/profiling/index16_pair.py"
        for target, old, new in (
            (self.root / "plan.json", '"crop": 768', '"crop": 384'),
            (path, "def extract(", "def fake("),
        ):
            with self.subTest(target=target), replaced(target, old, new):
                result = collect(self.root, self.code)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertNotIn(str(self.root), result.stderr)

    def test_reconcile(self):
        with self.assertRaises(ValueError):
            power.check(self.data)
        stamp = power.check(self.data, candidate=True)
        with patch.object(power, "MATRIX", stamp):
            text = power.report(self.data)
            self.assertIn("| Node A | 0/180", text)
            self.assertIn("| Node B | 0/180", text)
            self.assertIn("100.00 → 97.50 | 630.0 → 615.0", text)
            self.assertIn("100.00 → 95.00 | 630.0 → 600.0", text)
            self.assertIn("100.0 → 50.0 | 100.0 → 50.0", text)
            self.assertIn("| Recycles 0 | 0/49", text)
            self.assertIn("| Recycles 3 | 0/40", text)
            with self.assertRaises(ValueError):
                power.check(self.data | {"version": True})
        for bad in (
            {"extra": 1},
            {"blocks": "0" * 64},
            {"draws": "0" * 64},
            {"timing": "0" * 64},
            {"indexed": self.data["indexed"][:-1]},
            {"indexed": self.data["indexed"][::-1]},
        ):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                power.check(self.data | bad, candidate=True)

    def test_mutations(self):
        for field, value in (
            (0, True),
            (0, 2),
            (1, 1),
            (2, 2),
            (3, -1),
            (4, float("nan")),
            (5, 1),
            (6, 610),
            (7, 98),
        ):
            bad = copy.deepcopy(self.data)
            bad["indexed"][15][-1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                power.check(bad, candidate=True)
        bad = copy.deepcopy(self.data)
        # Same total rank time, energy and activity, wrong allocation to blocks.
        row = bad["indexed"][15]
        for position, delta in ((0, 0.01), (-1, -0.01)):
            row[position][4] += delta
            row[position][5] += 600 * delta
        with self.assertRaises(ValueError):
            power.check(bad, candidate=True)

    def test_telemetry(self):
        for key in ("gpu", "gpu_spread", "joules", "watts", "j_update"):
            rows = self.timing["indexed"]["node_telemetry"]
            with (
                self.subTest(key=key),
                patch.dict(rows[1], {key: rows[1][key] + 0.1}),
                self.assertRaises(ValueError),
            ):
                power._arm(
                    self.data["indexed"],
                    self.timing["indexed"],
                    self.blocks["rank_seconds"][1],
                )


class Published(unittest.TestCase):
    def test_pins(self):
        from scripts.openbind.profiling import index16_pair_quality as quality

        pins = quality.pins(quality.snapshot())
        self.assertEqual((power.PLAN, power.READER), (pins["plan"], pins["reader"]))

    def test_receipt_binding(self):
        from scripts.openbind.profiling import test_hopper_scorecard as fixtures

        timing, _ = fixtures.index16_receipts()
        card = power.card
        blocks = fixtures.block_receipt(card.INDEX16, timing)
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        shape = "stack16-optimizer-768.json"
        (root / shape).write_bytes((card.ROOT / shape).read_bytes())
        write(root / f"{power.STEM}-pair.json", timing)
        path = root / f"{power.STEM}-pair-blocks.json"
        write(path, blocks)
        with patch.object(card, "ROOT", root):
            code = power.emit()
            compile(code, "export", "exec")
            self.assertIn(power.boards.digest(blocks), code)
            self.assertIn(power.boards.digest(timing), code)
            blocks["rank_seconds"][1][-1][-1] += 1
            write(path, blocks)
            with self.assertRaises(ValueError):
                power.emit()

    def test_bound_receipt(self):
        if not power.MATRIX:
            self.skipTest("Power matrix has not been bound yet")
        path = power.card.ROOT / f"{power.STEM}-power.json"
        data = power.card.read(path)
        self.assertEqual(power.check(data), power.MATRIX)
        self.assertIn("Node B", power.report(data))
        self.assertIn(power.PLAN, power.emit())
