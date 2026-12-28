"""Check the seed-43 two-node power reader with local campaign fixtures."""

import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index16_seed_power as power
from scripts.openbind.profiling import rerun, test_index16_seed_check
from scripts.openbind.profiling import test_index16_seed_pair as staged
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_pair_power import collect


def synthetic(tmp):
    """Use only the local shell stubs from the seed-43 reader tests."""
    tools, env, _, control = staged.references(tmp, tmp / "sim")
    for name in ("ssh", "sbatch", "squeue", "sinfo"):
        if shutil.which(name, path=env["PATH"]) != str(tmp / "bin" / name):
            raise AssertionError("Missing local stub")
    calls = tmp / "calls"
    result = staged.invoke(staged.run, tools, dict(env, CALLS=str(calls)), "--submit")
    if result.returncode:
        raise AssertionError(result.stderr)
    root = Path(calls.read_text().splitlines()[0].split()[-6]).parents[2]
    staged.complete(root, control)
    # Make node B distinguishable and separate gauge from counter watts.
    for rank in range(8, 16):
        path = root / "observations" / staged.pair.KEYS[1] / f"gpu-{rank:05d}.json"
        record = power.card.read(path)
        for tick in record["samples"]:
            tick.update(watts=608, mj=(tick["t"] - 100000) * 600000, gpu=95)
        write(path, record)
    result = collect(
        root,
        "import json\nfrom pathlib import Path\n"
        "from scripts.openbind.profiling import index16_pair as pair\n"
        f"print(json.dumps(pair.extract(Path.cwd(), *{staged.JOBS!r})))",
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    matrix = [[[30.0] * 16 for _ in range(12)] for _ in staged.JOBS]
    blocks = dict(
        crop=768,
        jobs=list(staged.JOBS),
        train_seed=43,
        parent_job=8529,
        audit_job=9673,
        rank_seconds=matrix,
        **power.paired_blocks.summarize(matrix, [2.0, 2.0], world=16),
    )
    return root, json.loads(result.stdout), blocks


class Staged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, timing, blocks = synthetic(tmp)
        # The synthetic audit has artificial token counts, worker IDs and sources.
        cls.enterClassContext(
            patch.object(power, "_receipts", return_value=(timing, blocks))
        )
        cls.enterClassContext(patch.object(power, "MATRIX", ""))
        cls.reader = cls.root / "candidate/src" / staged.pair.TOOLS / "index16_pair.py"
        with patch.multiple(
            power,
            JOBS=staged.JOBS,
            PLAN=rerun.sha(cls.root / "plan.json"),
            CAMPAIGN=cls.root.name,
            READER=rerun.sha(cls.reader),
            HELPERS=rerun.sha(cls.root / "candidate/preflight/helpers"),
        ):
            cls.code = power.emit()
        result = collect(cls.root, cls.code)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.data = json.loads(result.stdout)

    def refused(self, code):
        result = collect(self.root, code)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertNotIn(str(self.root), result.stderr)

    def test_export(self):
        self.assertIn("pair.extract(root, *JOBS)", self.code)
        for token in (str(self.root), "worker-", "device", "example", "rank-"):
            self.assertNotIn(token, json.dumps(self.data))
        for path, old, new in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (self.root / "run_pair.sh", "#!/bin/bash", "#!/bin/sh"),
            (self.reader, "def extract(", "def fake("),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                self.refused(self.code)
        self.refused(self.code.replace(str(staged.JOBS), str(staged.JOBS[::-1])))
        self.refused(self.code.replace(str(power.DRAWS), str(power.boards.DRAWS)))

    def test_reconcile(self):
        with self.assertRaises(ValueError):
            power.check(self.data)
        stamp = power.check(self.data, candidate=True)
        with patch.object(power, "MATRIX", stamp):
            report = power.report(self.data)
            self.assertIn("Indexed job 9892 ran before control 9893", report)
            self.assertIn("100.00 → 97.50 | 630.0 → 615.0", report)
            self.assertIn("100.00 → 95.00 | 630.0 → 600.0", report)
            self.assertIn("100.0 → 50.0 | 100.0 → 50.0", report)
            for r, count in enumerate((49, 39, 39, 53)):
                self.assertIn(f"| Recycles {r} | 0/{count}", report)
        with patch.object(power, "MATRIX", "0" * 64), self.assertRaises(ValueError):
            power.check(self.data, candidate=True)
        for change in (
            dict(extra="private"),
            dict(version=True),
            dict(draws=power.boards.digest(power.boards.DRAWS)),
            dict(timing="0" * 64),
            dict(blocks="0" * 64),
            dict(control=self.data["indexed"]),
            dict(indexed=self.data["indexed"][::-1]),
            dict(indexed=self.data["indexed"][:-1]),
        ):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                power.check(self.data | change, candidate=True)

    def test_cell_and_block_order(self):
        row = self.data["indexed"][-1]
        for k, value in ((0, True), (3, -1), (5, 0), (6, 550), (7, 92)):
            changed = [*row[0]]
            changed[k] = value
            arm = [*self.data["indexed"][:-1], [changed, *row[1:]]]
            with self.subTest(column=k), self.assertRaises(ValueError):
                power.check(self.data | dict(indexed=arm), candidate=True)
        shifted = [cell.copy() for cell in row]
        for i, delta in ((0, 0.01), (-1, -0.01)):
            shifted[i][4] += delta
            shifted[i][5] += 600 * delta
        with self.assertRaises(ValueError):
            arm = [*self.data["indexed"][:-1], shifted]
            power.check(self.data | dict(indexed=arm), candidate=True)


class Published(unittest.TestCase):
    def test_pins(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        folder = power.campaign.stage(tmp / "pilot")
        self.assertEqual(rerun.sha(folder / "index16_pair.py"), power.READER)
        text = subprocess.check_output(
            power.campaign.command(folder, staged.fixture.HOSTS),
            cwd=folder.parents[2],
            text=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(text)
        power.campaign.verify(plan)
        raw = (json.dumps(plan, indent=2) + "\n").encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), power.PLAN)
        self.assertEqual(plan["launcher_sha256"], power.LAUNCHER)
        for side in ("baseline", "candidate"):
            self.assertEqual(plan["manifests"][side + "/helpers"], power.HELPERS)

    def test_receipts(self):
        pair, blocks = test_index16_seed_check.fixture(power.JOBS)
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        shape = "stack16-optimizer-768.json"
        shutil.copyfile(power.card.ROOT / shape, root / shape)
        timing = root / f"{power.STEM}-pair.json"
        path = root / f"{power.STEM}-pair-blocks.json"
        write(timing, pair)
        write(path, blocks)
        with patch.object(power.card, "ROOT", root):
            code = power.emit()
            compile(code, "export", "exec")
            self.assertIn("JOBS = (9893, 9892)", code)
            for value in (power.PLAN, power.HELPERS, power.READER, power.LAUNCHER):
                self.assertIn(value, code)
            for value in (pair, blocks, power.DRAWS):
                self.assertIn(power.boards.digest(value), code)
            for p, row, changes in (
                (timing, pair, dict(train_seed=42)),
                (timing, pair, dict(index_smoke_job=9887)),
                (path, blocks, dict(jobs=list(power.JOBS[::-1]))),
                (path, blocks, dict(audit_job=8432)),
            ):
                write(p, row | changes)
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    power.emit()
                write(p, row)

    def test_bound_receipt(self):
        if not power.MATRIX:
            self.skipTest("Power receipt pending")
        data = power.card.read(power.card.ROOT / f"{power.STEM}-power.json")
        self.assertEqual(power.check(data), power.MATRIX)
        self.assertIn("Node B", power.report(data))
