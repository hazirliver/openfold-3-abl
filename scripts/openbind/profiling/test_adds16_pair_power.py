"""Offline checks for the fused-first two-node board export."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds16_pair_power as power
from scripts.openbind.profiling import rerun, test_adds16_pair_check, test_stack16
from scripts.openbind.profiling import test_adds16_pair as fixture
from scripts.openbind.profiling.test_adds16_pair_launch import HOSTS
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_pair_power import collect
from scripts.openbind.summarize import load_run


def synthetic(stage):
    """Use the real seed-42 recycle schedule throughout the synthetic archives."""
    source = test_stack16.fixture

    def with_draws(*args):
        folder, run = source(*args)
        for path in (run / "metrics").glob("rank-*.jsonl"):
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            for row, draw in zip(rows[1:-2], power.base.boards.DRAWS, strict=True):
                row["microbatches"][0]["recycles"] = draw
            test_stack16.lines(path, rows)
        write(run / "summary.json", load_run(run)[0])
        return folder, run

    with patch.object(test_stack16, "fixture", with_draws):
        root, _, _ = fixture.paired(stage)
    # Distinguish the nodes and the sampled power gauge from the energy counter.
    for rank in range(8, 16):
        path = root / "observations" / fixture.KEYS[1] / f"gpu-{rank:05d}.json"
        record = power.base.card.read(path)
        for tick in record["samples"]:
            tick.update(watts=608, mj=(tick["t"] - 100000) * 600000, gpu=95)
        write(path, record)
    result = collect(
        root,
        "import json\nfrom pathlib import Path\n"
        "from scripts.openbind.profiling import adds16_pair as pair\n"
        f"print(json.dumps(pair.extract(Path.cwd(), *{fixture.JOBS!r})))",
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    ranks = [[[30.0] * 16 for _ in range(12)] for _ in fixture.JOBS]
    blocks = dict(
        crop=768,
        jobs=list(fixture.JOBS),
        rank_seconds=ranks,
        **power.base.paired_blocks.summarize(ranks, [2.0, 2.0], world=16),
    )
    return root, json.loads(result.stdout), blocks


class Staged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        root, timing, blocks = synthetic(stage)
        cls.root = root
        # Synthetic runs use dummy token counts, learning rates and placement.
        cls.enterClassContext(
            patch.object(power, "_receipts", return_value=(timing, blocks))
        )
        cls.enterClassContext(patch.object(power, "MATRIX", ""))
        with patch.multiple(
            power,
            PLAN=rerun.sha(root / "plan.json"),
            HELPERS=rerun.sha(root / "candidate/preflight/helpers"),
        ):
            cls.code = power.emit(root.name)
        result = collect(root, cls.code)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.data = json.loads(result.stdout)

    def refused(self, code):
        result = collect(self.root, code)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertNotIn(str(self.root), result.stderr)

    def test_staged_identity(self):
        self.assertIn("pair.extract(root, *JOBS)", self.code)
        self.assertIn('attempt(root, "candidate", key)', self.code)
        self.assertNotIn("index16_pair", self.code)
        for token in (str(self.root), "one,two", "device", "example", "rank-"):
            self.assertNotIn(token, json.dumps(self.data))
        for path, old in (
            (self.root / "plan.json", '"crop": 768'),
            (self.root / "run_pair.sh", "#!/bin/bash"),
            (
                self.root / "candidate/src" / fixture.pair.TOOLS / "adds16_pair.py",
                "def extract(",
            ),
            (self.root / "baseline/preflight/helpers", "  "),
        ):
            with self.subTest(path=path), replaced(path, old, old + "changed"):
                self.refused(self.code)
        self.refused(self.code.replace(str(fixture.JOBS), str(fixture.JOBS[::-1])))
        self.refused(self.code.replace(self.root.name, "repeat-12345678"))

    def cli(self, key):
        with (
            patch.object(sys, "argv", ["power", key]),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.data))),
            redirect_stdout(io.StringIO()) as output,
        ):
            power.main()
        return output.getvalue()

    def test_report_and_matrix(self):
        roles = power.base.ROLES
        with self.assertRaises(ValueError):
            power.check(self.data)
        stamp = self.cli("--candidate-digest").strip()
        self.assertEqual(power.base.boards.digest(self.data), stamp)
        with patch.object(power, "MATRIX", stamp):
            self.assertEqual(json.loads(self.cli("--check")), self.data)
            report = self.cli("--report")
            a, b = fixture.JOBS
            self.assertIn(f"Fused job {b} ran before original {a}", report)
            self.assertIn("original → fused", report)
            self.assertNotIn("index", report)
            self.assertIn("100.00 → 97.50 | 630.0 → 615.0", report)
            self.assertIn("100.00 → 95.00 | 630.0 → 600.0", report)
            self.assertIn("100.0 → 50.0 | 100.0 → 50.0", report)
            self.assertIn("| Recycles 0 | 0/49", report)
            self.assertIn("| Recycles 3 | 0/40", report)
        self.assertEqual(power.base.ROLES, roles)
        with patch.object(power, "MATRIX", "0" * 64), self.assertRaises(ValueError):
            power.check(self.data, candidate=True)

    def test_node_windows_and_blocks(self):
        for bad in (
            dict(extra=0),
            dict(version=True),
            dict(blocks="0" * 64),
            dict(draws=power.base.boards.digest(power.base.boards.DRAWS43)),
            dict(timing="0" * 64),
            dict(fused=self.data["original"]),
            dict(fused=self.data["fused"][::-1]),
            dict(original=self.data["original"][:-1]),
        ):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                power.check(self.data | bad, candidate=True)
        row = self.data["fused"][-1]
        for index, value in ((0, True), (3, -1), (5, 0), (6, 550), (7, 90)):
            wrong = row[0].copy()
            wrong[index] = value
            changed = [*self.data["fused"][:-1], [wrong, *row[1:]]]
            with self.subTest(index=index), self.assertRaises(ValueError):
                power.check(self.data | dict(fused=changed), candidate=True)
        # Preserve rank totals but move time and energy between timing blocks.
        shifted = [cell.copy() for cell in row]
        for i, delta in ((0, 0.01), (-1, -0.01)):
            shifted[i][4] += delta
            shifted[i][5] += 600 * delta
        changed = [*self.data["fused"][:-1], shifted]
        with self.assertRaises(ValueError):
            power.check(self.data | dict(fused=changed), candidate=True)


class Receipts(unittest.TestCase):
    def test_cadence_and_token_efficiency(self):
        # The staged fixtures have constant step times. Exercise the percentile
        # boundaries on the real 9888/9889 measurements with the additions roles.
        pair, blocks = test_adds16_pair_check.fixture()
        data = power.base.card.read(
            power.base.card.ROOT / "group-index-batch-768-2x8-power.json"
        )
        matrix = dict(original=data["control"], fused=data["indexed"])
        arm = pair["original"]
        times = sorted(
            max(cell[4] for cell in step)
            for step in zip(*matrix["original"], strict=True)
        )

        def check():
            # Refresh the timing hash so only the numeric reconciliation can fail.
            receipt = power.base._header(pair, blocks) | matrix
            return power.check(receipt, candidate=True)

        with (
            patch.object(power, "_receipts", return_value=(pair, blocks)),
            patch.object(power, "MATRIX", ""),
        ):
            check()
            for target, key, stale in (
                (arm, "p50_max_rank_seconds", times[89]),
                (arm, "p95_max_rank_seconds", times[171]),
                (arm["telemetry"], "tokens_j", 2 * arm["telemetry"]["tokens_j"]),
            ):
                with (
                    self.subTest(key=key),
                    patch.dict(target, {key: stale}),
                    self.assertRaises(ValueError),
                ):
                    check()

    def test_dry_pins(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        folder = power.launch.stage(tmp / "pilot")
        self.assertEqual(rerun.sha(folder / "adds16_pair.py"), power.READER)
        plan_text = subprocess.check_output(
            power.launch.command(folder, HOSTS), cwd=folder.parents[2], text=True
        )
        plan, _ = json.JSONDecoder().raw_decode(plan_text)
        power.launch.verify(plan)
        raw = (json.dumps(plan, indent=2) + "\n").encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), power.PLAN)
        for side in ("baseline", "candidate"):
            self.assertEqual(plan["manifests"][side + "/helpers"], power.HELPERS)

    def test_receipt_binding(self):
        # Use different fixture IDs from the private simulation.
        jobs = tuple(j + 10 for j in fixture.JOBS)
        pair, blocks = test_adds16_pair_check.fixture(jobs)
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        shape = "stack16-optimizer-768.json"
        shutil.copyfile(power.base.card.ROOT / shape, root / shape)
        timing = root / f"{power.STEM}-pair.json"
        path = root / f"{power.STEM}-pair-blocks.json"
        write(timing, pair)
        write(path, blocks)
        name = "repeat-ABCD1234"
        with patch.object(power.base.card, "ROOT", root):
            code = power.emit(name)
            compile(code, "export", "exec")
            self.assertIn(f"JOBS = {jobs!r}", code)
            for value in (
                name,
                power.PLAN,
                power.READER,
                power.HELPERS,
                power.LAUNCHER,
            ):
                self.assertIn(value, code)
            for value in (pair, blocks, power.base.boards.DRAWS):
                self.assertIn(power.base.boards.digest(value), code)
            for bad in ("", "../" + name, name + "/"):
                with self.assertRaises(ValueError):
                    power.emit(bad)
            for p, row, changes in (
                (timing, pair, dict(trial_first=False)),
                (timing, pair, dict(additions_smoke_job=9513)),
                (timing, pair, dict(audit_job=9673)),
                (path, blocks, dict(jobs=list(reversed(jobs)))),
                (path, blocks, dict(train_seed=43)),
            ):
                write(p, row | changes)
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    power.emit(name)
                write(p, row)
