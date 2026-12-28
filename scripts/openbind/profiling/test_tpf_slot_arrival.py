"""Synthetic calibrated clocks, late-rank switches and anonymous export checks."""

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import phase_clock, phase_energy
from scripts.openbind.profiling import tpf_slot_arrival as probe
from scripts.openbind.profiling.test_phase_clock import BASE, example


def fixture(root):
    phases = root / "observations/candidate-phases"
    metrics = root / "candidate/runs/compare-turbo-768-9333/metrics"
    phases.mkdir(parents=True)
    metrics.mkdir(parents=True)
    totals = Counter()
    records, ranks = [], []
    for rank in range(8):
        record = example()
        shift = rank * 1_000_000
        for k in ("start_ns", "end_ns"):
            record[k] = [t + shift for t in record[k]]
        for span in record["spans"]:
            span["host_ns"] = [t + shift for t in span["host_ns"]]
        records.append(record)
        base = phase_clock.host_ns(record, 0)
        end = phase_clock.host_ns(record, record["elapsed_ms"]) - base
        ranks.append(dict(seconds=end / 1e9))
        for name, a, b in phase_energy.segments(record, base, end):
            totals[name] += b - a
        (phases / f"phase-{rank:05d}.json").write_text(json.dumps(record))
        (metrics / f"rank-{rank:05d}.jsonl.partial").write_text(
            "".join(
                json.dumps(
                    dict(event="update", step=s, microbatches=[dict(recycles=1)])
                )
                + "\n"
                for s in range(201, 245)
            )
        )
    summary = {k: dict(seconds=ns / 1e9) for k, ns in totals.items()}
    summary["pairformer_stack"]["segments"] = 384
    return dict(
        ranks=ranks,
        phases=summary,
        sync_windows=[
            dict(node=0, **w)
            for w in phase_energy.collective_windows(records, per_node=8)
        ],
    )


class Arrival(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.proof = fixture(cls.root)
        source = probe.emit()
        compile(source, "reader", "exec")
        code, marker, _ = source.partition(probe.CALL)
        assert marker
        env = {}
        exec(code, env)
        cls.rows = env["collect"](
            cls.root, 9333, env["intervals"], env["segments"], env["clock"].host_ns
        )

    def test_relative_clocks(self):
        data = dict(proof=self.proof, rows=self.rows)
        with patch.object(probe, "_published", return_value=(self.proof, None)):
            self.assertEqual(probe.validate(data, 9333), self.rows)
            with self.assertRaises(ValueError):
                probe.validate(dict(data, proof=dict(self.proof, extra=1)), 9333)
        self.assertNotIn(str(BASE)[:12], json.dumps(self.rows))
        rank = self.rows["steps"][1][2][6]
        self.assertEqual(rank[0], 6_000_000)
        self.assertAlmostEqual((rank[1] - rank[0]) / 1e6, 940, places=5)
        self.assertAlmostEqual(rank[2] / 1e6, 79, places=5)
        self.assertAlmostEqual(rank[3] / 1e6, 225, places=5)
        self.assertAlmostEqual(rank[4] / 1e6, 230, places=5)
        self.assertAlmostEqual(rank[5] / 1e6, 60, places=5)
        text = probe._render([self.rows["steps"]] * 3)
        self.assertIn("| 9333 | All | 24 | +0.0 |", text)
        self.assertIn("| 244 | 1 |", text)

    def test_bad_durations(self):
        for field in range(6):
            rows = deepcopy(self.rows)
            rows["steps"][16][2][7][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                probe._reconcile(rows, self.proof, None)
        for change in (
            lambda d: d.update(extra=["private"]),
            lambda d: d["steps"].pop(),
            lambda d: d["steps"].reverse(),
            lambda d: d["steps"][0].__setitem__(1, True),
            lambda d: d["steps"][0][2][0].append(5),
            lambda d: d["tails"].__setitem__(0, 2**63),
        ):
            rows = deepcopy(self.rows)
            change(rows)
            with self.assertRaises(ValueError):
                probe._reconcile(rows, self.proof, None)

    def test_switch_and_slowdown(self):
        def row(entry, forward, backward):
            return [0, entry * 10**6, 0, forward * 10**6, backward * 10**6, 0]

        original = [row(900, 100, 400), row(1000, 100, 500)]
        faster = [row(900, 100, 400), row(1000, 120, 280)]
        result = probe.estimate(original, faster, original)
        self.assertEqual(result, probe.Estimate(-10, 110, 100, True))
        # A faster second rank was already early under the delivery schedule.
        delivery = original[::-1]
        self.assertEqual(probe.estimate(original, faster, delivery).exposed, 0)
        self.assertEqual(probe.estimate(faster, original, original).exposed, -200)

    def test_restricted_reader(self):
        for job in (9334, 9665, 0):
            proc = subprocess.run(
                [sys.executable, "-BS", "-", str(job)],
                input=probe.emit(),
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, "")
            self.assertNotIn(str(Path.cwd()), proc.stderr)

    @unittest.skipUnless(
        all(
            (probe.prior.ROOT / f"tpf-slot-arrival-{j}.json").is_file()
            for j in (9333, 9349)
        ),
        "awaiting the two controls",
    )
    def test_prior_rank_clocks(self):
        for job in (9333, 9349):
            root = probe.prior.ROOT
            rows = probe.sync.safe_read(root / f"tpf-slot-arrival-{job}.json")
            proof, _ = probe._published(root, job)
            data = dict(proof=proof, rows=rows)
            output = subprocess.check_output(
                [sys.executable, "-BS", "-m", probe.__name__, "--validate", str(job)],
                input=json.dumps(data).encode(),
            )
            self.assertEqual(json.loads(output), rows)
            # Swap 1 ns between phases without changing any phase or rank total.
            first, second = rows["steps"][7][2][:2]
            first[3] += 1
            first[4] -= 1
            second[3] -= 1
            second[4] += 1
            with self.assertRaises(ValueError):
                probe.validate(data, job)

    @unittest.skipUnless(
        all(
            (probe.prior.ROOT / f"tpf-slot-arrival-{j}.json").is_file()
            for j in probe.JOBS
        ),
        "awaiting all three anonymous exports",
    )
    def test_published(self):
        self.assertEqual(
            subprocess.check_output(
                [sys.executable, "-BS", "-m", probe.__name__, "--report"], text=True
            ),
            probe.report() + "\n",
        )
