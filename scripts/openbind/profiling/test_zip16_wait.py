"""Synthetic two-host diagnostics and published anonymous pacing receipts."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_zip16_depth as fixture
from scripts.openbind.profiling import zip16_wait as reader
from scripts.openbind.profiling.test_graph_depth import replaced, write

NS = reader.NS


def clocks(seconds, stalls):
    ranks = []
    for r in reader.RANKS:
        lag = [-NS] * 200
        for s, rank, delay in stalls:
            if rank == r:
                lag[s - 201] = delay
        ranks.append(
            dict(
                request=[4 * NS * i for i in range(200)],
                lag=lag,
                wait=[max(0, t) + 100 for t in lag],
                seconds={s: seconds for s in reader.STEPS},
                timed=180 * seconds,
                archive_s=180,
                archive_cpu_s=162,
            )
        )
    return ranks


def arm(d, ranks):
    steps = reader.STEPS
    late = [sum(x > 0 for x in r["lag"][20:]) for r in ranks]
    return dict(
        job=9602 if d == 16 else 9603,
        depth=d,
        timed_seconds=max(r["timed"] for r in ranks),
        archive_elapsed_s=180 * 16,
        archive_cpu_s=162 * 16,
        handoff={
            "221_400": dict(
                late=sum(late),
                late_by_rank=late,
                late_steps=sum(
                    any(r["lag"][s - 201] > 0 for r in ranks) for s in steps
                ),
                sum_step_max_wait_s=sum(
                    max(r["wait"][s - 201] for r in ranks) for s in steps
                )
                / NS,
                mean_max_rank_seconds=sum(
                    max(r["seconds"][s] for r in ranks) for s in steps
                )
                / 180,
            )
        },
    )


class Matching(unittest.TestCase):
    def test_disjoint_buckets_and_critical_rank(self):
        x = clocks(4, [(221, 0, NS), (222, 1, NS), (222, 2, 2 * NS), (397, 15, NS)])
        y = clocks(4, [(221, 1, NS), (222, 1, NS), (225, 3, NS)])
        # At 222 two ranks wait concurrently. At 221 the maximum update
        # comes from a different rank from the slowest cumulative one.
        x[1]["seconds"][221] += 2
        x[1]["timed"] += 2
        x[2]["seconds"][222] += 4
        x[2]["timed"] += 4
        result = reader.compare(x, y, dict(depth16=arm(16, x), depth12=arm(12, y)))
        self.assertEqual(result["shared_late_rank_steps"], 1)
        self.assertEqual(result["depth12_only_rank_steps"], 2)
        self.assertEqual(result["depth16_only_rank_steps"], 3)
        self.assertEqual(result["depth16"]["timed_rank"], 2)
        self.assertEqual(result["depth16"]["sum_step_max_update_s"], 726)
        self.assertAlmostEqual(result["depth16"]["sum_step_max_wait_s"], 4.000018)
        self.assertEqual(result["wall_delta_s"], -4)
        self.assertEqual([e["step"] for e in result["events"]], [221, 222, 225, 397])
        self.assertEqual(result["events"][0]["depth16"]["max_update_rank"], 1)
        self.assertEqual(result["events"][1]["depth16"]["late"], [1, 2])
        self.assertEqual(result["groups"]["both"]["wall_delta_s"], -4)
        self.assertEqual(result["groups"]["both"]["steps"], 2)
        self.assertEqual(result["groups"]["neither"]["steps"], 176)
        self.assertEqual(result["depth16"]["first"], 221)
        self.assertEqual(result["depth16"]["last"], 397)

    def test_refill_and_prior_ready(self):
        r = clocks(4, [(221, 0, NS)])[0]
        event = reader._event(r, 221, 16)
        self.assertEqual(event["refill_step"], 205)
        self.assertEqual(event["refill_request_to_ready_s"], 65)
        self.assertEqual(event["ready_interval_s"], 6)
        self.assertAlmostEqual(event["previous_ready_minus_refill_end_s"], 58.9999999)
        self.assertIsNone(event["last_full_request_step"])
        # All 16 prefilled batches arrived by the first request. At the
        # next refill there was a backlog. Keep the original relative clocks.
        r["lag"][:16] = [-i * 4 * NS for i in range(16)]
        self.assertEqual(reader._event(r, 221, 16)["last_full_request_step"], 201)

    def test_on_time_and_inconsistent_receipt(self):
        x = clocks(4, [])
        x[0]["lag"][20] = 0
        x[1]["lag"][19] = 1
        pair = dict(depth16=arm(16, x), depth12=arm(12, x))
        result = reader.compare(x, x, pair)
        self.assertEqual(result["events"], [])
        self.assertIsNone(result["depth16"]["first"])
        self.assertEqual(result["groups"]["neither"]["steps"], 180)
        pair["depth16"]["handoff"]["221_400"]["late"] += 1
        with self.assertRaises(ValueError):
            reader.compare(x, x, pair)


class CpuMatch(unittest.TestCase):
    def test_reconstruct_arrival_gap_and_actual_return(self):
        rows = [[4 * NS, 0, 0, NS] for _ in range(30)]
        rows[4][2] = 2 * NS
        rows[19][1] = -NS
        rows[20] = [7 * NS, NS, 2 * NS, 0]
        # A late target can still precede the actual request. Refill 4
        # returned at 19 seconds and arrival 19 happened at 75 seconds.
        self.assertEqual(reader._paced(rows, 20, 16), (6, 56, False))
        rows[20][2] = 0
        self.assertEqual(reader._paced(rows, 20, 12), (6, 42, True))

    def test_markdown(self):
        result = subprocess.run(
            [sys.executable, "-BS", reader.__file__, "--compare-cpu"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [
            [s.strip() for s in line.strip("|").split("|")]
            for line in result.stdout.splitlines()
            if line.startswith("| 9")
        ]
        self.assertEqual(
            [x[2] for x in rows],
            ["94.114", "92.482", "96.351", "95.249", "82.675", "81.268"],
        )
        self.assertEqual(
            [x[4:] for x in rows],
            [
                ["8", "8", "—"],
                ["7", "13", "—"],
                ["7", "65", "2231"],
                ["4", "5", "2279"],
                ["0", "0", "1743"],
                ["0", "0", "1608"],
            ],
        )
        self.assertIn("no rank barriers", result.stdout)

    def test_reject_drift(self):
        root = Path(reader.__file__).resolve().parents[3]
        record = json.loads(
            (
                root
                / "docs/research/profiling/hopper-20261225"
                / "zip16-bounded-depth-waits.json"
            ).read_bytes()
        )
        self.assertEqual(
            sorted(reader._selected(record)),
            [(8, s) for s in (278, 279, 280, 289)]
            + [(9, s) for s in (221, 222, 226, 251)],
        )
        with (
            patch.object(reader.depth.lead_cpu, "sha", return_value="0" * 64),
            self.assertRaisesRegex(ValueError, "Changed timing archive"),
        ):
            reader.compare_cpu()
        record["events"][0]["arrivals"][0]["depth16"]["refill_wait_s"] += 1
        with self.assertRaises(ValueError):
            reader._selected(record)


class Staged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        fixture.stage_fixture(stage)
        parent = stage / "profiling"
        fixture._decoder_reference(parent / fixture.zip16_receive.REFERENCE)
        fixture._receive_reference(parent / fixture.depth.REFERENCE)
        cls.root = parent / "repeat-depth"
        _, cls.runs = fixture._pair(cls.root)
        for (attempt, _), ranks in zip(
            cls.runs,
            (clocks(5, [(221, 9, NS)]), clocks(4, [(221, 9, NS), (400, 15, NS)])),
            strict=True,
        ):
            for rank, record in enumerate(ranks):
                folder = attempt / f"rank-{rank}"
                receiver = folder / "receiver.json"
                payload = fixture.depth.read(receiver)
                for i, draw in enumerate(payload["deliveries"]["draws"]):
                    draw.update(
                        wait_ns=record["wait"][i],
                        ready_minus_request_ns=record["lag"][i],
                    )
                write(receiver, payload)
                clock = folder / "depth.json"
                write(clock, fixture.depth.read(clock) | dict(waits_ns=record["wait"]))

    def invoke(self, jobs=fixture.JOBS):
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, jobs)],
            cwd=self.root,
            env=dict(PYTHONPATH="candidate/src"),
            capture_output=True,
            input=Path(reader.__file__).read_text(),
            text=True,
        )

    def test_staged_anonymous(self):
        process = self.invoke()
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["depth16"]["job"], fixture.JOBS[0])
        self.assertEqual(result["depth12"]["job"], fixture.JOBS[1])
        self.assertEqual(result["wall_delta_s"], -180)
        self.assertEqual(result["shared_late_rank_steps"], 1)
        self.assertEqual(result["depth16"]["by_rank"][9]["archive_s"], 180)
        self.assertEqual(result["events"][1]["depth12"]["late"], [15])
        self.assertEqual(
            result["events"][1]["arrivals"][0]["depth16"]["ready_minus_request_s"], -1
        )
        for text in (
            "private",
            str(self.root),
            "requests_ns",
            "sha256",
            "pdb_id",
            "tokens",
        ):
            self.assertNotIn(text, process.stdout)

    def test_fail_closed(self):
        path = self.runs[1][0] / "rank-15/depth.json"
        with replaced(path, '"waits_ns": [100', '"waits_ns": [101'):
            process = self.invoke()
            self.assertNotEqual(process.returncode, 0)
            self.assertEqual(process.stdout, "")
            self.assertNotIn(str(self.root), process.stderr)
        self.assertNotEqual(self.invoke(fixture.JOBS[::-1]).returncode, 0)
