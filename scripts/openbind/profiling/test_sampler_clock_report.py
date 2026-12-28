"""Exercise rank changes and the first following wait against measured clocks."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import sampler_clock_report as report
from scripts.openbind.profiling.test_sampler_clock import proof


class ClockReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = report.reference()

    def test_no_change(self):
        result = report.comparison(self.ref, self.ref)
        self.assertIn("| 10007 | 871.38 | 765.38 | 106.01 | 0.01 |", result)
        self.assertIn("| 23 | Sampling only | 0.00 | 0.00 | 0.00 |", result)
        self.assertIn("**+0.00 ms**", result)
        self.assertIn(
            "91.47% | 503.0 W | 502.9 W | 837/16,974 | 524.1 W | 64/1,397", result
        )
        self.assertIn("| 23 | Last arrival | 9409.70 | 9409.70 |", result)
        self.assertIn("| 23 | Last exit | 9409.75 | 9409.75 |", result)
        self.assertIn("| 21 | Last exit | 9386.14 | 9386.14 |", result)

    def test_last_sync_included_even_when_exit_rank_changes(self):
        trial = deepcopy(self.ref)
        lag = report.exit_lag(self.ref, 23)
        durations = trial["partition"]["steps"][23]["sync_ns"]
        offsets = report.offsets(trial, 23)
        rank = min(range(8), key=lambda i: durations[i] + offsets[i])
        self.assertLess(durations[rank] + offsets[rank], lag)
        durations[rank] = lag + 483 * report.MS - offsets[rank]
        self.assertEqual(report.elapsed(trial, 23), report.elapsed(self.ref, 23))
        self.assertEqual(
            report.through_sync(trial, 23) - report.through_sync(self.ref, 23),
            483 * report.MS,
        )
        result = report.comparison(self.ref, trial)
        self.assertIn("| 23 | Last exit | 9409.75 | 9430.75 | **-21.00 ms**", result)
        self.assertIn("| 21 | Last exit | 9386.14 | 9409.14 | **-23.00 ms**", result)

    def test_phase_partition(self):
        rows = report.phase_usage(self.ref)
        self.assertEqual(rows["PairFormer"]["joint"], 670)
        self.assertEqual(rows["Backward"]["count"], 8463)
        self.assertAlmostEqual(rows["Sampler"]["low"], 163.4, places=1)
        self.assertAlmostEqual(rows["Sampler"]["high"], 231.0, places=1)
        seconds = self.ref["total"]["seconds"]
        joules = sum(s["watts"] * s["ms"] * 192 / 1000 for s in rows.values())
        self.assertAlmostEqual(joules / seconds, self.ref["total"]["watts"])
        with (
            patch.dict(self.ref["total"], samples=16973),
            self.assertRaises(ValueError),
        ):
            report.phase_usage(self.ref)

    def test_timing_prefix_matches_replay(self):
        clock = report.clock
        smoke = clock.base.budget.card.read(
            clock.windows.ROOT / "sampler-768-smoke.json"
        )
        records = []
        for rank, checks in enumerate(smoke["sampler"]):
            rows = [
                clock.sampler_counts.row(rank, i, proof(i)) for i in range(201, 245)
            ]
            for row, checked in zip(rows[:5], checks, strict=True):
                reuse = checked["reuse"]
                row["proof"].update(
                    atoms=checked["atoms"],
                    payload_bytes=reuse["atom_bytes"] + reuse["norm_bytes"],
                )
            records.append(rows)
        data = dict(self.ref, job=12000, sampler=records)
        coverage = report.replay_coverage(data)
        self.assertEqual(coverage["indexed"], 352)
        with patch.object(clock, "RESULT", clock.base.budget.digest(data)):
            output = report.report(data, data["job"])
            self.assertIn("[replay 10039]", output)
            self.assertIn("6,688, 6,688 and 6,688", output)
        with patch.object(clock, "PROOF", ""), self.assertRaises(ValueError):
            report.replay_coverage(data)
        # These are legal timing records, but different decisions or sample
        # geometry to the replay on the final rank of step 205.
        for change in (dict(mask="nonempty"), dict(atoms=2560, payload_bytes=64225280)):
            with (
                self.subTest(change=change),
                patch.dict(records[7][4]["proof"], change),
            ):
                clock.sampler_counts.validate(records)
                with self.assertRaises(ValueError):
                    report.replay_coverage(data)

    def test_reassigned_wait(self):
        trial = deepcopy(self.ref)
        matrix = trial["windows"]["intervals_ns"]
        for i in report.ALL:
            for rank in range(8):
                matrix["sample_diffusion"][i][rank] -= 100 * report.MS
                matrix["post_rollout"][i][rank] += 100 * report.MS
            self.assertEqual(report.elapsed(trial, i), report.elapsed(self.ref, i))
        group = report.changes(self.ref, trial, report.GROUP, report.ALL)
        sample = report.changes(self.ref, trial, ["sample_diffusion"], report.ALL)
        self.assertEqual(group, (0.0, 0.0, 0.0))
        self.assertEqual(sample, (100.0, 100.0, 100.0))
        lines = report.headroom(self.ref, trial)
        self.assertIn("92.73 ms", "\n".join(lines))
        self.assertEqual(lines[-1], "| 21 | 0.00 | 0.00 | 0.00 to 0.00 |")

    def test_one_large_saving(self):
        trial = deepcopy(self.ref)
        span = trial["windows"]["intervals_ns"]["sample_diffusion"]
        for i in report.ALL:
            for rank in range(8):
                span[i][rank] -= (110 if i == 3 else 89) * report.MS
        row = report.headroom(self.ref, trial)[-1]
        self.assertEqual(row, "| 21 | 90.00 | 90.00 | 89.00 to 90.05 |")
        self.assertIn("198.63", report.activity(self.ref))

    def test_rank_mismatch(self):
        broken = deepcopy(self.ref)
        broken["partition"]["steps"][0]["sync_ns"][1] += 1
        with self.assertRaises(ValueError):
            report.elapsed(broken, 1)
        offsets = [0, -1] + [-4] * 6
        self.assertEqual(report.substitution(offsets, [-3] + [0] * 7), 1)
        self.assertEqual(report.substitution(offsets, [2] + [0] * 7), -2)

    def test_historical_cross_check(self):
        old = report.reference(9723)
        left = report.changes(old, self.ref, report.GROUP, report.ALL)
        right = report.changes(self.ref, old, report.GROUP, report.ALL)
        self.assertEqual(left, (-right[0], -right[2], -right[1]))
        self.assertEqual(tuple(round(x, 2) for x in left), (6.08, 3.18, 11.72))
        self.assertEqual(len(report.SENSITIVITY), 21)
