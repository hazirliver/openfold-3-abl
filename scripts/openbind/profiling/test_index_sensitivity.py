"""Offline checks for a staged, nested host and current-stream clock."""

import inspect
import json
import subprocess
import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import index_sensitivity as reader
from scripts.openbind.profiling import phase_clock as clock

BASE = 5_366_100_123_456_789
MS = 1_000_000


def example(rank, *, origin=BASE):
    """Rank seven arrives last on the host and six on the stream."""
    spans = []
    index_ms = [200] * 6 + [40, 210]
    arrival = [640] * 6 + [720, 800]
    queued = [670] * 6 + [830, 810]
    for step in range(221, 245):
        t = (step - 221) * 1000
        for label, a, b, x, y in (
            ("post_rollout", 100, 400, 110, 410),
            ("index_call", 120, 120 + index_ms[rank], 130, 130 + index_ms[rank]),
            ("backward", 450, 620, 460, 625),
            ("_sync_and_average_grads", arrival[rank], 900, queued[rank], 920),
        ):
            spans.append(
                dict(
                    step=step,
                    label=label,
                    host_ns=[origin + (t + n) * MS for n in (a, b)],
                    cuda_ms=[float(t + n) for n in (x, y)],
                )
            )
    return dict(
        version=1,
        start_ns=[origin, origin],
        end_ns=[origin + 24000 * MS] * 2,
        elapsed_ms=24000.0,
        drift_ns=0,
        uncertainty_ns=0,
        spans=spans,
    )


def records():
    return [example(i) for i in range(8)]


class Sensitivity(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(clock, "AUX_LABELS", clock.AUX_LABELS | {"index_call"})
        )

    def test_reselection_and_screen(self):
        clocks = records()
        with patch.object(clock, "validate", wraps=clock.validate) as check:
            data = reader.collect(clocks)
            self.assertEqual(check.call_count, 8)
        first = data["steps"][0]
        self.assertEqual(first["host"]["offset_ns"], [-160 * MS] * 6 + [-80 * MS, 0])
        self.assertEqual(first["stream"]["offset_ns"], [-160 * MS] * 6 + [0, -20 * MS])
        inner = data["scenarios"]["index_call"]
        for row, pct, fixed, gain, changes in zip(
            inner["host"],
            (20, 40, 60, 100),
            (42, 84, 126, 210),
            (42, 84, 104, 120),
            (0, 0, 24, 24),
            strict=True,
        ):
            self.assertEqual(
                row,
                dict(
                    percent=pct,
                    fixed_ms=fixed,
                    reselected_ms=gain,
                    changed_last=changes,
                ),
            )
        self.assertEqual(inner["stream"][-1]["reselected_ms"], 40)
        self.assertEqual(inner["stream"][-1]["changed_last"], 0)
        for axis in ("host", "stream"):
            outer = data["scenarios"]["post_rollout"][axis]
            self.assertEqual([v["reselected_ms"] for v in outer], [60, 120, 180, 300])
        self.assertEqual(data["hold"], 1)
        self.assertIn("**Hold.**", reader.report(data))

    def test_threshold_and_one_clock_below(self):
        # Identical offsets and durations on every rank exercise ties.
        record = example(0)
        for s in record["spans"]:
            if s["label"] == "index_call":
                s["host_ns"][1] -= 100 * MS
                s["cuda_ms"][1] -= 100
        data = reader.collect([record] * 8)
        self.assertEqual(data["hold"], 0)
        self.assertIn("**Investigate further.**", reader.report(data))
        for key, amount in (("host_ns", 1), ("cuda_ms", 0.000001)):
            other = deepcopy(record)
            other["spans"][1][key][1] -= amount
            self.assertEqual(reader.collect([record] * 7 + [other])["hold"], 1)

    def test_calibration_and_anonymity(self):
        clocks = records()
        shifted = [example(i, origin=BASE + 700 * MS) for i in range(8)]
        result = reader.collect(clocks)
        self.assertEqual(result, reader.collect(shifted))
        raw = json.dumps(result, allow_nan=False)
        for field in (str(BASE), "start_ns", "end_ns", "host_ns", "cuda_ms"):
            self.assertNotIn(field, raw)
        # Only the sixth clock has a different conversion to host time.
        clocks[6]["end_ns"] = [BASE + 24024 * MS] * 2
        clocks[6]["drift_ns"] = 24 * MS
        calibrated = reader.collect(clocks)
        for row in calibrated["steps"]:
            t = (row["step"] - 221) * 1000 + 830
            self.assertEqual(row["stream"]["offset_ns"][7], -20 * MS - 1000 * t)
            self.assertEqual(row["stream"]["index_call_ns"][6], 40 * MS)
            self.assertEqual(row["host"]["offset_ns"][6], -80 * MS)

    def test_private_record_checks(self):
        good = records()
        with self.assertRaises(ValueError):
            reader.collect(good[:-1])
        with self.assertRaises(ValueError):
            reader.collect(good[:-1] + [example(7, origin=BASE + 2000 * MS)])
        with self.assertRaises(ValueError):
            reader.collect(good[:-1] + [example(7) | dict(drift_ns=1)])
        for i in (0, 1, 3):
            for count in (0, 2):
                bad = example(0)
                spans = bad["spans"]
                spans[i : i + 1] = spans[i : i + 1] * count
                with self.subTest(i=i, count=count), self.assertRaises(ValueError):
                    reader.collect([bad] + good[1:])
        for key, pair in (
            ("host_ns", [BASE + 410 * MS, BASE + 420 * MS]),
            ("host_ns", [BASE + 120 * MS] * 2),
            ("cuda_ms", [130.0, 411.0]),
            ("cuda_ms", [399.0, 399.0]),
        ):
            bad = example(0)
            bad["spans"][1][key] = pair
            with self.subTest(key=key, pair=pair), self.assertRaises(ValueError):
                reader.collect([bad] + good[1:])
        # A sequential sibling passes clock validation but is not nested.
        bad = example(0)
        bad["spans"][1].update(
            host_ns=[BASE + 410 * MS, BASE + 420 * MS], cuda_ms=[420.0, 430.0]
        )
        clock.validate(bad)
        with self.assertRaises(ValueError):
            reader.collect([bad] + good[1:])

    def test_receipt_recomputed(self):
        data = reader.collect(records())
        self.assertIs(reader.validate(data), data)
        step = data["steps"][0]
        for target, change in (
            (data, dict(hold=True)),
            (data, dict(hold=0)),
            (data, dict(version=2)),
            (data, dict(steps=data["steps"][:-1])),
            (step, dict(step=222)),
            (step, dict(origin=BASE)),
            (step["host"], dict(offset_ns=[-1] * 8)),
            (step["host"], dict(offset_ns=[0] * 7)),
            (step["host"], dict(offset_ns=[0] * 7 + [False])),
            (step["host"], dict(index_call_ns=[400 * MS] * 8)),
            (step["host"], dict(index_call_ns=[0] * 8)),
            (data["scenarios"]["index_call"]["host"][0], dict(reselected_ms=0.0)),
            (data["scenarios"]["post_rollout"]["stream"][2], dict(changed_last=1)),
        ):
            with (
                self.subTest(change=tuple(change)),
                patch.dict(target, change),
                self.assertRaises(ValueError),
            ):
                reader.report(data)

    def test_piped_source_and_unstaged_cli(self):
        expected = reader.collect(records())
        source = (
            inspect.getsource(reader)
            + """
from unittest.mock import patch
from scripts.openbind.profiling.test_index_sensitivity import records
with patch.object(clock, 'AUX_LABELS', clock.AUX_LABELS | {'index_call'}):
    print(json.dumps(collect(records())))
"""
        )
        cmd = [sys.executable, "-BS"]
        raw = subprocess.check_output(cmd + ["-"], text=True, input=source)
        self.assertEqual(json.loads(raw), expected)
        cli = cmd + ["-m", reader.__name__]
        report = subprocess.check_output(cli + ["--report"], text=True, input=raw)
        self.assertEqual(report, reader.report(expected) + "\n")
        checked = subprocess.check_output(cli + ["--check"], text=True, input=raw)
        self.assertEqual(json.loads(checked), expected)
        duplicate = raw.replace('{"version":', '{"version": 1, "version":')
        invalid = subprocess.run(
            cli + ["--check"], text=True, input=duplicate, capture_output=True
        )
        self.assertNotEqual(invalid.returncode, 0)
        self.assertFalse(invalid.stdout)
        self.assertEqual(invalid.stderr.strip(), "Invalid index timing evidence")
