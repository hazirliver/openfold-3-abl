"""Offline fixture for the D12 schedule and the existing trainer GC trace."""

import gc
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_zip_gc_rank
from scripts.openbind.profiling import zip_gc_schedule as schedule
from scripts.openbind.profiling.test_zip_gc_activity import MS, trace


def example(rank=0, scheduled=False, seconds=4):
    """Return both validated receipts using test_zip_receive.arm's time base."""
    events = [(100, 700, 2), (1000, 1001, 0)]
    steps = list(range(220, 401, 12)) if scheduled else [220, 400]
    for step in steps:
        offset = (step - 221) * seconds * 1000 + 3100
        events.append((offset, offset + 300, 2))
    events.append((offset + 500, offset + 800, 2))
    passive = trace(rank, seconds, sorted(events))
    passive["gc"]["events"][-1]["collected"] = 0
    calls = [
        dict(
            step=e["step"],
            start=e["start"] - MS,
            end=e["end"] + MS,
            collected=e["collected"],
        )
        for e in passive["gc"]["events"]
        if e["step"] in steps
    ]
    samples = [
        dict(
            step=step,
            time=passive["steps"][step - 201]["end"] - MS,
            rss_kib=4 * 2**20 + step,
            anon_kib=2**21,
            garbage=0,
            headroom_bytes=64 * 2**30,
            pressure=2,
            oom=0,
        )
        for step in range(220, 401, 12)
    ]
    data = dict(
        version=1,
        rank=rank,
        scheduled=scheduled,
        calls=calls,
        samples=samples,
        other_gen2_count=1,
        other_gen2_ns=600 * MS,
    )
    return schedule.validate(data, rank, scheduled, passive), passive


class ScheduleTest(unittest.TestCase):
    def test_both_receipts(self):
        for scheduled in (False, True):
            data, passive = example(7, scheduled)
            self.assertEqual(len(data["calls"]), 17 if scheduled else 3)
            self.assertEqual(data["calls"][-1]["collected"], 0)
            self.assertEqual([c["step"] for c in data["calls"][-2:]], [400, 400])
            self.assertEqual(len(data["samples"]), 16)
            for sample in data["samples"]:
                sample.update(headroom_bytes=None, pressure=None, oom=None)
            self.assertIs(schedule.validate(data, 7, scheduled, passive), data)
            for rank, arm in ((0, scheduled), (7, not scheduled), (7, int(scheduled))):
                with self.assertRaises(ValueError):
                    schedule.validate(data, rank, arm, passive)

    def test_policy_and_timing_guards(self):
        data, passive = example(3, True)
        for path, value in (
            (("enabled",), False),
            (("changed",), True),
            (("thresholds", 0), 0),
            (("gc", "events", 0, "generation"), 1),
            (("gc", "events", 1, "uncollectable"), 2),
            (("gc", "events", -1, "collected"), 1),
            (("steps", -1, "sync_out"), data["calls"][-2]["start"]),
        ):
            altered = deepcopy(passive)
            row = altered
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                schedule.validate(data, 3, True, altered)

    def test_counts_drain_and_memory_guards(self):
        data, passive = example()
        for change in (
            lambda p: p.update(version=True),
            lambda p: p.update(extra=0),
            lambda p: p.update(other_gen2_count=True),
            lambda p: p.update(other_gen2_ns=1),
            lambda p: p["calls"].pop(),
            lambda p: p["calls"].append(p["calls"][-1]),
            lambda p: p["calls"][-1].update(step=399),
            lambda p: p["calls"][-1].update(end=passive["gc"]["end"]),
            lambda p: p["calls"][-1].update(start=p["calls"][-2]["end"]),
            lambda p: p["calls"][0].update(collected=0),
            lambda p: p["samples"].pop(),
            lambda p: p["samples"][1].update(step=220),
            lambda p: p["samples"][-1].update(time=p["calls"][-1]["end"]),
            lambda p: p["samples"][3].update(anon_kib=0),
            lambda p: p["samples"][1].update(rss_kib=1),
            lambda p: p["samples"][1].update(garbage=1),
            lambda p: p["samples"][1].update(headroom_bytes=None),
            lambda p: p["samples"][1].update(headroom_bytes=0),
            lambda p: p["samples"][1].update(pressure=1),
            lambda p: p["samples"][1].update(oom=1),
        ):
            altered = deepcopy(data)
            change(altered)
            with self.subTest(change=change), self.assertRaises(ValueError):
                schedule.validate(altered, 0, False, passive)

    def test_visible_ancestry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            leaf = root / "service/leaf"
            leaf.mkdir(parents=True)
            member = root / "membership"
            member.write_text("0::/service/leaf\n")
            (root / "cgroup.controllers").touch()
            groups = schedule._groups(root, member)
            self.assertEqual(groups, (leaf, leaf.parent, root))
            self.assertEqual(schedule._memory(groups), (None, None, None))
            for group, used, high in ((leaf, 40, "max"), (leaf.parent, 60, 70)):
                (group / "memory.current").write_text(str(used))
                (group / "memory.max").write_text("100")
                (group / "memory.high").write_text(str(high))
                (group / "memory.events.local").write_text(
                    "low 0\nhigh 3\nmax 1\noom 2\noom_kill 1\n"
                )
            self.assertEqual(schedule._memory(groups), (10, 8, 6))
            for group in (leaf, leaf.parent):
                (group / "memory.events.local").rename(group / "memory.events")
            self.assertEqual(schedule._memory(groups), (10, 4, 3))
            member.write_text("0::/../other\n")
            self.assertEqual(schedule._groups(root, member), ())

    def test_billed_to_original_timer_on_both_arms(self):
        for scheduled in (False, True):
            harness = test_zip_gc_rank.Passive()
            self.addCleanup(harness.doCleanups)
            harness.setUp()
            with (
                self.subTest(scheduled=scheduled),
                patch.object(schedule, "_groups", return_value=()),
                patch.object(schedule.gc, "collect", wraps=gc.collect) as collect,
                schedule.install(harness.metrics, 3, harness.out, scheduled),
            ):
                harness.execute("candidate-receive")
                self.assertFalse((harness.out / "gc-schedule.json").exists())
            harness.tearDown()
            payload = json.loads((harness.out / "gc-schedule.json").read_bytes())
            passive = harness.receipt()
            schedule.validate(payload, 3, scheduled, passive)
            expected = list(range(220, 401, 12)) if scheduled else [220, 400]
            self.assertEqual([c["step"] for c in payload["calls"]], expected + [400])
            self.assertEqual(
                [c.args for c in collect.call_args_list if c.args != (0,)],
                [(2,)] * (len(expected) + 1),
            )
            self.assertTrue(all(s["rss_kib"] > 0 for s in payload["samples"]))
            self.assertNotIn(str(harness.root), json.dumps(payload))

    def test_abort_and_failed_proof_restore_metrics(self):
        for issue in ("abort", "late", "no-event"):
            harness = test_zip_gc_rank.Passive()
            self.addCleanup(harness.doCleanups)
            harness.setUp()
            harness.issue = issue
            expected = ValueError if issue == "no-event" else RuntimeError
            original = gc.collect
            with (
                self.subTest(issue=issue),
                patch.object(schedule, "_groups", return_value=()),
                patch.object(
                    schedule.gc,
                    "collect",
                    side_effect=lambda gen, issue=issue, original=original: (
                        0 if issue == "no-event" and gen == 2 else original(gen)
                    ),
                ),
                self.assertRaises(expected),
                schedule.install(harness.metrics, 3, harness.out, False),
            ):
                harness.execute("candidate-receive")
            harness.tearDown()
            self.assertFalse((harness.out / "gc-schedule.json").exists())


if __name__ == "__main__":
    unittest.main()
