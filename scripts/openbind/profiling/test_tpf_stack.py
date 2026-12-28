"""Offline validation, crossover timing and installation boundaries."""

import json
import unittest
from collections import Counter
from unittest.mock import Mock, patch

from scripts.openbind.profiling import tpf_stack as s


def example():
    checks = []
    for i, seed in enumerate(s.CHECKS):
        row = dict(
            seed=seed,
            valid_tokens=767 - i,
            rng_equal=True,
            inputs_unchanged=True,
            replay_order=True,
        )
        for name in ("repeat", "projections"):
            row[name] = {
                k: dict(different=0, max_relative_l2=0.0)
                for k in ("outputs", "inputs", "parameters")
            }
            row[name]["parameters"].update(different=14, max_relative_l2=0.001)
        checks.append(row)
    samples = []
    for i, order in enumerate(s.ORDERS):
        r = dict(seed=201 + i, valid_tokens=767 - i, order=list(order))
        for key in order:
            saving = 0 if key == "installed" else (100 if order[0] == key else 120)
            if i < 2:
                saving = -200
            r[key] = dict(
                wall_ms=2000 - saving,
                forward_ms=570,
                backward_ms=1429 - saving,
                peak_mib=23456.0,
                energy_ms=2000.1 - saving,
                energy_mj=600 * (2000.1 - saving),
                dispatch=s.coverage(key),
                sm_mhz=1980,
                activity_pct=100,
                memory_activity_pct=56,
                limit_w=700,
            )
        samples.append(r)
    result = dict(
        **s.META, checks=checks, samples=samples, summary=s.summarize(checks, samples)
    )
    return json.loads(json.dumps(result, allow_nan=False))


class Stack(unittest.TestCase):
    def test_rebuild(self):
        summary = s.validate(example())["summary"]
        self.assertEqual(summary["faster_pairs"], 16)
        self.assertAlmostEqual(summary["less_time_pct"], 5.5)
        self.assertTrue(summary["within_repeat_max"])
        self.assertEqual(
            summary["median_saved_ms_by_first"], dict(installed=120, projections=100)
        )
        self.assertAlmostEqual(summary["medians"]["projections"]["counter_w"], 600)

    def test_keep_adverse_evidence(self):
        row = example()
        row["checks"][0]["projections"]["parameters"]["max_relative_l2"] = 0.1
        for r in row["samples"]:
            r["installed"], r["projections"] = r["projections"], r["installed"]
            for key in s.ARMS:
                r[key]["dispatch"] = s.coverage(key)
        row["summary"] = s.summarize(row["checks"], row["samples"])
        self.assertFalse(s.validate(row)["summary"]["within_repeat_max"])
        self.assertEqual(row["summary"]["faster_pairs"], 0)
        self.assertLess(row["summary"]["less_time_pct"], 0)

    def test_invalid(self):
        for edit in (
            lambda r: r.update(blocks=48.0),
            lambda r: r["text_sha256"].update(input="0" * 64),
            lambda r: r["checks"][0].update(replay_order=1),
            lambda r: r["checks"][0]["projections"]["outputs"].update(different=1),
            lambda r: r["checks"][1]["repeat"]["inputs"].update(
                max_relative_l2=float("inf")
            ),
            lambda r: r["samples"][2].update(order=list(reversed(s.ARMS))),
            lambda r: r["samples"].pop(),
            lambda r: r["samples"][0]["installed"]["dispatch"].update(
                projection_calls=192
            ),
            lambda r: r["samples"][1]["projections"]["dispatch"].update(
                turbo_attention=191
            ),
            lambda r: r["samples"][3]["installed"].update(energy_ms=120),
            lambda r: r["samples"][5]["projections"].update(energy_mj=-1),
            lambda r: r["samples"][6]["projections"].update(backward_ms=2100),
            lambda r: r["summary"].update(faster_pairs=15),
            lambda r: r["summary"]["medians"]["installed"].update(counter_w=690),
        ):
            row = example()
            edit(row)
            with self.assertRaises(ValueError):
                s.validate(row)

    def test_unmodified_control_and_cleanup(self):
        calls = Counter()
        probe = Mock()
        counts = dict.fromkeys(s.route._counts(0, "joint"), 0)
        probe.counts = dict(
            counts, forward=192, outgoing=96, backward=96, joint_forward=192
        )
        with patch.object(s.route, "install", return_value=probe) as install:
            for arm in s.ARMS:
                with s.dispatch(None, calls, (1, 2), arm):
                    self.assertFalse(calls)
                    calls.update(turbo_attention=192, turbo_trimul=192)
                self.assertEqual(calls, s.coverage(arm))
            install.assert_called_once_with(None, 1, 2, mode="joint")
            probe.remove.assert_called_once()
            probe.counts["backward"] = 95
            with (
                self.assertRaises(ValueError),
                s.dispatch(None, calls, (1, 2), s.ARMS[1]),
            ):
                calls.update(turbo_attention=192, turbo_trimul=192)
            self.assertEqual(probe.remove.call_count, 2)


if __name__ == "__main__":
    unittest.main()
