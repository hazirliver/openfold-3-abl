"""Check four-arm coverage and time interactions without CUDA."""

import json
import unittest
from collections import Counter
from itertools import pairwise, permutations
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import test_tpf_stack as pair
from scripts.openbind.profiling import tpf_stack_combo as combo


def example():
    checks = {}
    for arm in combo.ARMS[1:]:
        checks[arm] = pair.example()["checks"]
        for r in checks[arm]:
            r[arm] = r.pop("projections")
    rows = []
    for i, order in enumerate(combo.ORDERS):
        r = dict(order=list(order), seed=201 + i, valid_tokens=767 - i)
        for arm, dt in zip(combo.ARMS, (0, 120, 80, 180), strict=True):
            ms = 2000 - dt
            r[arm] = dict(
                wall_ms=ms,
                forward_ms=520,
                backward_ms=ms - 521,
                peak_mib=22345,
                sm_mhz=1980,
                energy_mj=600 * (ms + 0.1),
                energy_ms=ms + 0.1,
                activity_pct=100,
                memory_activity_pct=64,
                limit_w=700,
                dispatch=combo.coverage(arm),
            )
        rows.append(r)
    data = dict(
        **combo.META, checks=checks, samples=rows, summary=combo.summarize(checks, rows)
    )
    return json.loads(json.dumps(data))


class Combo(unittest.TestCase):
    def test_order(self):
        for i in range(2, 18, 4):
            square = combo.ORDERS[i : i + 4]
            for col in zip(*square, strict=True):
                self.assertEqual(set(col), set(combo.ARMS))
            adj = [p for row in square for p in pairwise(row)]
            self.assertCountEqual(adj, permutations(combo.ARMS, 2))
            for a, b in permutations(combo.ARMS, 2):
                self.assertEqual(sum(r.index(a) < r.index(b) for r in square), 2)

    def test_margins(self):
        d = combo.validate(example())["summary"]
        self.assertEqual(d["median_interaction_ms"], -20)
        self.assertEqual(d["effects"]["attention_to_both"]["median_saved_ms"], 60)
        self.assertEqual(d["effects"]["projections_to_both"]["median_saved_ms"], 100)
        self.assertEqual(
            d["effects"]["installed_to_both"]["omit_quartet_ms"], [180, 180]
        )
        self.assertEqual(d["effects"]["installed_to_both"]["faster_rounds"], 16)
        self.assertAlmostEqual(d["medians"]["both"]["counter_w"], 600.0)
        self.assertTrue(all(d["within_repeat_max"].values()))

    def test_reject(self):
        for action in (
            lambda r: r["samples"].pop(),
            lambda r: r["samples"][2].update(order=list(combo.ARMS)),
            lambda r: r["samples"][4]["installed"]["dispatch"].update(
                attention_forward=192
            ),
            lambda r: r["samples"][0]["both"]["dispatch"].update(projection_calls=0),
            lambda r: r["samples"][3]["attention"].update(energy_mj=float("inf")),
            lambda r: r["checks"]["both"][1]["both"]["outputs"].update(different=1),
            lambda r: r["checks"]["attention"][0].update(rng_equal=False),
            lambda r: r["attention_text_sha256"].update(forward="0" * 64),
            lambda r: r["summary"].update(median_interaction_ms=20),
        ):
            x = example()
            action(x)
            with self.assertRaises(ValueError):
                combo.validate(x)

    def test_probes(self):
        calls = Counter()
        p = Mock()
        p.counts = dict.fromkeys(combo.base.route._counts(0, "joint"), 0)
        p.counts.update(forward=192, outgoing=96, backward=96, joint_forward=192)
        a = Mock()
        a.counts = dict(
            forward=192,
            backward=96,
            stock16_forward=0,
            stock16_backward=0,
            joint_forward=192,
            joint_backward=96,
        )
        a.probe = SimpleNamespace(
            _compare_call=a.dispatch,
            counts={},
            closed=False,
            failed=False,
            busy=False,
            hooks=[(SimpleNamespace(f=i), "f", i) for i in range(3)],
        )
        with (
            patch.object(combo.attention, "install", return_value=a),
            patch.object(combo.base.route, "install", return_value=p),
        ):
            for arm in combo.ARMS:
                with combo.dispatch(None, calls, (1, 2), arm):
                    self.assertFalse(calls)
                    calls.update(turbo_attention=192, turbo_trimul=192)
                self.assertEqual(calls, combo.coverage(arm))
            self.assertEqual(p.remove.call_count, 2)
            self.assertEqual(a.remove.call_count, 2)
            a.counts["joint_forward"] = 191
            with (
                self.assertRaises(ValueError),
                combo.dispatch(None, calls, (1, 2), "projections", check="both"),
            ):
                calls.update(turbo_attention=192, turbo_trimul=192)
            self.assertEqual(p.remove.call_count, 3)
            self.assertEqual(a.remove.call_count, 3)


if __name__ == "__main__":
    unittest.main()
