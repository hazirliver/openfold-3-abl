"""Offline receipt checks and CPU replay of both score addition panels."""

import json
import sys
import unittest
from importlib.util import find_spec
from itertools import permutations
from unittest.mock import patch

from scripts.openbind.profiling import check_bias_out as probe


def example(tokens=768):
    """Portable synthetic successful receipt for the staged reader."""
    if tokens != 768:
        raise ValueError("Expected 768")
    timings = {}
    for panel, roles in probe.PANELS.items():
        timings[panel] = {}
        for mode in ("plain", "checkpoint"):
            rows = []
            for i, order in enumerate(list(permutations(roles)) * 3):
                f = dict(inplace=8.5, native=8.5, contiguous=5.5, fused=4.0)
                b = dict(inplace=13.0, native=7.0, contiguous=7.0, fused=7.0)
                if mode == "checkpoint":
                    for role in roles:
                        b[role] += f[role]
                b["fused"] += 100.0 if i < 6 else (i % 3 - 1) / 4
                block = {a: f[a] + b[a] for a in roles}
                rows.append(
                    dict(
                        order=list(order),
                        warmup=i < 6,
                        exact=True,
                        rng_equal=True,
                        forward_ms={a: f[a] for a in roles},
                        backward_ms={a: b[a] for a in roles},
                        block_ms=block,
                        wall_ms={a: t + 0.25 for a, t in block.items()},
                        extra_peak_mib=dict.fromkeys(roles, 4972.5),
                    )
                )
            timings[panel][mode] = rows
    paths = {
        a: dict(zip(probe.COUNTS, counts, strict=True))
        for a, counts in probe.PATHS.items()
    }
    return probe.receipt(timings, paths)


class ReceiptTests(unittest.TestCase):
    def test_order_and_deltas(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row)
        self.assertTrue(row["speed_credit"])
        for name, roles in (
            ("mutation", ("inplace", "native", "fused")),
            ("layout", ("native", "contiguous", "fused")),
        ):
            for case in row["panels"][name].values():
                orders = [tuple(r["order"]) for r in case["pairs"]]
                self.assertEqual(orders, list(permutations(roles)) * 3)
                self.assertEqual(case["wins"]["native_to_fused"]["wall_ms"], 12)
                self.assertEqual(set(case["max_extra_peak_mib"]), set(roles))
        plain = row["panels"]["mutation"]["plain"]["median_paired_saved_ms"]
        self.assertEqual(plain["inplace_to_native"]["backward_ms"], 6.0)
        self.assertEqual(plain["inplace_to_native"]["forward_ms"], 0.0)
        self.assertEqual(plain["native_to_fused"]["backward_ms"], 0.0)
        replay = row["panels"]["layout"]["checkpoint"]["median_paired_saved_ms"]
        self.assertEqual(replay["native_to_fused"]["wall_ms"], 9.0)
        self.assertEqual(replay["contiguous_to_fused"]["block_ms"], 3.0)

    def test_no_credit_for_mutation_or_equal_threshold(self):
        for arm, delta in (("native", 3.0), ("contiguous", 2.0)):
            for metric in ("wall_ms", "block_ms"):
                row = example()
                pairs = {
                    key: {mode: case["pairs"] for mode, case in panel.items()}
                    for key, panel in row["panels"].items()
                }
                for r in pairs["layout"]["checkpoint"]:
                    r[metric][arm] -= delta
                    if metric == "block_ms":
                        r["backward_ms"][arm] -= delta
                result = probe.receipt(pairs, row["checks"]["score_path"])
                probe.validate(result)
                self.assertFalse(result["speed_credit"])
                result["speed_credit"] = True
                with self.assertRaises(ValueError):
                    probe.validate(result)

    def test_malformed_and_inconsistent_evidence(self):
        m = ("panels", "mutation", "plain")
        c = ("panels", "layout", "checkpoint")
        for path, value in (
            (("tokens",), 640),
            (("checks", "score_path", "native", "copy_slices"), 1),
            (("checks", "score_path", "inplace", "copy_slices"), 3),
            (("checks", "calls", "layout", "checkpoint", "fused"), 1),
            (("checks", "byte_equal"), 1),
            ((*m, "pairs", 4, "order"), ["native", "inplace", "fused"]),
            ((*m, "pairs", 6, "exact"), False),
            ((*m, "pairs", 8, "wall_ms", "inplace"), float("nan")),
            ((*m, "median_paired_saved_ms", "inplace_to_native", "backward_ms"), 9.0),
            ((*c, "pairs", 7, "block_ms", "native"), 1.0),
            ((*c, "pairs", 8, "rng_equal"), False),
            ((*c, "pairs", 9, "extra_peak_mib", "fused"), 64000.0),
            ((*c, "pairs", 11, "forward_ms", "private"), 14.0),
            ((*c, "pairs", 12, "wall_ms", "contiguous"), True),
            ((*c, "wins", "native_to_fused", "block_ms"), 11),
            (("kernel",), "unknown"),
            (("raw",), "private"),
        ):
            with self.subTest(path=path):
                row = example()
                target = row
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    probe.validate(row)
        row = example()
        row["panels"]["layout"]["plain"]["pairs"].pop()
        with self.assertRaises(ValueError):
            probe.validate(row)
        with self.assertRaises(ValueError):
            probe.validate(example(), 384)

    def test_cli_failure_sanitized(self):
        with (
            patch.object(sys, "argv", ["check_bias_out.py"]),
            patch.object(probe, "run", side_effect=probe.adds.Mismatch(12)),
            self.assertRaises(SystemExit) as error,
        ):
            probe.main()
        self.assertEqual(json.loads(error.exception.code), {"mismatched_elements": 12})


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class CpuTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.meta = probe.layout.metadata(13, False)
        self.data = probe.layout.fixture(self.meta)

    def test_actual_copy_slices_and_parity(self):
        before = probe.layout.state(False)
        row = probe.run()
        probe.layout.same(before, probe.layout.state(False))
        self.assertNotIn("panels", row)
        paths = row["checks"]["score_path"]
        self.assertEqual(paths["inplace"]["copy_slices"], 2)
        for role in ("native", "contiguous"):
            self.assertEqual(
                paths[role], dict(copy_slices=0, native_adds=2, fused_adds=0)
            )
        self.assertEqual(paths["fused"]["fused_adds"], 1)
        with self.assertRaises(ValueError):
            probe.validate(row)

    def test_panel_real_routes_and_replay(self):
        original = probe.adds._candidate
        baseline = probe.layout.block(*self.data, "strided", self.meta)
        for key, roles in (
            ("mutation", ("inplace", "native", "fused")),
            ("layout", ("native", "contiguous", "fused")),
        ):
            for slot, role in zip(probe.adds.ARMS, roles, strict=True):
                with (
                    self.subTest(panel=key, role=role),
                    patch.object(probe, "native", wraps=probe.native) as native,
                    patch.object(probe.adds, "_candidate", wraps=original) as fused,
                    patch.object(
                        probe.layout, "prepare", wraps=probe.layout.prepare
                    ) as stock,
                    probe.panel(key),
                ):
                    out = probe.adds.block(self.data, self.meta, slot, "checkpoint")
                    probe.adds.same(baseline, out)
                    self.assertEqual(stock.call_count, 2 if role == "inplace" else 0)
                    self.assertEqual(fused.call_count, 2 if role == "fused" else 0)
                    self.assertEqual(
                        [call.args[-1] for call in native.call_args_list],
                        [role] * 2 if role in ("native", "contiguous") else [],
                    )

    def test_cleanup_and_missing_out_of_place(self):
        original = probe.adds.block, probe.adds._candidate
        with self.assertRaises(RuntimeError), probe.panel("layout"):
            with self.assertRaises(ValueError), probe.panel("mutation"):
                self.fail("Nested panel")
            raise RuntimeError("abort")
        self.assertEqual(original, (probe.adds.block, probe.adds._candidate))
        with (
            patch.object(
                probe,
                "native",
                side_effect=lambda x, m, desc, role: original[1](x, m, desc),
            ),
            self.assertRaises(ValueError),
        ):
            probe.score_path(self.data, self.meta, "native")


if __name__ == "__main__":
    unittest.main()
