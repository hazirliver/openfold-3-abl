"""Check the nominal work model against independent shape and trace evidence."""

import json
import sqlite3
import unittest
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_flops as flops

ARCHIVE = Path(__file__).resolve().parents[3] / "docs/research/profiling"
OBSERVED = ARCHIVE / "observability-20261225"
SCALING = ARCHIVE / "scaling-20261224"
PANEL = ARCHIVE / "h100-20261223/exports/panel/A1.json"


def summary():
    return dict(
        run="compare-native-384-1",
        complete=True,
        finite=True,
        world_size=8,
        distinct_devices=8,
        crops=1600,
        start_step=200,
        end_step=400,
        updates=200,
        timed_updates=180,
        timed_seconds=900.0,
        seconds_per_update=5.0,
        input_hashes=dict(
            recycles="9ed7697c2d3f14ccf3fc093b34463cee083f456bfb1003bb65849cf6ee32af7f"
        ),
    )


class TestHopperFlops(unittest.TestCase):
    def test_native_forward_and_two_adjoint_products(self):
        # PyTorch 2.10 FlopCounterMode on stock PairBlock.forward followed by
        # y.sum().backward(), no checkpoint. One [1,N,N,C] meta tensor with
        # requires_grad=True, full mask, four heads, SwiGLU. Only mm and bmm.
        for n, c, d, mm, bmm in (
            (384, 64, 2, 101_921_587_200, 130_459_631_616),
            (384, 128, 4, 493_753_466_880, 260_919_263_232),
            (640, 64, 2, 283_115_520_000, 603_979_776_000),
            (640, 128, 4, 1_371_537_408_000, 1_207_959_552_000),
            (768, 64, 2, 407_686_348_800, 1_043_677_052_928),
            (768, 128, 4, 1_975_013_867_520, 2_087_354_105_856),
        ):
            self.assertEqual(3 * flops.block_flops(n, c, d), mm + bmm)

    def test_work_and_denominators(self):
        self.assertEqual(flops.pair_flops(384, 2), 71_522_077_114_368)
        row = flops.rates(summary())
        self.assertEqual(row["seed"], 42)
        self.assertAlmostEqual(row["pair_tflop_per_update_per_gpu"], 63.4539005181952)
        self.assertAlmostEqual(row["pair_tflops_per_gpu"], 63.4539005181952 / 5)
        self.assertAlmostEqual(row["pair_tflops_global"], 8 * 63.4539005181952 / 5)
        for crop, n in ((1024, 1), (384, -1), (640, True), (768, 4)):
            with self.assertRaises(ValueError):
                flops.pair_flops(crop, n)

    def test_reject_wrong_draws_layout_window_or_denominator(self):
        for changes in (
            dict(input_hashes={}),
            dict(input_hashes={"recycles": "0" * 64}),
            dict(world_size=16, distinct_devices=16, crops=3200),
            dict(timed_updates=200),
            dict(crops=3200),
            dict(complete=False),
            dict(finite=False),
            dict(seconds_per_update=4.9),
            dict(timed_seconds=float("inf")),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                flops.rates(summary() | changes)

    @unittest.skipUnless(PANEL.exists(), "Clean control unavailable")
    def test_draws_match_recorded_recycles(self):
        _, draws = flops.timed_recycles(summary())
        self.assertEqual(draws, json.loads(PANEL.read_text())["recycles"])
        self.assertEqual(Counter(draws), {0: 49, 1: 48, 2: 43, 3: 40})

    @unittest.skipUnless((OBSERVED / "2x8/comparison.json").exists(), "No suites")
    def test_clean_arms_both_layouts(self):
        report = flops.render([OBSERVED / "1x8", OBSERVED / "2x8/comparison.json"])
        self.assertIn("| 1x8 | native-1 | 384 | 8 | 42 | 8.0115 | 63.45 | 7.92", report)
        self.assertIn("| 2x8 | candidate-1 | 384 | 16 | 42 | 8.0083 | 63.45", report)
        self.assertIn("padded crop", report)

    @unittest.skipUnless((OBSERVED / "2x8/comparison.json").exists(), "No suite")
    def test_reject_unmatched_arm(self):
        read = flops.read

        def changed(path):
            data = read(path)
            if path.name == "comparison.json":
                data["timings"]["candidate"][0]["seconds"] *= 0.5
            return data

        with (
            patch.object(flops, "read", changed),
            self.assertRaisesRegex(ValueError, "disagrees"),
        ):
            flops.load(OBSERVED / "2x8")

    @unittest.skipUnless((SCALING / "2x8-640/native-summary.json").exists(), "No suite")
    def test_seed_43_and_omitted_arms(self):
        root = SCALING / "2x8-640"
        rows = flops.load(root)
        self.assertEqual(set(rows), {"native-1"})
        self.assertEqual(rows["native-1"]["seed"], 43)
        single = flops.load(root / "native-summary.json")
        self.assertEqual(next(iter(single.values())), rows["native-1"])
        self.assertAlmostEqual(
            rows["native-1"]["pair_tflop_per_update_per_gpu"], 223.73, places=2
        )

    def test_native_and_compiled_scopes(self):
        # Count outer scopes, never the nested backend calls. Checkpoint
        # replay appears independently, so it can be excluded from useful work.
        files = list(OBSERVED.glob("*/raw/*.sqlite"))
        if not files:
            self.skipTest("Local raw profiles unavailable")
        _, draws = flops.timed_recycles(summary())
        labels = {
            "tri_att_start",
            "tri_att_end",
            "tri_mul_out",
            "tri_mul_in",
            "pair_transition",
        }
        groups = dict(
            template_embedder=8, msa_module=4, pairformer_stack=48, aux_heads=4
        )
        for path in files:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                events = db.execute(
                    """SELECT coalesce(e.text,s.value) FROM NVTX_EVENTS e
                       LEFT JOIN StringIds s ON e.textId=s.id
                       WHERE coalesce(e.text,s.value) GLOB 'u23[3-7]/*'"""
                )
                observed = Counter()
                for (tag,) in events:
                    u, _, _, phase, scope = tag.split("/")
                    label = scope.split(".")[-1]
                    if label in labels:
                        observed[int(u[1:]), phase, scope.split(".")[0], label] += 1
            for step in range(233, 238):
                for group, count in groups.items():
                    cycles = 0 if group == "aux_heads" else draws[step - 221]
                    for phase, factor in (
                        ("no_grad", cycles),
                        ("grad", 1),
                        ("recompute", 1),
                    ):
                        for label in labels:
                            key = step, phase, group, label
                            self.assertEqual(
                                observed[key], count * factor, (path.name, key)
                            )


if __name__ == "__main__":
    unittest.main()
