"""Tail metrics use all ranks and all updates, including the warmup."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_tails
from scripts.openbind.profiling.hopper_tails import (
    STEPS,
    compare_samples,
    control_backend,
)


def samples():
    return {
        s: [dict(grad_norm=1, components=dict(loss=2)) for _ in range(8)] for s in STEPS
    }


class TailsTest(unittest.TestCase):
    def test_second_host_straggler(self):
        rows = [
            dict(
                step=s, rank=r, phase="timed", seconds=4, joules=1600, gpu=80, watts=400
            )
            for s in range(221, 401)
            for r in range(16)
        ]
        rows[-1].update(seconds=9, gpu=20, watts=150, joules=1350)
        summary = dict(
            world_size=16,
            timed_seconds=725,
            p50_max_rank_seconds=4,
            p95_max_rank_seconds=4,
        )
        d = hopper_tails.cadence_groups(rows, summary, world=16)
        self.assertEqual(d["cap_5"]["over_s"], 4)
        self.assertEqual(d["cap_5"]["above"]["rank_seconds"], 69)
        self.assertEqual(d["cap_5"]["above"]["joules"], 25350)
        self.assertEqual(d["excess_s"], 0)
        for sample, world in [(rows, 8), (rows[:-1], 16), (rows, 32)]:
            with self.assertRaises(ValueError):
                hopper_tails.cadence_groups(sample, summary, world=world)

    def test_split_tail_keeps_rank_skew(self):
        rows = [
            dict(
                step=s, rank=r, phase="timed", seconds=4, joules=1600, gpu=80, watts=400
            )
            for s in range(221, 401)
            for r in range(8)
        ]
        rows[0].update(seconds=7, gpu=0, watts=100)
        rows[9]["seconds"] = 6
        summary = dict(
            timed_seconds=723, p50_max_rank_seconds=4, p95_max_rank_seconds=4
        )
        d = hopper_tails.cadence_groups(rows, summary)
        self.assertEqual(d["excess_s"], 2)
        for cap, n in (("cap_5", 2), ("cap_6", 1)):
            p = d[cap]
            self.assertEqual(p["above"]["updates"], n)
            self.assertEqual(p["capped_s"] + p["over_s"] - d["excess_s"], 723)
        self.assertEqual(d["cap_5"]["over_s"], 3)
        self.assertEqual(d["cap_6"]["above"]["activity"], 64)
        self.assertEqual(d["cap_6"]["above"]["watts"], 340)
        for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                hopper_tails.cadence_groups(bad, summary)
        with self.assertRaises(ValueError):
            hopper_tails.cadence_groups(rows, dict(summary, timed_seconds=725))

    def test_repeated_clip_counts(self):
        grids = [samples() for _ in range(6)]
        for i in (1, 2, 3):
            grids[i][357][7]["grad_norm"] = 41
        grids[5][357][7]["grad_norm"] = 10
        grids[5][217][0]["grad_norm"] = 50
        counts = hopper_tails.repeated_draws(grids)
        self.assertEqual(counts[2][1], 1)
        self.assertEqual(counts[0][1], 1)
        self.assertEqual(counts[0][0], 1598)
        with self.assertRaises(ValueError):
            hopper_tails.repeated_draws(grids[:4])

    def test_one_verified_decoder_round(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "plan.json").write_text('{"zip_stream":true}')
            (root / "submission").mkdir()
            (root / "submission/ids").write_text(
                "candidate clean-2 15\nbaseline clean-2 16\n"
            )
            paths = [root / "baseline", root / "candidate"]
            for path, job in zip(paths, ("16", "15"), strict=True):
                path.mkdir()
                (path / "id").write_text(job)
            with (
                patch("scripts.openbind.profiling.zip_compare.validate_plan"),
                patch("scripts.openbind.profiling.zip_compare.graph.sources"),
                patch(
                    "scripts.openbind.profiling.zip_compare.graph.receipt",
                    return_value=(root, root),
                ),
                patch("scripts.openbind.profiling.zip_compare.check_attempt") as checks,
                patch(
                    "scripts.openbind.profiling.zip_compare.graph.audit",
                    side_effect=[1, 1, 1, 2],
                ),
                patch.object(hopper_tails, "load_run"),
                patch.object(hopper_tails, "attempt", side_effect=paths * 2),
            ):
                ids, _ = hopper_tails.suite_runs(root, 2, False)
                self.assertEqual(ids, [16, 15])
                self.assertEqual(checks.call_count, 2)
                with self.assertRaises(ValueError):
                    hopper_tails.suite_runs(root, 2, False)
                with self.assertRaises(ValueError):
                    hopper_tails.suite_runs(root, 2, True)

    def test_suite_variation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "plan.json").write_text('{"pairs":3}')
            ranks = []
            for i in range(6):
                batch = samples()
                batch[281][5]["components"]["loss"] += i
                ranks.append(
                    (
                        dict(
                            world_size=8,
                            mean_preclip_grad_norm=1,
                            max_preclip_grad_norm=1,
                        ),
                        batch,
                    )
                )

            def paired(root, i, secondary):
                self.assertTrue(secondary)
                return [i, 3 + i], [ranks[i - 1], ranks[i + 2]]

            def matched(a, b, world):
                x, y = (r[1][281][5]["components"]["loss"] for r in (a, b))
                return dict(max_loss_delta=abs(x - y) / world)

            with (
                patch.object(hopper_tails, "suite_runs", paired),
                patch.object(hopper_tails, "clean_pair", matched),
            ):
                result = hopper_tails.variations(root, True)
                self.assertEqual(len(result["other"]), 6)
                self.assertEqual(
                    [r["jobs"] for r in result["matched"]], [[1, 4], [2, 5], [3, 6]]
                )
                for row in result["matched"]:
                    self.assertEqual(row["worst_update"]["loss_delta"], 3 / 8)
                    self.assertEqual(row["mean_absolute_loss_delta"], 3 / 1600)
                ranks[3][0]["max_preclip_grad_norm"] = 2
                with self.assertRaises(ValueError):
                    hopper_tails.variations(root, True)

    def test_secondary_control(self):
        plan = dict(
            candidate_backend="turbo",
            arms=["native", "candidate", "turbo", "cueq"],
            also_cueq=True,
        )
        self.assertEqual(control_backend(plan, False), "turbo")
        self.assertEqual(control_backend(plan, True), "cueq")
        self.assertEqual(control_backend(plan, False, native=True), "native")
        with self.assertRaises(ValueError):
            control_backend(plan, True, native=True)
        with self.assertRaises(ValueError):
            control_backend(dict(plan, arms=["turbo", "candidate"]), False, native=True)
        for bad in (
            dict(candidate_backend="cueq"),
            dict(arms=["native", "candidate", "turbo"]),
            dict(also_cueq=False),
        ):
            with self.assertRaises(ValueError):
                control_backend({**plan, **bad}, True)

    def test_attribution(self):
        a, b = samples(), samples()
        a[201][1]["grad_norm"] = 161
        b[399][7]["grad_norm"] = 17
        b[281][5]["components"]["loss"] = 2.5
        r = compare_samples(a, b, 8)
        self.assertAlmostEqual(r["control"]["mean"], 1.1)
        self.assertEqual(r["candidate"]["median"], 1)
        self.assertEqual(r["control"]["mean_capped"], r["candidate"]["mean_capped"])
        changes = r["largest_changes"]
        self.assertEqual([x["step"] for x in changes[:2]], [201, 399])
        self.assertAlmostEqual(sum(x["mean_contribution"] for x in changes), -0.09)
        self.assertEqual(
            r["worst_update"],
            dict(step=281, loss_delta=0.0625, largest_rank=5, rank_loss_delta=0.5),
        )

    def test_reject_bad_samples(self):
        for bad in (-1, True, None, float("inf")):
            b = samples()
            b[400][0]["grad_norm"] = bad
            with self.assertRaises(ValueError):
                compare_samples(samples(), b, 8)
        b = samples()
        b[221].pop()
        with self.assertRaises(ValueError):
            compare_samples(samples(), b, 8)
