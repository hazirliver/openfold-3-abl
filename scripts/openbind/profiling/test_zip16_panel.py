"""Offline checks for the bounded-first and decoder-first quality report."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import zip16_panel as panel


def example(reverse=False):
    """Independent, synthetic pair in zip16_quality.export format."""
    x = [91, 94, 93, 91, 96] if reverse else [90, 91, 92, 93, 94]
    changes = [-2, 3, 2, -1, 0] if reverse else [-4, -3, 1, 2, 0]

    def values(a, b):
        return dict(bounded=a, decoder=b, delta=b - a)

    seeds = [
        dict(seed=i, **values(a / 128, (a + changes[i]) / 128)) for i, a in enumerate(x)
    ]
    return dict(
        crop=384,
        depth=12,
        world_size=16,
        cpu_job=9372,
        quality_job=9999 if reverse else 9435,
        train_seed=42,
        checkpoint_step=400,
        checkpoints=2,
        evaluations=10,
        targets=4,
        rollouts=5,
        seeds=[0, 1, 2, 3, 4],
        pairs=[
            dict(
                round=1,
                bounded_job=9469 if reverse else 9392,
                decoder_job=9468 if reverse else 9393,
                selection=values(
                    fmean(r["bounded"] for r in seeds),
                    fmean(r["decoder"] for r in seeds),
                ),
                rmsd=values(0.875, 1.0) if reverse else values(1.0, 1.125),
                per_seed=seeds,
            )
        ],
        **({"decoder_first": True} if reverse else {}),
    )


def handoff():
    record = json.loads(
        json.dumps(example()).replace("bounded", "sync").replace("decoder", "receive")
    )
    record.update(quality_job=9545, zip16_bounded=True, reference_job=9392)
    record["pairs"][0].update(sync_job=9515, receive_job=9516)
    return record


def depth_panel():
    record = json.loads(
        json.dumps(example())
        .replace("bounded", "depth12")
        .replace("decoder", "depth16")
    )
    del record["depth"]
    record.update(
        quality_job=9610,
        zip16_bounded=True,
        zip16_depth_pair=True,
        reference_job=9516,
        nodes=2,
        per_node=8,
        matched_samples=3200,
        cpu_job=9548,
        decoder_cpu_job=9372,
        depth_order=[16, 12],
    )
    record["pairs"][0].update(depth12_job=9603, depth16_job=9602)
    return record


class TwoHostPanel(unittest.TestCase):
    def test_delivery_is_separate_from_decoder(self):
        delivery = handoff()
        before = panel.render(example(), example(True))
        after = panel.render(example(), example(True), delivery)
        self.assertTrue(after.startswith(before))
        self.assertIn("9515 → 9516", after)
        self.assertIn("| Change | -0.006250 | +0.125000 |", after)
        for change in (dict(reference_job=9393), dict(zip16_bounded=1)):
            with self.assertRaises(ValueError):
                panel.render(example(), example(True), dict(delivery, **change))
        delivery["pairs"][0]["selection"]["receive"] += 0.01
        with self.assertRaises(ValueError):
            panel.render(example(), example(True), delivery)

    def test_depth_order_and_background_repeat(self):
        a, b, delivery, depth = example(), example(True), handoff(), depth_panel()
        previous = panel.render(a, b, delivery)
        combined = panel.render(a, b, delivery, depth)
        self.assertTrue(combined.startswith(previous + "\n\n## Prefetch depth"))
        self.assertIn("Panel 9610", combined)
        self.assertIn("Depth 16 ran first", combined)
        self.assertIn("| 12 (9603) | 0.718750 | 1.000000 |", combined)
        self.assertIn("| 16 (9602) | 0.712500 | 1.125000 |", combined)
        self.assertIn("| 16 − 12 | -0.006250 | +0.125000 | -0.031250 |", combined)
        self.assertIn("(9603 − 9516) differed by +0.006250", combined)
        self.assertIn("-0.125000 in mean RMSD", combined)
        alone = panel.render(a, b, depth=depth)
        self.assertIn("| 16 − 12 |", alone)
        self.assertNotIn("9603 − 9516", alone)

    def test_depth_scope(self):
        for change in (
            dict(depth=12),
            dict(depth_order=[12, 16]),
            dict(depth_order=[16, 12.0]),
            dict(crop=768),
            dict(nodes=1),
            dict(per_node=4),
            dict(world_size=8),
            dict(matched_samples=3199),
            dict(reference_job=9515),
            dict(cpu_job=9372),
            dict(decoder_cpu_job=9548),
            dict(quality_job=9603),
            dict(quality_job=9999),
            dict(train_seed=43),
            dict(zip16_depth_pair=1),
            dict(zip16_bounded=False),
            dict(evaluations=9),
            dict(checkpoint_step=399),
            dict(seeds=[0, 1, 2, 3, 3]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                panel.render(example(), example(True), depth=depth_panel() | change)
        for record in (handoff(), example(), example(True)):
            with self.assertRaises(ValueError):
                panel.render(example(), example(True), depth=record)
        with self.assertRaises(ValueError):
            panel.render(example(), example(True), delivery=depth_panel())
        with self.assertRaises(ValueError):
            panel.validate(depth_panel(), True, depth=True)
        with self.assertRaises(ValueError):
            panel.validate(depth_panel(), False, depth=True, delivery=True)

    def test_depth_scores_and_job_binding(self):
        for path, change in (
            ((), dict(depth12_job=9602, depth16_job=9603)),
            ((), dict(depth12_job=9516)),
            (("selection",), dict(depth16=0.5, delta=-0.21875)),
            (("rmsd",), dict(delta=-0.125)),
            (("per_seed", 0), dict(seed=4)),
            (("per_seed", 2), dict(delta=math.nan)),
        ):
            depth = depth_panel()
            target = depth["pairs"][0]
            for key in path:
                target = target[key]
            target.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                panel.render(example(), example(True), depth=depth)

    def test_shifts_and_seeds(self):
        rows = panel.contrasts(example(), example(True))
        for key, rmsd, seeds in (
            ("Bounded first", 0.125, [-4, -3, 1, 2, 0]),
            ("Decoder first", 0.125, [-2, 3, 2, -1, 0]),
            ("Order average", 0.125, [-3, 0, 1.5, 0.5, 0]),
            ("Bounded repeat", -0.125, [1, 3, 1, -2, 2]),
            ("Decoder repeat", -0.125, [3, 9, 2, -5, 2]),
        ):
            with self.subTest(contrast=key):
                self.assertAlmostEqual(rows[key][0], fmean(seeds) / 128)
                self.assertEqual(rows[key][1], rmsd)
                self.assertEqual(rows[key][2:], [s / 128 for s in seeds])

    def test_signs(self):
        text = panel.render(example(), example(True))
        for line in (
            "9393 − 9392",
            "9468 − 9469",
            "9469 − 9392",
            "9468 − 9393",
            "opposite signs",
            "positive in both orders",
            "lower in both orders for 1, higher in both for 1",
            "opposite in sign for 2 and tied in at least one order for 1",
            "two training endpoints",
            "neither significance nor equivalence",
        ):
            self.assertIn(line, text)
        self.assertEqual(panel._signed(1e-10), "+1e-10")
        self.assertIn("tie", panel._agreement(0.0, 1.0))

    def test_order_and_scope(self):
        a, b = example(), example(True)
        for u, v in (
            (b, a),
            (a, a),
            (a | {"decoder_first": False}, b),
            (a, b | {"decoder_first": 1}),
            (a, {k: v for k, v in b.items() if k != "decoder_first"}),
            (a | {"quality_job": 9436}, b),
            (a, b | {"quality_job": 9469}),
            (a, b | {"quality_job": 9469.5}),
            (a, b | {"train_seed": 43}),
            (a, b | {"cpu_job": 1}),
            (a, b | {"world_size": 8}),
            (a, b | {"seeds": [False, 1, 2, 3, 4]}),
            (a, b | {"pairs": b["pairs"] * 2}),
            (a, b | {"extra": "private"}),
        ):
            with self.assertRaises(ValueError):
                panel.render(u, v)

    def test_pair_and_measurements(self):
        for location, update in (
            ((), dict(bounded_job=9468, decoder_job=9469)),
            ((), dict(bounded_job=9454, decoder_job=9453)),
            ((), dict(round=True)),
            ((), dict(per_seed=[])),
            (("selection",), dict(bounded=0.75, decoder=0.75, delta=0.0)),
            (("rmsd",), dict(delta=-0.125)),
            (("rmsd",), dict(bounded=-1.0, decoder=0.0, delta=1.0)),
            (("rmsd",), dict(decoder=math.inf, delta=math.inf)),
            (("per_seed", 2), dict(seed=3)),
            (("per_seed", 3), dict(delta=math.nan)),
            (("per_seed", 1), dict(delta=0.0)),
            (("per_seed", 4), dict(delta=False)),
        ):
            b = example(True)
            obj = b["pairs"][0]
            for field in location:
                obj = obj[field]
            obj.update(update)
            with (
                self.subTest(location=location, update=update),
                self.assertRaises(ValueError),
            ):
                panel.contrasts(example(), b)

    def test_standalone(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        a, b = (root / s for s in ("first.json", "reverse.json"))
        a.write_text(json.dumps(example()))
        b.write_text(json.dumps(example(True)))

        def run(*args):
            return subprocess.run(
                [sys.executable, "-I", "-B", "-S", panel.__file__, a, b, *args],
                cwd=root,
                capture_output=True,
                text=True,
            )

        result = run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, panel.render(example(), example(True)) + "\n")
        self.assertNotIn(str(root), result.stdout)
        d = root / "depth.json"
        d.write_text(json.dumps(depth_panel()))
        result = run("--depth", d)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            panel.render(example(), example(True), depth=depth_panel()) + "\n",
        )
        for invalid in ('{"crop":384,' + d.read_text()[1:], "null"):
            d.write_text(invalid)
            failed = run("--depth", d)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(failed.stdout, "")
            self.assertNotIn(str(root), failed.stderr)
        b.write_text('{"crop":384,' + b.read_text()[1:])
        failed = run()
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "")

    def test_archived_first_when_available(self):
        root = Path(__file__).resolve().parents[3] / "docs/research/profiling"
        path = root / "hopper-20261225/zip16-wide-12-quality.json"
        if not path.exists():
            self.skipTest("Public panel was omitted from this bundle")
        original = json.loads(path.read_text())
        rows = panel.contrasts(original, example(True))["Bounded first"]
        self.assertAlmostEqual(rows[0], -0.0011086526513101047)
        self.assertAlmostEqual(rows[1], 0.005970722436904774)
        self.assertEqual(sum(x < 0 for x in rows[2:]), 4)

    def test_archived_panel_when_available(self):
        root = Path(__file__).resolve().parents[3] / "docs/research/profiling"
        folder = root / "hopper-20261225"
        stems = ("wide-12", "wide-12-reverse", "bounded-receive")
        paths = [folder / f"zip16-{stem}-quality.json" for stem in stems]
        if not all(p.exists() for p in paths):
            self.skipTest("Complete historical panel was omitted from this bundle")
        previous = [json.loads(p.read_text()) for p in paths]
        historical = panel.render(*previous)
        report = folder / "zip16-panel.md"
        if report.exists():
            self.assertTrue(report.read_text().startswith(historical + "\n"))
        path = folder / "zip16-bounded-depth-quality.json"
        depth = json.loads(path.read_text()) if path.exists() else depth_panel()
        text = panel.render(*previous, depth=depth)
        self.assertTrue(text.startswith(historical + "\n\n## Prefetch depth"))
        self.assertIn("9603 − 9516", text)
