"""Offline validation of the single-host depth-12 comparison."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean, median

from scripts.openbind.profiling import zip_panel as panel


def example():
    """Synthetic scores with separate checkpoint and evaluation seed shifts."""
    records = {}

    def add(name, job, left, right, pairs, **flags):
        rows = []

        def values(x, y):
            return {left: x, right: y, "delta": y - x}

        for i, (a, b, extra) in enumerate(pairs, 1):
            seeds = [
                dict(seed=s, **values((96 + s + a % 3) / 128, (98 + s + b % 3) / 128))
                for s in range(5)
            ]
            rows.append(
                {
                    "round": i,
                    left + "_job": a,
                    right + "_job": b,
                    **extra,
                    "selection": values(
                        fmean(r[left] for r in seeds), fmean(r[right] for r in seeds)
                    ),
                    "rmsd": values(1.125, 1.0),
                    "per_seed": seeds,
                }
            )
        record = dict(
            depth=12,
            cpu_job=9330,
            quality_job=job,
            train_seed=42,
            checkpoint_step=400,
            checkpoints=len(rows) * 2,
            evaluations=len(rows) * 10,
            targets=4,
            rollouts=5,
            seeds=list(range(5)),
            pairs=rows,
            **flags,
        )
        if name == "wide-12":
            record["variation"] = {}
            for key in (left, right, "delta"):
                scores = [r["selection"][key] for r in rows]
                record["variation"][key] = dict(
                    min=min(scores), median=median(scores), max=max(scores)
                )
        else:
            record.update(crop=384, world_size=8)
        records[name] = record

    add(
        "wide-12",
        9391,
        "bounded",
        "decoder",
        [(9336, 9337, {}), (9339, 9338, {}), (9340, 9341, {})],
        analysis_job=9342,
    )
    add("receive-12", 9439, "sync", "receive", [(9360, 9361, {}), (9412, 9411, {})])
    add(
        "wide-12-index-receiver",
        9484,
        "control",
        "index",
        [(9437, 9438, dict(index_first=False)), (9465, 9464, dict(index_first=True))],
        index_smoke_job=9157,
        index_receiver_384=True,
    )
    add(
        "wide-12-suffix",
        9476,
        "control",
        "suffix",
        [
            (9418, 9419, dict(suffix_receiver_384=False)),
            (9455, 9456, dict(suffix_receiver_384=True)),
        ],
        suffix_smoke_job=9034,
        retained_blocks=16,
    )
    add(
        "wide-12-suffix-receiver-reverse",
        9514,
        "control",
        "suffix",
        [(9487, 9486, dict(suffix_receiver_384=True))],
        suffix_smoke_job=9034,
        retained_blocks=16,
        suffix_first=True,
    )
    for name, job, a, b in (
        ("gc-schedule", 9479, 9457, 9458),
        ("gc-clean", 9511, 9483, 9482),
        ("gc-clean-forward", 9600, 9522, 9523),
    ):
        add(
            name,
            job,
            "control",
            "scheduled",
            [(a, b, {})],
            background_delivery=True,
            gc_schedule=True,
            **({} if name == "gc-schedule" else dict(gc_clean=True)),
        )
    add(
        "wide-12-suffix-gc",
        9601,
        "control",
        "suffix",
        [(9527, 9528, dict(suffix_receiver_384=True))],
        suffix_smoke_job=9034,
        retained_blocks=16,
        suffix_gc=True,
    )
    add(
        "wide-12-suffix-gc-reverse",
        9602,
        "control",
        "suffix",
        [(9570, 9569, dict(suffix_receiver_384=True))],
        suffix_smoke_job=9034,
        retained_blocks=16,
        suffix_gc=True,
        suffix_first=True,
    )
    return records


class TestZipPanel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.records = example()
        for name, record in self.records.items():
            self.path(name).write_text(json.dumps(record))

    def path(self, name):
        return self.root / f"zip-{name}-quality.json"

    def test_optional_and_protocol_groups(self):
        text = panel.render(self.root)
        for line in (
            "All 30 checkpoints",
            "Wide, synchronous | 6 |",
            "Wide, background delivery | 6 |",
            "Retained with delivery | 2 |",
            "Clean GC control | 2 |",
            "Clean GC scheduled | 2 |",
            "Traced GC control | 9457 |",
            "Traced GC scheduled | 9458 |",
            "Scheduled GC, clean | 9483 → 9482 | 9482 |",
            "Scheduled GC, clean | 9522 → 9523 | 9522 |",
            "Retention with delivery | 9487 → 9486 | 9486 |",
            "Retention, synchronous | 9418 → 9419 | 9418 |",
            "Retention with scheduled GC | 9527 → 9528 | 9527 |",
            "Retention control with scheduled GC | 9527 |",
            "Retained with scheduled GC | 9528 |",
            "Both 9527 and 9528 use background delivery and scheduled GC.",
            "Retention with scheduled GC | 9570 → 9569 | 9569 |",
            "Retention control with scheduled GC | 9570 |",
            "Retained with scheduled GC | 9569 |",
            "Retention control with scheduled GC | 2 |",
            "Retained with scheduled GC | 2 |",
            "The retained arm ran first in 9569.",
        ):
            self.assertIn(line, text)
        self.assertNotIn(str(self.root), text)
        self.path("wide-12-suffix-gc-reverse").unlink()
        text = panel.render(self.root)
        self.assertIn("All 28 checkpoints", text)
        self.assertNotIn("9570", text)
        self.assertNotIn("9569", text)
        self.path("wide-12-suffix-gc").unlink()
        text = panel.render(self.root)
        self.assertIn("All 26 checkpoints", text)
        self.assertNotIn("9527", text)
        self.assertNotIn("9528", text)
        self.path("gc-clean-forward").unlink()
        text = panel.render(self.root)
        self.assertIn("All 24 checkpoints", text)
        self.assertNotIn("Clean GC control | 2 |", text)
        self.path("wide-12-suffix-receiver-reverse").unlink()
        text = panel.render(self.root)
        self.assertIn("All 22 checkpoints", text)
        self.assertIn("Wide, background delivery | 5 |", text)
        self.assertNotIn("Retained with delivery | 2 |", text)
        self.assertNotIn("9487", text)

    def test_spans_and_reversed_pair(self):
        text = panel.render(self.root)
        # The bounded mean changes by 1/128 while each checkpoint spans 4/128.
        self.assertIn(
            "Bounded reader | 3 | 0.007812 | 0.000000 | 0.007812 | 0.031250–0.031250",
            text,
        )
        self.assertIn("9412 → 9411 | 9411 | +0.007812 | -0.125000 | +0.007812", text)
        self.assertIn(
            "9391, 9439, 9484, 9476, 9514, 9479, 9511, 9600, 9601, 9602", text
        )

    def test_scheduled_retention_protocol(self):
        name = "wide-12-suffix-gc"
        self.path("gc-clean-forward").unlink()
        self.path("wide-12-suffix-receiver-reverse").unlink()
        self.path("wide-12-suffix-gc-reverse").unlink()
        text = panel.render(self.root)
        self.assertIn("All 24 checkpoints", text)
        self.assertIn("9527 → 9528 | 9527 | +0.000000 | -0.125000", text)
        self.assertNotIn("Retained with delivery | 2 |", text)
        self.assertNotIn("Clean GC scheduled | 2 |", text)
        record = self.records[name]
        pair = record["pairs"][0]
        for change in (
            dict(suffix_gc=False),
            dict(suffix_gc=1),
            dict(suffix_first=False),
            dict(gc_clean=True),
            dict(quality_job=9528),
            dict(pairs=[pair | dict(suffix_receiver_384=False)]),
            dict(pairs=[pair | dict(control_job=9528, suffix_job=9527)]),
            dict(pairs=[pair | dict(suffix_job=9486)]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                panel.panel(name, record | change)
        del record["suffix_gc"]
        with self.assertRaises(ValueError):
            panel.panel(name, record)

    def test_scheduled_reverse_protocol(self):
        name = "wide-12-suffix-gc-reverse"
        self.path("wide-12-suffix-gc").unlink()
        text = panel.render(self.root)
        self.assertIn("All 28 checkpoints", text)
        self.assertIn("9570 → 9569 | 9569 | +0.031250 | -0.125000", text)
        self.assertNotIn("Retained with scheduled GC | 2 |", text)
        self.assertNotIn("9527", text)
        record = self.records[name]
        (pair,) = record["pairs"]
        for change in (
            dict(suffix_gc=1),
            dict(suffix_first=False),
            dict(quality_job=9570),
            dict(pairs=[pair | dict(suffix_receiver_384=False)]),
            dict(pairs=[pair | dict(control_job=9569, suffix_job=9570)]),
            dict(pairs=[pair | dict(control_job=9527, suffix_job=9528)]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                panel.panel(name, record | change)
        for missing in ("suffix_first", "suffix_gc"):
            with self.assertRaises(ValueError):
                panel.panel(name, {k: v for k, v in record.items() if k != missing})

    def test_wrong_metadata(self):
        for key, bad in (
            ("quality_job", 9523),
            ("quality_job", 9524.0),
            ("gc_clean", 1),
            ("crop", 768),
            ("world_size", 16),
            ("depth", 8),
            ("cpu_job", 9331),
            ("train_seed", 43),
            ("checkpoint_step", 399),
            ("rollouts", 6),
            ("evaluations", 11),
            ("targets", 3),
            ("seeds", [False, 1, 2, 3, 4]),
            ("seeds", [0, 1, 3, 2, 4]),
            ("extra", 1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                panel.panel(
                    "gc-clean-forward", self.records["gc-clean-forward"] | {key: bad}
                )

    def test_flags_and_order(self):
        for name, key, bad in (
            ("wide-12-suffix-receiver-reverse", "suffix_first", False),
            ("wide-12-suffix", "retained_blocks", 15),
            ("wide-12-index-receiver", "index_receiver_384", 1),
            ("gc-schedule", "gc_clean", True),
            ("gc-clean", "background_delivery", False),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                panel.panel(name, self.records[name] | {key: bad})
        for name, key, bad in (
            ("wide-12-index-receiver", "index_first", True),
            ("wide-12-suffix", "suffix_receiver_384", True),
            ("wide-12-suffix-receiver-reverse", "control_job", 9486),
            ("gc-clean", "scheduled_job", 9483),
            ("receive-12", "round", True),
        ):
            record = example()[name]
            record["pairs"][0][key] = bad
            with self.subTest(name=name), self.assertRaises(ValueError):
                panel.panel(name, record)
        for name in (
            "wide-12",
            "receive-12",
            "wide-12-index-receiver",
            "wide-12-suffix",
        ):
            self.records[name]["pairs"].reverse()
            with self.subTest(name=name), self.assertRaises(ValueError):
                panel.panel(name, self.records[name])

    def test_arithmetic(self):
        for change in (
            lambda p: p["rmsd"].update(delta=0.0),
            lambda p: p["rmsd"].update(control=-1.0, delta=2.0),
            lambda p: p["rmsd"].update(control=float("inf"), delta=-float("inf")),
            lambda p: p["selection"].update(delta=float("nan")),
            lambda p: p["selection"].update(
                control=0.125, delta=p["selection"]["scheduled"] - 0.125
            ),
            lambda p: p["per_seed"][0].update(seed=False),
            lambda p: p["per_seed"][0].update(delta=0.123),
            lambda p: p["per_seed"][0].update(extra=0),
            lambda p: p["per_seed"].pop(),
        ):
            record = example()["gc-clean"]
            change(record["pairs"][0])
            with self.assertRaises(ValueError):
                panel.panel("gc-clean", record)
        self.records["wide-12"]["variation"]["delta"]["median"] += 0.01
        with self.assertRaises(ValueError):
            panel.panel("wide-12", self.records["wide-12"])

    def test_optional_fails_closed(self):
        name = "wide-12-suffix-receiver-reverse"
        path = self.path(name)
        for job in (9511, 9522, 9600):
            path.write_text(json.dumps(self.records[name] | dict(quality_job=job)))
            with self.assertRaises(ValueError):
                panel.render(self.root)
        path.write_text('{"crop":384,' + json.dumps(self.records[name])[1:])
        with self.assertRaises(ValueError):
            panel.render(self.root)
        path.unlink()
        path.symlink_to(self.root / "absent")
        with self.assertRaises(ValueError):
            panel.render(self.root)

    def test_cli(self):
        cmd = [sys.executable, "-BS", panel.__file__, str(self.root)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, panel.render(self.root) + "\n")
        self.path("gc-clean").unlink()
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertNotIn(str(self.root), result.stderr)
