"""Offline fixtures for the 768 control and paired quality report."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_panel as panel
from scripts.openbind.profiling.test_hopper_scorecard import (
    combined_quality,
    combined_timing,
    joint_quality,
    joint_timing,
    softmax_receipts,
)


def pair(index, a, b, left, right):
    def values(x, y):
        return {a: x, b: y, "delta": y - x}

    s = 0.8 + index / 100
    row = {
        "round": index,
        f"{a}_job": left,
        f"{b}_job": right,
        "selection": values(s, s + 0.001),
        "rmsd": values(1.01, 1.0),
        "per_seed": [
            dict(seed=i, **values(s + (i - 2) / 1000, s + 0.001)) for i in range(5)
        ],
    }
    if a == "sync":
        row["receiver_loop"] = index == 2
    return row


def example(name):
    receive = name == "receive"
    return dict(
        crop=768,
        depth=8,
        world_size=8,
        reference_job=9310,
        quality_job=9500 if receive else 9501,
        train_seed=42,
        checkpoint_step=400,
        checkpoints=4,
        evaluations=20,
        targets=4,
        rollouts=5,
        seeds=list(range(5)),
        pairs=(
            [
                pair(1, "sync", "receive", 9357, 9358),
                pair(2, "sync", "receive", 9389, 9390),
            ]
            if receive
            else [
                pair(1, "stock", "packed", 9409, 9410),
                pair(2, "plain", "fused", 9421, 9422),
            ]
        ),
    )


class StackPanelTest(unittest.TestCase):
    def test_recent_delivery_controls(self):
        card = panel.hopper_scorecard
        spec = card.TPF_SLOT
        data = card.read(panel.ROOT / spec.quality)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(panel.delivery_panel(root, spec))
            source = root / spec.quality
            source.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Missing delivery timing"):
                panel.delivery_panel(root, spec)
            clock = spec.timing + ".json"
            (root / clock).write_bytes((panel.ROOT / clock).read_bytes())
            job, ends = panel.delivery_panel(root, spec)
            self.assertEqual(job, data["quality_job"])
            self.assertEqual(tuple(ends), (9691, 9692))
            self.assertAlmostEqual(
                ends[9692].selection - ends[9691].selection, 0.001586, places=6
            )
            for change in (dict(train_seed=43), dict(background_delivery=False)):
                source.write_text(json.dumps(dict(data, **change)))
                with self.assertRaises(ValueError):
                    panel.delivery_panel(root, spec)
            with self.assertRaises(ValueError):
                panel.delivery_panel(root, card.SEED_OPT16)

    def test_recent_aggregate(self):
        text = panel.render(panel.ROOT, verified_base=True)
        self.assertIn("9691 → 9692 | +0.001586", text)
        self.assertIn("9700 → 9701 | -0.000835", text)
        count = sum((panel.ROOT / s.quality).exists() for s in panel.RECENT)
        self.assertIn(f"Background delivery ({6 + count} jobs) spans", text)
        self.assertEqual(text.count("| Background delivery | 9691 |"), 1)
        if (panel.ROOT / panel.hopper_scorecard.DUAL.quality).is_file():
            self.assertIn("9812 → 9811 | -0.000006 | +0.013434", text)
            self.assertEqual(text.count("| Background delivery | 9812 |"), 1)

    def report(self, records, timing=None, *, joint=None, softmax=None):
        base = {
            job: panel.scores(s, rmsd, [s] * 5)
            for job, s, rmsd in (
                (9310, 0.8, 1.0),
                (9344, 0.81, 0.99),
                (9343, 0.807, 1.01),
            )
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(panel, "base", return_value=base),
        ):
            for key, record in records.items():
                path = Path(tmp) / f"stack-{key}-768-quality.json"
                path.write_text(json.dumps(record))
            if timing is not None:
                path = Path(tmp) / "stack-loop-adds-768-pair.json"
                path.write_text(json.dumps(timing))
            if softmax is not None:
                path = Path(tmp) / "stack-softmax-768-pair.json"
                path.write_text(json.dumps(softmax))
            if joint is not None:
                path = Path(tmp) / "stack-joint-768-pair.json"
                path.write_text(json.dumps(joint))
            return panel.render(Path(tmp))

    def test_controls_only(self):
        text = self.report({})
        self.assertIn("9310 → 9344 | +0.010000 | -0.010000", text)
        self.assertIn("9344 → 9343 | -0.003000 | +0.020000", text)
        self.assertIn("control (2 jobs)", text)
        self.assertNotIn("9357", text)
        self.assertIn("cannot establish equivalence", text)

    def test_portable_base_is_explicit(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        receipt = (panel.ROOT / panel.BASE_FILE).read_bytes()
        (root / panel.BASE_FILE).write_bytes(receipt)
        with patch.object(panel, "base", side_effect=ValueError("no raw suites")):
            for fn in (panel.render, panel.export_base):
                with self.assertRaisesRegex(ValueError, "no raw suites"):
                    fn(root)
            text = panel.render(root, verified_base=True)
        self.assertIn("9310 → 9344 | +0.001487", text)
        cmd = [sys.executable, "-BS", panel.__file__, str(root), "--verified-base"]
        self.assertEqual(subprocess.check_output(cmd), (text + "\n").encode())
        conflict = subprocess.run([*cmd, "--export-base"], capture_output=True)
        self.assertEqual((conflict.returncode, conflict.stdout), (2, b""))

    def test_base_integrity_and_score_checks(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / panel.BASE_FILE
        source = panel.ROOT / panel.BASE_FILE
        with self.assertRaisesRegex(ValueError, "Missing or linked"):
            panel.render(root, verified_base=True)
        path.symlink_to(source)
        with self.assertRaisesRegex(ValueError, "Missing or linked"):
            panel.load_base(root)
        path.unlink()
        raw = source.read_bytes()
        rows = json.loads(raw)
        rows["9310"]["seeds"].reverse()  # Same mean, different paired comparisons.
        reencoded = (json.dumps(rows, separators=(",", ":")) + "\n").encode()
        for changed in (raw.rstrip(), reencoded):
            path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "Changed base"):
                panel.load_base(root)
        rows["9344"]["selection"] += 0.01
        bad = json.dumps(rows).encode()
        path.write_bytes(bad)
        with (
            patch.object(panel, "BASE_SHA256", hashlib.sha256(bad).hexdigest()),
            self.assertRaisesRegex(ValueError, "inconsistent seed mean"),
        ):
            panel.load_base(root)

    def test_panels_independent_and_combined(self):
        for names in (("receive",), ("kernel",), ("receive", "kernel")):
            with self.subTest(names=names):
                records = {name: example(name) for name in names}
                text = self.report(records)
                self.assertEqual(text, self.report(records))
                self.assertEqual("9357 → 9358" in text, "receive" in names)
                self.assertEqual("9389 → 9390" in text, "receive" in names)
                self.assertEqual("9409 → 9410" in text, "kernel" in names)
                self.assertEqual("9421 → 9422" in text, "kernel" in names)
                self.assertIn("+0.001000 | -0.010000 | +0.003000 | +0.002000", text)
                if len(names) == 2:
                    self.assertIn("control (5 jobs)", text)
                    self.assertIn("batched optimizer (2 jobs)", text)

    def test_projection_stores_with_delivery(self):
        head = dict(
            example("kernel"),
            quality_job=9550,
            pairs=[pair(1, "original", "direct", 9543, 9544)],
            checkpoints=2,
            evaluations=10,
            background_delivery=True,
        )
        report = self.report(dict(receive=example("receive"), head=head))
        self.assertIn("Background delivery (2 jobs)", report)
        self.assertIn("Head-major stores with delivery | 9544", report)
        self.assertIn("9543 → 9544 | +0.001000", report)
        for change in (
            dict(background_delivery=False),
            dict(quality_job=9544),
            dict(pairs=[pair(1, "original", "direct", 9544, 9543)]),
        ):
            with self.assertRaises(ValueError):
                self.report(dict(head=dict(head, **change)))

    def test_delivery_controls_and_new_optimizer_pair(self):
        extra = dict(
            example("kernel"),
            quality_job=9510,
            pairs=[
                pair(1, "control", "indexed", 9459, 9460),
                pair(2, "unfused", "gated", 9472, 9473),
            ],
        )
        optimizer = dict(
            example("kernel"),
            quality_job=9511,
            pairs=[pair(1, "compiled", "batched", 9490, 9491)],
            checkpoints=2,
            evaluations=10,
            background_delivery=True,
        )
        text = self.report(
            dict(receive=example("receive"), extra=extra, optimizer=optimizer)
        )
        for expected in (
            "Background delivery (3 jobs)",
            "9459 → 9460",
            "9472 → 9473",
            "9490 → 9491",
        ):
            self.assertIn(expected, text)
        for change in (
            dict(background_delivery=False),
            dict(evaluations=20),
            dict(checkpoints=4),
        ):
            with self.assertRaises(ValueError):
                self.report(dict(optimizer=dict(optimizer, **change)))

    def test_ordered_additions_delivery_control(self):
        adds = dict(
            example("kernel"),
            quality_job=9521,
            pairs=[pair(1, "original", "fused", 9518, 9519)],
            checkpoints=2,
            evaluations=10,
            background_delivery=True,
        )
        text = self.report(dict(receive=example("receive"), adds=adds))
        self.assertIn("Background delivery (2 jobs)", text)
        self.assertIn("9518 → 9519", text)
        for change in (
            dict(background_delivery=False),
            dict(quality_job=9519),
            dict(pairs=[pair(1, "original", "fused", 9519, 9518)]),
        ):
            with self.assertRaises(ValueError):
                self.report(dict(adds=dict(adds, **change)))

    def test_joint_requires_timing_and_stock_template_coverage(self):
        records = {"receive": example("receive")}
        before = self.report(records)
        self.assertEqual(before, self.report(records, joint=joint_timing()))
        records["joint"] = joint_quality()
        with self.assertRaisesRegex(ValueError, "Missing joint timing"):
            self.report(records)
        text = self.report(records, joint=joint_timing())
        self.assertIn("Background delivery (2 jobs)", text)
        self.assertIn("Background delivery | 9573 |", text)
        self.assertIn("Joint attention tiles with delivery | 9574 |", text)
        self.assertIn("9573 → 9574 | +0.000810 | -0.012813", text)
        incomplete = joint_timing()
        incomplete["tiles"]["coverage"]["stock16_backward"] -= 1
        with self.assertRaises(ValueError):
            self.report(records, joint=incomplete)
        for change in (
            lambda r: r.update(background_delivery=False),
            lambda r: r.update(receiver_loop=True),
            lambda r: r.update(reference_job=9571),
            lambda r: r.update(quality_job=9574),
            lambda r: r["pairs"][0].update(original_job=9574, tiles_job=9573),
            lambda r: r["pairs"][0].update(original_job=9573.0),
            lambda r: r["pairs"][0]["per_seed"][0].update(extra=1),
            lambda r: r["pairs"][0]["selection"].update(delta=0.0),
        ):
            bad = joint_quality()
            change(bad)
            with self.assertRaises(ValueError):
                self.report({"joint": bad}, joint=joint_timing())
        records["receive"]["quality_job"] = records["joint"]["quality_job"]
        with self.assertRaisesRegex(ValueError, "Reused job"):
            self.report(records, joint=joint_timing())

    def test_additions_with_batched_optimizer(self):
        records = {"receive": example("receive")}
        before = self.report(records)
        self.assertEqual(before, self.report(records, combined_timing()))
        records["loop-adds"] = combined_quality()
        text = self.report(records, combined_timing())
        self.assertIn("Background delivery with batched optimizer | 9601 |", text)
        self.assertIn(
            "Ordered additions with delivery and batched optimizer | 9603 |", text
        )
        self.assertIn("9601 → 9603 | +0.000810 | -0.012813", text)
        self.assertIn("Background delivery with batched optimizer (2 jobs)", text)
        self.assertEqual(text.count("9601 →"), 1)
        self.assertEqual(before, self.report({"receive": example("receive")}))
        with self.assertRaises(ValueError):
            self.report(records)
        for change in (
            lambda r: r.update(receiver_loop=1),
            lambda r: r.update(extra="private"),
            lambda r: r.update(checkpoints=4),
            lambda r: r["pairs"][0].update(fused_job=9602),
            lambda r: r["pairs"][0]["per_seed"][0].update(seed=1),
            lambda r: r["pairs"][0]["selection"].update(delta=0.0),
        ):
            bad = combined_quality()
            change(bad)
            with self.assertRaises(ValueError):
                self.report({"loop-adds": bad}, combined_timing())
        records["receive"]["quality_job"] = 9601
        with self.assertRaisesRegex(ValueError, "Reused job"):
            self.report(records, combined_timing())
        with self.assertRaises(ValueError):
            self.report({"adds": combined_quality()})

    def test_softmax_uses_ordered_reference(self):
        for loop in (False, True):
            timing, record = softmax_receipts(loop)
            data = {"softmax": record, "loop-adds": combined_quality()}
            text = self.report(data, combined_timing(), softmax=timing)
            label = panel.BATCHED_ADDS if loop else panel.STOCK_ADDS
            self.assertIn(f"| {label} | 9612 |", text)
            self.assertIn("9612 → 9614", text)
            self.assertIn("Strided softmax over ordered additions", text)
            record["original_mode"] = "original"
            with self.assertRaises(ValueError):
                self.report(data, combined_timing(), softmax=timing)

    def test_changed_protocol_order_or_scores(self):
        for change in (
            lambda x: x.update(train_seed=43),
            lambda x: x.update(reference_job=9344),
            lambda x: x.update(checkpoints=5),
            lambda x: x.update(quality_job=9390),
            lambda x: x["pairs"].reverse(),
            lambda x: x["pairs"][0].update(sync_job=9358),
            lambda x: x["pairs"][0].update(receiver_loop=0),
            lambda x: x["pairs"][0]["rmsd"].update(delta=0.0),
            lambda x: x["pairs"][1]["selection"].update(sync=0.0),
            lambda x: x["pairs"][1]["per_seed"].pop(),
            lambda x: x["pairs"][1]["per_seed"][1].update(seed=0),
            lambda x: x["pairs"][1]["per_seed"][1].update(delta=0.1),
            lambda x: x["pairs"][1]["per_seed"][1].update(receive=float("nan")),
        ):
            record = example("receive")
            change(record)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.report({"receive": record})
        kernel = example("kernel")
        kernel.update(quality_job=9500)
        with self.assertRaisesRegex(ValueError, "Reused job"):
            self.report({"receive": example("receive"), "kernel": kernel})

    @unittest.skipUnless(
        all(
            (panel.ROOT / f"stack-{name}-prefetch-8-1x8-768/comparison.json").is_file()
            for name in ("compile", "loop")
        ),
        "The two collected suites are optional in portable bundles",
    )
    def test_collected_scores(self):
        rows = panel.base(panel.ROOT)
        self.assertEqual(set(rows), {9310, 9344, 9343})
        self.assertAlmostEqual(
            rows[9344].selection - rows[9310].selection, 0.0014868322
        )
        self.assertAlmostEqual(rows[9343].rmsd - rows[9344].rmsd, 0.0144504681)
        self.assertEqual(rows, panel.load_base(panel.ROOT))
        with patch.object(panel, "base", side_effect=lambda root: rows.copy()):
            self.assertEqual(
                panel.export_base(panel.ROOT),
                (panel.ROOT / panel.BASE_FILE).read_bytes(),
            )
            self.assertEqual(
                panel.render(panel.ROOT), panel.render(panel.ROOT, verified_base=True)
            )


if __name__ == "__main__":
    unittest.main()
