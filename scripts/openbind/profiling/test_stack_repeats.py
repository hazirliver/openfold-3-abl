"""Exercise the public repeat receipts and in-memory negative cases."""

import re
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import stack_repeats as repeats
from scripts.openbind.profiling import test_hopper_scorecard as fixtures

ROOT = card.ROOT


class Repeats(unittest.TestCase):
    def test_other_standard_controls(self):
        tri, index = repeats._other_control(ROOT, 42)
        self.assertIn("[9715](tpf-tri-768-pair.json) | [9725]", tri)
        self.assertIn("+1.67% | 12/12 | +153.3 | +0.000831 | −0.018968", tri)
        self.assertIn("[9726](group-index-batch-768-pair.json) | [9714]", index)
        self.assertIn("+2.32% | 12/12 | +209.4 | +0.002624 | −0.021193", index)
        original = card.read

        def changed(path):
            data = original(path)
            if path.name == card.INDEX_BATCH.quality:
                data["train_seed"] = 43
            return data

        with patch.object(card, "read", changed), self.assertRaises(ValueError):
            repeats._other_control(ROOT, 42)

    def test_dual_other_controls(self):
        a, b = repeats._other_control(ROOT, 43, include_dual=True)[-2:]
        self.assertIn("[9837](tpf-dual-seed43-768-pair.json) | [9729]", a)
        self.assertIn("+2.41% | 12/12 | +221.4 | −0.001254 | −0.012572", a)
        self.assertIn("[9837](tpf-dual-seed43-768-pair.json) | [9783]", b)
        self.assertIn("+2.70% | 12/12 | +250.8 | −0.000760 | +0.007377", b)

    def test_all_other_controls(self):
        for seed, specs in (
            (42, (card.TRI, card.INDEX_BATCH, card.DUAL)),
            (43, (card.SEED_TRI, card.SEED_INDEX, card.SEED_DUAL)),
        ):
            rows = repeats._other_control(ROOT, seed, include_dual=True)
            self.assertEqual(len(rows), 6)
            pairs = {tuple(map(int, re.findall(r"\[(\d+)\]", line))) for line in rows}
            self.assertEqual(
                pairs,
                {(a.jobs[1], b.jobs[0]) for a in specs for b in specs if a != b},
            )
            if seed == 42:
                self.assertIn("−0.000042 | −0.010802 | −0.34 | −1.87", rows[1])
                self.assertIn("+0.000999 | −0.008229 | +1.32 | +7.12", rows[3])
            else:
                self.assertIn("+0.000632 | −0.001074 | +0.21 | −2.13", rows[1])
                self.assertIn("−0.000706 | −0.000633 | +1.04 | +7.39", rows[3])

    def test_reverse_control(self):
        specs = (card.TRI, card.INDEX_BATCH, card.DUAL, card.REVERSE_INDEX)
        rows = repeats._other_control(ROOT, 42, include_dual=True, include_reverse=True)
        self.assertEqual(len(rows), 12)
        self.assertEqual(
            {tuple(map(int, re.findall(r"\[(\d+)\]", row))) for row in rows},
            {(a.jobs[1], b.jobs[0]) for a in specs for b in specs if a != b},
        )
        self.assertIn("−0.000047 | −0.002028 | +0.90 | +6.04", rows[-1])
        self.assertIn("−0.000158 | +0.012921 | +0.12 | −3.89", rows[8])
        self.assertIn(rows[-1], repeats.report())
        with self.assertRaises(ValueError):
            repeats._other_control(ROOT, 43, include_reverse=True)

    def test_second_control(self):
        text = repeats._second_control(ROOT)
        self.assertIn("−0.000201", text)
        self.assertIn("−0.001020 relative to 9552", text)
        self.assertIn("−0.001221 relative to 9627", text)
        original = card.read

        def changed(path):
            data = original(path)
            if path.name == "stack16-delivery-768.json":
                data["schedule_job"] = 9130
            return data

        with patch.object(card, "read", changed), self.assertRaises(ValueError):
            repeats._second_control(ROOT)

    def test_observed_pairs(self):
        text = repeats.report()
        rows = [s.split(" | ") for s in text.splitlines() if " → " in s and "%" in s]
        complete = (ROOT / card.SEED_TRI.quality).is_file()
        index = (ROOT / card.SEED_INDEX.quality).is_file()
        dual = (ROOT / card.SEED_DUAL.quality).is_file()
        reverse = (ROOT / card.REVERSE_INDEX.quality).is_file()
        two_hosts = (ROOT / card.SEED_INDEX16.quality).is_file()
        adds = (ROOT / card.PLAIN_ADDS.quality).is_file()
        self.assertEqual(
            len(rows), 6 + 2 * (complete + index + dual + two_hosts + adds) + reverse
        )
        if adds:
            start = 6 + 2 * (complete + index + two_hosts) + reverse
            self.assertIn("9518 → 9519", rows[start][2])
            self.assertEqual(rows[start][3:5], ["+3.54%", "+2.91%"])
            self.assertIn("9939 → 9940", rows[start + 1][2])
            self.assertIn("stack-seed43-adds-768.md", text)
        if two_hosts:
            start = 6 + 2 * (complete + index) + reverse
            self.assertIn("9888 → 9889", rows[start][2])
            self.assertEqual(rows[start][3:5], ["+2.16%", "+1.76%"])
            self.assertIn("9893 → 9892", rows[start + 1][2])
            self.assertIn("group-index-batch-768-2x8-transfer.md", text)
        if complete:
            self.assertIn("9714 → 9715", rows[6][2])
            self.assertEqual(rows[6][3:5], ["+1.65%", "+1.25%"])
            self.assertIn("9729 → 9730", rows[7][2])
            self.assertIn("standard optimizer", text)
        if index:
            position = 6 + 2 * complete
            self.assertIn("9725 → 9726", rows[position][2])
            self.assertEqual(rows[position][3:5], ["+2.34%", "+1.77%"])
            self.assertIn("9783 → 9784", rows[position + 1][2])
            if reverse:
                self.assertIn("9874 → 9873", rows[position + 2][2])
                self.assertEqual(rows[position + 2][3:5], ["+1.74%", "+1.32%"])
        if dual:
            self.assertIn("9812 → 9811", rows[-2][2])
            self.assertIn("9836 → 9837", rows[-1][2])
        expected = (
            ("9588", "+3.88%", "+3.30%", 12, "−0.18", "−0.80"),
            ("9669", "+3.60%", "+3.02%", 12, "+1.55", "−1.72"),
            ("9625", "+1.14%", "+0.97%", 11, "−0.16", "+1.94"),
            ("9705", "+0.90%", "+0.77%", 10, "−0.06", "+0.55"),
            ("9627", "+2.51%", "+2.11%", 12, "+0.85", "+9.25"),
            ("9702", "+2.62%", "+1.90%", 12, "+0.40", "+9.47"),
        )
        for index, (job, speed, full, wins, gpu, watts) in enumerate(expected):
            row = rows[index]
            self.assertEqual(row[1], str(42 + index % 2))
            self.assertIn(job, row[2])
            self.assertEqual(row[3:5], [speed, full])
            self.assertIn(f"[{wins}/12]", row[5])
            self.assertEqual(row[6:8], [gpu, watts])
        self.assertIn("−0.000450 | −0.001774", text)
        self.assertIn("+0.001125 | +0.002757", text)
        self.assertIn("+0.002363 | −0.004244", text)
        self.assertIn("−0.001221 | +0.003886", text)
        for link in re.findall(r"\]\(([^)]+)\)", text):
            self.assertEqual(link, Path(link).name)
            self.assertTrue((ROOT / link).is_file())

    def test_standard_additions_against_all_other_controls(self):
        plain = card.PLAIN_ADDS
        timing, panel = fixtures.block_pair_receipts(ROOT, plain)
        files = {
            ROOT / f"{plain.timing}.json": timing,
            ROOT / f"{plain.timing}-blocks.json": fixtures.block_receipt(plain, timing),
            ROOT / plain.quality: panel,
        }
        read = card.read
        with patch.object(card, "read", lambda p: files[p] if p in files else read(p)):
            for seed, spec in ((42, repeats.STANDARD_ADDS), (43, plain)):
                rows = repeats._other_control(
                    ROOT,
                    seed,
                    include_dual=True,
                    include_reverse=seed == 42,
                    include_adds=True,
                )
                count = 4 if seed == 42 else 3
                self.assertEqual(len(rows), count * (count + 1))
                for job in spec.jobs:
                    self.assertEqual(sum(f"[{job}]" in row for row in rows), count)

    def test_dual_waits_for_second_panel(self):
        spec = card.SEED_DUAL
        timing, panel = fixtures.block_pair_receipts(ROOT, spec)
        blocks = fixtures.block_receipt(spec, timing)
        # Rehearse both availability states without changing public receipts.
        files = {
            ROOT / f"{spec.timing}.json": timing,
            ROOT / f"{spec.timing}-blocks.json": blocks,
            ROOT / spec.quality: panel,
        }
        read, is_file = card.read, Path.is_file
        records = card.allocations(ROOT)
        for job, elapsed in zip(spec.jobs, (2250, 2900), strict=True):
            records[job] = dict(job=job, elapsed_s=elapsed, ranks=8)

        def available(path):
            return ready if path == ROOT / spec.quality else is_file(path)

        with (
            patch.object(Path, "is_file", available),
            patch.object(card, "read", lambda p: files[p] if p in files else read(p)),
            patch.object(card, "allocations", lambda root: records.copy()),
        ):
            ready = False
            self.assertNotIn(card.DUAL.name, repeats.report())
            ready = True
            text = repeats.report()
            a, b = [s for s in text.splitlines() if s.startswith("| " + card.DUAL.name)]
            self.assertIn("(trial first) | 42 | [9812 → 9811]", a)
            self.assertIn("+2.26% | −17.06%", a)
            self.assertIn("(control first) | 43 | [9836 → 9837]", b)
            self.assertIn(
                card.signed(timing["comparison"]["throughput_pct"], 2) + "%", b
            )
            self.assertIn(card.signed(100 * (2250 / 2900 - 1), 2) + "%", b)
            self.assertIn(f"[{panel['quality_job']}]({spec.quality})", b)
            self.assertIn("only the trial pays for both cold builds", text)
            self.assertIn("cannot separate their effects", text)
            for target, change in (
                (timing["original"]["coverage"], dict(custom_build=1)),
                (timing["original"]["coverage"], dict(custom_hooks=1)),
                (timing, dict(reference_job=9310)),
                (panel["pairs"][0], dict(original_job=9837, tiles_job=9836)),
                (blocks, dict(jobs=[9837, 9836])),
            ):
                with (
                    self.subTest(change=change),
                    patch.dict(target, change),
                    self.assertRaises(ValueError),
                ):
                    repeats.report()

    def test_all_panels_required(self):
        required = (
            card.loop_adds(ROOT),
            card.seed_adds(ROOT),
            card.softmax_pair(ROOT),
            card.optimizer16_pair(ROOT),
            card.SEED_SOFTMAX,
            card.SEED_OPT16,
            card.TRI,
            card.SEED_TRI,
            card.INDEX_BATCH,
            card.SEED_INDEX,
            card.DUAL,
            card.SEED_DUAL,
            repeats.STANDARD_ADDS,
            card.PLAIN_ADDS,
        )
        with patch.object(Path, "is_file", return_value=False):
            for spec in required:
                with self.assertRaises(ValueError):
                    repeats._quality(ROOT, spec, {})

    def test_new_panels_must_match_both_training_jobs(self):
        for base, spec in (
            (card.softmax_pair(ROOT), card.SEED_SOFTMAX),
            (card.optimizer16_pair(ROOT), card.SEED_OPT16),
        ):
            timing = card.read(ROOT / f"{spec.timing}.json")
            panel = card.read(ROOT / base.quality)
            panel.pop("stack_softmax_pair", None)
            if spec == card.SEED_OPT16:
                panel.pop("reference_job")
            for k in (
                "train_seed",
                "parent_job",
                "audit384_job",
                "audit_job",
                "smoke_job",
                "schedule_job",
                "dispatch_reference",
                "reference_job",
                "optimizer_smoke_job",
            ):
                if k in timing:
                    panel[k] = timing[k]
            panel["quality_job"] = 12345
            for role, job in zip(spec.roles, spec.jobs, strict=True):
                panel["pairs"][0][role + "_job"] = job
            with (
                patch.object(Path, "exists", return_value=True),
                patch.object(card, "read", return_value=panel),
            ):
                self.assertIn("[12345]", repeats._quality(ROOT, spec, timing))
                panel["pairs"][0][spec.roles[1] + "_job"] -= 1
                with self.assertRaises(ValueError):
                    repeats._quality(ROOT, spec, timing)

    def test_missing_or_inconsistent_allocation(self):
        spec = card.loop_adds(ROOT)
        for changes in (None, {"ranks": 16}, {"elapsed_s": 1}):
            records = card.allocations(ROOT)
            if changes is None:
                del records[9588]
            else:
                records[9589].update(changes)
            with self.assertRaises(ValueError):
                repeats._row(ROOT, records, "adds", 42, spec.jobs, spec)

    def test_reject_altered_counter_and_blocks(self):
        read = card.read
        for spec in (card.loop_adds(ROOT), card.SEED_OPT16):
            for field in ("updates", "mean_counter_w", "faster_blocks"):

                def altered(path, field=field, spec=spec):
                    data = read(path)
                    if field == "faster_blocks":
                        if path.name == spec.timing + "-blocks.json":
                            data[field] -= 1
                    elif path.name == spec.timing + ".json":
                        data[spec.roles[0]]["power"][field] = 0
                    return data

                with patch.object(card, "read", altered), self.assertRaises(ValueError):
                    repeats.report()
