"""Offline checks of scalar norm diagnostics on identical draw schedules."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import stack_clip_check as clips


class ClipCheck(unittest.TestCase):
    def setUp(self):
        self.spec = clips.card.TRI
        self.row = clips.card.read(clips.card.ROOT / "tpf-tri-768-clip.json")

    def test_reconcile(self):
        table = clips.report(self.spec, self.row)
        self.assertIn("1 clipped and 1,592 unclipped", table)
        self.assertIn("0.137759–0.177420 | 0.184104", table)
        self.assertIn("0.129484–0.151019 | 0.150051", table)
        self.assertIn("0.134181–0.190608 | 0.194053", table)
        self.assertAlmostEqual(clips.measure(self.row, "disagreement"), 0.034802716)

    def test_control_ranges(self):
        _, controls = clips.history()
        self.assertEqual(len(controls), 15)
        for p in controls:
            self.assertLess(
                clips.measure(p, "trimmed"), clips.measure(self.row, "trimmed")
            )
            self.assertNotIn(9574, [p["left"], p["right"]])

    def test_concurrent_build(self):
        from scripts.openbind.profiling import test_hopper_scorecard as samples
        from scripts.openbind.profiling import tpf_overlap_pair

        card = clips.card
        spec = card.OVERLAP._replace(jobs=(10058, 10057))
        original = card.read
        exports = {}

        def read(path):
            if path.name in exports:
                return exports[path.name]
            return original(path)

        with patch.multiple(
            card, OVERLAP=spec, BLOCK_PAIRS=(*card.BLOCK_PAIRS, spec), read=read
        ):
            timing, panel = samples.block_pair_receipts(card.ROOT, spec)
            exports[spec.timing + ".json"] = timing
            blocks = original(card.ROOT / (spec.timing + "-blocks.json"))
            exports[spec.timing + "-blocks.json"] = blocks
            row = original(card.ROOT / (spec.panel + "-clip.json"))
            text = clips.report(spec, row)
            self.assertIn("trial (10057) ran first", text)
            self.assertIn("Only 10058 is matched to 10057", text)
            card.panel(spec, 768, panel)
            pins = dict(
                plan=tpf_overlap_pair.PLAN,
                helpers=tpf_overlap_pair.HELPERS,
                files={"stack_joint_pair.py": "1" * 64},
            )
            with patch.object(tpf_overlap_pair, "snapshot", return_value=pins):
                script = clips.emit(spec)
            compile(script, "overlap-clip", "exec")
            self.assertIn(str(spec.jobs), script)
            self.assertIn(tpf_overlap_pair.PLAN, script)
            with self.assertRaises(ValueError):
                clips.check(spec, row | dict(left=spec.jobs[1]))
            timing["tiles"]["timed_valid_tokens"] -= 1
            with self.assertRaises(ValueError):
                clips.check(spec, row)

    def test_index_peak(self):
        spec = clips.card.INDEX_BATCH
        row = clips.card.read(clips.card.ROOT / "group-index-batch-768-clip.json")
        table = clips.report(spec, row)
        self.assertIn("control maximum of 28.045921", table)
        self.assertIn("trial maximum was 94.961945", table)
        self.assertIn("0.041823", table)
        self.assertIn("+2.11% against that median", table)
        # The largest absolute difference would be too small to cover the peaks.
        with self.assertRaises(ValueError):
            clips.check(spec, row | {"max_abs_rank_preclip_delta": 66.0})

    def test_timing_controls(self):
        runs, _ = clips.history()
        table = "\n".join(clips.timing_context(self.spec, runs))
        self.assertEqual(table.count("| 12/12 |"), 6)
        self.assertIn("+1.03% | 12/12 | +83.90", table)
        self.assertIn("+1.44% against that median", table)
        with self.assertRaises(ValueError):
            clips.blocks("stack-compile-768-receiver-pair", "sync", 9358)
        runs.pop(9490)
        with self.assertRaises(ValueError):
            clips.timing_context(self.spec, runs)

    def test_dual_trial_first(self):
        from scripts.openbind.profiling import tpf_dual_pair as pair

        spec = clips.SPECS["dual"]
        self.assertEqual(spec.jobs, (9812, 9811))
        # Keep the measured scalar distances and blocks from a complete seed-42
        # fixture. Change only the job binding and the two coverage schemas.
        record = clips.timing(self.spec)
        record["smoke_job"] = pair.SMOKE
        blocks = clips.card.read(clips.card.ROOT / (self.spec.timing + "-blocks.json"))
        blocks["jobs"] = list(spec.jobs)
        for key, job in zip(spec.roles, spec.jobs, strict=True):
            arm = record[key]
            arm["job"] = job
            counts = (
                pair.counts(200, 287)
                if key == "tiles"
                else dict(custom_build=0, custom_hooks=0)
            )
            arm["coverage"] = dict(ranks=8, updates=200, rank_updates=1600, **counts)
        saved = {
            spec.timing + ".json": record,
            spec.timing + "-blocks.json": blocks,
        }
        prior = clips.card.read

        def read(path):
            return saved[path.name] if path.name in saved else prior(path)

        row = self.row | dict(left=9812, right=9811)
        with patch.object(clips.card, "read", read):
            text = clips.report(spec, row)
            self.assertIn("9812 → 9811", text)
            self.assertIn("trial (9811) ran first", text)
            self.assertIn("control (9812) skipped both builds and hooks", text)
            self.assertIn("0.137759–0.177420 | 0.184104", text)
            self.assertIn("+1.44% against that median", text)
            with self.assertRaises(ValueError):
                clips.check(spec, row | dict(left=9811, right=9812))
            record["original"]["coverage"]["custom_hooks"] = 1
            with self.assertRaises(ValueError):
                clips.check(spec, row)

    def test_corruption(self):
        for k, v in (
            ("right", 9574),
            ("both_clipped", True),
            ("clip_disagreements", 3),
            ("shared_unclipped", 1589),
            ("mean_abs_mean_loss_delta", 0.0021),
            ("mean_abs_rank_preclip_delta", 0.21),
            ("mean_abs_rank_capped_delta", 0.17),
            ("mean_abs_unclipped_norm_delta", 0.12),
            ("extra", 1),
        ):
            with self.subTest(k), self.assertRaises(ValueError):
                clips.check(self.spec, self.row | {k: v})

    def test_disjoint(self):
        # Two draws repeated equally often, with opposite clipping.
        a = dict(preclip=dict(mean=9.0, mean_capped=6.0))
        p = dict(
            mean_abs_rank_preclip_delta=14.0,
            mean_abs_rank_capped_delta=8.0,
            mean_abs_unclipped_norm_delta=0.0,
            shared_unclipped=0,
            both_clipped=0,
            clip_disagreements=1600,
        )
        clips.bounds(a, a, p)
        with self.assertRaises(ValueError):
            clips.bounds(a, a, p | dict(mean_abs_rank_capped_delta=9.0))

    def test_separate_seed(self):
        from scripts.openbind.profiling.test_tpf_tri_seed import fixture

        prior = clips.timing
        spec = clips.card.SEED_TRI
        second = fixture()

        def read(pair):
            return second if pair == spec else prior(pair)

        with patch.object(clips, "timing", read):
            text = clips.report(spec, self.row | dict(left=9729, right=9730))
            self.assertIn("Seed 42 | Seed 43", text)
            self.assertNotIn("Range between controls", text)
            with self.assertRaises(ValueError):
                clips.report(spec, self.row)

    def test_index_separate_seed(self):
        spec = clips.card.SEED_INDEX
        first = clips.card.INDEX_BATCH
        prior = clips.timing
        repeat = prior(first)
        for role, job in zip(spec.roles, spec.jobs, strict=True):
            repeat[role]["job"] = job
        row = clips.card.read(clips.card.ROOT / f"{first.panel}-clip.json")
        second = row | dict(left=spec.jobs[0], right=spec.jobs[1])

        def read(case):
            return repeat if case == spec else prior(case)

        with patch.object(clips, "timing", read):
            text = clips.report(spec, second)
            self.assertIn("group-index-batch-768-clip.md", text)
            self.assertIn("0.155272 | 0.155272", text)
            self.assertNotIn("Range between controls", text)
            with self.assertRaises(ValueError):
                clips.report(spec, row)


class SeedDualClipCheck(unittest.TestCase):
    def setUp(self):
        from scripts.openbind.profiling.test_tpf_dual_seed import fixture

        spec = self.spec = clips.SPECS["dual43"]
        self.assertEqual(spec.jobs, (9836, 9837))
        # The fixture reuses seed-42 scalars with seed-43 coverage and schedule.
        record = self.record = fixture()
        record["reference_job"] = spec.jobs[0]
        for role, job in zip(spec.roles, spec.jobs, strict=True):
            record[role]["job"] = job
        prior = clips.card.read
        self.row = prior(clips.card.ROOT / "tpf-dual-768-clip.json") | dict(
            left=spec.jobs[0], right=spec.jobs[1]
        )
        index = clips.card.SEED_INDEX.timing + ".json"
        self.index = prior(clips.card.ROOT / index)

        def read(path):
            if path.name == spec.timing + ".json":
                return record
            if path.name == index:
                return self.index
            return prior(path)

        self.enterContext(patch.object(clips.card, "read", read))

    def test_same_seed_context(self):
        with patch.object(clips, "history", side_effect=AssertionError):
            text = clips.report(self.spec, self.row)
        for fragment in (
            "9836 → 9837",
            "Seed 42 | Seed 43",
            "tpf-dual-768-clip.md",
            "control (9836) ran first",
            "without custom builds or hooks",
            "Only the trial (9837)",
            "[9729](tpf-tri-seed43-768-pair.json) clipped 5 draws",
            "[9783](group-index-batch-768-seed43-pair.json) clipped 6 draws",
        ):
            self.assertIn(fragment, text)
        self.assertNotIn("Range between controls", text)
        self.assertNotIn("Trial throughput gain", text)
        self.index["control"]["preclip"]["threshold"] = 11
        with self.assertRaises(ValueError):
            clips.report(self.spec, self.row)

    def test_binding(self):
        with self.assertRaises(ValueError):
            clips.check(self.spec, self.row | dict(left=9837, right=9836))
        for target, key, value in (
            (self.record, "parent_job", 8051),
            (self.record, "smoke_job", 9712),
            (self.record, "reference_job", 9310),
            (self.record["original"]["coverage"], "custom_build", 1),
            (self.record["original"]["coverage"], "custom_hooks", 1),
            (self.record["tiles"]["coverage"], "recycles", 2296),
            (self.record["tiles"]["preclip"], "threshold", 11),
        ):
            with (
                self.subTest(key),
                patch.dict(target, {key: value}),
                self.assertRaises(ValueError),
            ):
                clips.check(self.spec, self.row)

    def test_emit_control_then_trial(self):
        from scripts.openbind.profiling import tpf_dual_seed as seed

        def build(root):
            reader = root / "candidate/src" / seed.seed.TOOLS / seed.READER
            reader.parent.mkdir(parents=True)
            reader.write_text("# staged reader\n")
            return dict(manifests={"candidate/helpers": "b" * 64})

        with patch.object(seed, "build", side_effect=build):
            script = clips.emit(self.spec)
        compile(script, "dual43", "exec")
        for fragment in (
            seed.PLAN,
            "b" * 64,
            "import stack_dual_seed_pair as pair",
            "pair.extract(root, *(9836, 9837))",
            "zip(('candidate', 'candidate'), pair.KEYS",
            clips.digest(self.record),
        ):
            self.assertIn(fragment, script)
