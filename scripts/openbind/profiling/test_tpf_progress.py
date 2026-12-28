"""Check the historical comparison independently of cluster access."""

import copy
import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import tpf_progress as progress


class Progress(unittest.TestCase):
    def setUp(self):
        self.data = progress.card.read(progress.card.ROOT / "tpf-progress.json")

    def test_diagnostic(self):
        from scripts.openbind.profiling.test_tpf_stack_trace import example

        data = dict(
            job_id=9785,
            manifest_sha256="4c370d171933a0a4a13e998b36b128e38272736ac82e44c2db5f2766afcf479e",
            experiment="tpf-stack-trace",
            **example(),
        )
        with (
            patch.object(progress.card, "read", lambda p: copy.deepcopy(data)),
            patch("pathlib.Path.exists", return_value=True),
            patch.object(progress, "order_check", return_value=[]),
        ):
            report = "\n".join(progress.diagnostic())
            self.assertIn(
                "100.0% | 100.0% | 100.0% | 600.0 | 640.0 | 0 | 0 | 1", report
            )
            self.assertIn("both changes was +9.89%", report)
            data["summary"]["installed"]["gc2_ms"] = 0
            with self.assertRaises(ValueError):
                progress.diagnostic()

    def test_exchange(self):
        from scripts.openbind.profiling.test_tpf_stack_swap import example
        from scripts.openbind.profiling.test_tpf_stack_trace import example as initial

        data = dict(
            job_id=9786,
            experiment="tpf-stack-swap",
            manifest_sha256="e524fa53b0da0826a4497d9e4e6a0c4a0948d30691a30451b190f0b2e6d2687a",
            **example(),
        )
        with (
            patch.object(progress.card, "read", lambda p: copy.deepcopy(data)),
            patch("pathlib.Path.exists", return_value=True),
        ):
            out = "\n".join(progress.order_check(initial()))
            self.assertIn("64.000 → 58.240", out)
            self.assertIn("+9.89% to +9.89%", out)
            self.assertIn("9786 | both", out)
            data["swap_job"] = 0
            with self.assertRaises(ValueError):
                progress.order_check(initial())

    def test_combined_stack(self):
        from scripts.openbind.profiling.test_tpf_stack_combo import example

        data = dict(
            job_id=9782,
            manifest_sha256="49723422ce216653e8c2a18d4ffc3c5aefc8a76b923f62a72adf1de53852db53",
            experiment="tpf-stack-combo",
            **example(),
        )
        with (
            patch.object(progress.card, "read", lambda p: copy.deepcopy(data)),
            patch("pathlib.Path.exists", return_value=True),
        ):
            report = "\n".join(progress.combined_stack())
            self.assertIn("16 rounds increased 9.89%", report)
            self.assertIn("Installed → Both | 9.00% | 180.00 | 16/16", report)
            self.assertIn("median interaction was -20.00 ms", report)
            self.assertIn("0/6 checks", report)
            self.assertIn("3/3 changes", report)
            data["samples"][0]["both"]["dispatch"]["attention_backward"] = 0
            with self.assertRaises(ValueError):
                progress.combined_stack()

    def test_full_stack(self):
        from scripts.openbind.profiling.test_tpf_stack import example

        data = dict(
            job_id=9781,
            manifest_sha256="70d96a99b646aa4ca1eabcd8ad70b83234f1e81645b43712d50dd914b2cb6bbb",
            experiment="tpf-stack",
            **example(),
        )
        with (
            patch.object(progress.card, "read", lambda p: copy.deepcopy(data)),
            patch("pathlib.Path.exists", return_value=True),
        ):
            report = "\n".join(progress.full_stack())
            self.assertIn("5.50% less median wall time", report)
            self.assertIn("110.00 ms overall", report)
            self.assertIn("120.00 ms with the installed arm first", report)
            self.assertIn("110.00 to 110.00 ms", report)
            data["manifest_sha256"] = "bad"
            with self.assertRaises(ValueError):
                progress.full_stack()

    def test_table(self):
        report = progress.render(self.data)
        self.assertIn("[Job 9799](tpf-dual-live-768.json)", report)
        self.assertIn("34,112 random-state checks", report)
        if (progress.card.ROOT / "tpf-dual-768-pair.json").exists():
            self.assertIn("9812 → 9811", report)
            self.assertIn("Only the trial paid for both builds", report)
        if (progress.card.ROOT / progress.card.DUAL.quality).exists():
            self.assertIn("1.006081 to 1.019516", report)
            self.assertIn("0.888852 to 0.888847", report)
        if (progress.card.ROOT / "tpf-overlap-768-pair.json").exists():
            self.assertIn("10058 → 10057 | 9.9359 → 9.6669 | +2.78%", report)
            self.assertIn("Other costs changed by +16.10 s", report)
            self.assertIn("2299 → 2259 s (**+1.77%** throughput)", report)
        if (progress.card.ROOT / "tpf-overlap-seed43-768-pair.json").exists():
            self.assertIn("10085 → 10086 | 10.0769 → 9.7971 | +2.86%", report)
            self.assertIn("**+2.82% steady throughput**", report)
            self.assertIn("452.9 → 465.7 valid tokens/s, 24/24 faster blocks", report)
            self.assertIn("**+2.04% including startup** (4643 → 4550 s)", report)
        if (progress.card.ROOT / progress.card.SEED_OVERLAP.quality).exists():
            self.assertIn("mean selection change was +0.000673", report)
            self.assertIn("+0.000178 to +0.000976", report)
            other = report.split("## How sensitive are the concurrent results")[1]
            self.assertEqual(other.count("| 12/12 |"), 9)
            self.assertEqual(other.count("[10057]"), 5)
            self.assertEqual(other.count("[10086]"), 4)
            self.assertIn("−0.000947 | −0.019057", other)
            self.assertIn("+0.001504 | +0.021791", other)
        self.assertIn("1263 → 1034 | +22.15%", report)
        self.assertIn("9052 → 10061 | 5.1198 → 3.8827", report)
        self.assertIn("2728 → 2164 | +26.06%", report)
        self.assertIn("9096 → 10013 | 12.3767 → 9.1491", report)
        self.assertIn("2728 → 2151 | +26.82%", report)
        self.assertIn("10013 | 810,930 | 92.2 → 92.8%", report)
        self.assertIn("92.2 → 91.4%", report)
        self.assertIn("1.24 → 0.74", report)
        self.assertIn("cuEq for both triangle operators", report)
        self.assertIn("10.570 → 9.750 | 7.76% | 24/24", report)
        self.assertIn("4.825 → 4.375 | 9.34% | 40/40", report)
        self.assertIn("9.8734 → 9.7679 | +1.08% | [11/12]", report)
        self.assertIn("9.9343 → 9.7727 | +1.65% | [12/12]", report)
        self.assertIn("| +1.25% | 3 → 6 |", report)
        self.assertIn("11.2% → 10.4% | +143.9 | -38.4", report)
        self.assertIn("8.1% → 6.5% | +106.5 | +55.0", report)
        rows = progress.compare(self.data)
        for crop, pair in rows.items():
            for row in pair:
                self.assertEqual(row["tokens"], progress.WORK[crop])

    def test_source(self):
        path = progress.card.ROOT / "hybrid-attn-prefetch-8-1x8-384"
        if not path.exists():
            self.skipTest("Raw training CSVs are kept only in the original checkout")
        self.assertEqual(
            self.data["controls"], [progress.historical(c) for c in progress.JOBS]
        )

    def test_isolated_call_checks(self):
        original = progress.card.read

        def read(path):
            record = original(path)
            if path.stem == "tpf-trimul-joint-768":
                record["samples_ms"]["joint"][0][-1] = 0
            return record

        with patch.object(progress.card, "read", read), self.assertRaises(ValueError):
            list(progress.isolated())

    def test_seed43_uses_the_independent_schedule(self):
        from scripts.openbind.profiling.test_tpf_tri_seed import fixture

        spec = progress.card.SEED_TRI
        record = fixture()
        blocks = progress.card.read(progress.card.ROOT / "tpf-tri-768-pair-blocks.json")
        blocks.update(jobs=list(spec.jobs), train_seed=43, parent_job=9662)
        files = {
            f"{spec.timing}.json": record,
            f"{spec.timing}-blocks.json": blocks,
            progress.card.ALLOCATIONS: {
                "jobs": [
                    {"job": job, "ranks": 8, "elapsed_s": 2500} for job in spec.jobs
                ]
            },
        }
        with patch.object(progress.card, "read", lambda path: files[path.name]):
            gain, _ = progress.matched(spec, "Repeat")
            self.assertIn("9729 → 9730", gain)
            record["tiles"]["timed_valid_tokens"] = progress.WORK[768]
            with self.assertRaises(ValueError):
                progress.matched(spec, "Repeat")

    def test_combined_repeat(self):
        from scripts.openbind.profiling.test_tpf_dual_seed import fixture

        card = progress.card
        spec = card.SEED_DUAL
        sample = fixture()
        sample["reference_job"] = spec.jobs[0]
        for key, job in zip(spec.roles, spec.jobs, strict=True):
            sample[key]["job"] = job
        baseline = card.read(card.ROOT / f"{card.DUAL.timing}.json")
        blocks = card.read(card.ROOT / f"{card.DUAL.timing}-blocks.json")
        repeat = blocks | dict(jobs=list(spec.jobs), train_seed=43, parent_job=9662)
        files = {
            f"{card.DUAL.timing}.json": baseline,
            f"{card.DUAL.timing}-blocks.json": blocks,
            f"{spec.timing}.json": sample,
            f"{spec.timing}-blocks.json": repeat,
            card.ALLOCATIONS: {
                "jobs": [
                    {"job": j, "ranks": 8, "elapsed_s": n}
                    for j, n in zip(spec.jobs, (2400, 3000), strict=True)
                ]
            },
        }
        with (
            patch.object(card, "read", lambda p: files[p.name]),
            patch("pathlib.Path.exists", return_value=False),
        ):
            gain, _ = progress.matched(spec, "Repeat")
            self.assertIn("9836 → 9837", gain)
            self.assertIn("-20.00%", gain)
            text = "\n".join(progress.repeat_summary())
            self.assertIn("+2.26%", text)
            self.assertIn("24/24", text)
            repeat["jobs"] = list(spec.jobs[::-1])
            with self.assertRaises(ValueError):
                progress.repeat_summary()

    def test_concurrent_pool(self):
        card = progress.card
        spec = card.SEED_OVERLAP
        archived = card.read
        timing = archived(card.ROOT / f"{card.SEED_DUAL.timing}.json")
        timing["original"]["job"] = timing["reference_job"] = spec.jobs[0]
        timing["tiles"]["job"] = spec.jobs[1]
        quality = archived(card.ROOT / card.SEED_DUAL.quality)
        quality.update(reference_job=spec.jobs[0], quality_job=spec.jobs[1] + 1)
        quality["pairs"][0].update(original_job=spec.jobs[0], tiles_job=spec.jobs[1])
        blocks = archived(card.ROOT / f"{card.SEED_DUAL.timing}-blocks.json")
        blocks["jobs"] = list(spec.jobs)
        entries = [
            dict(job=j, ranks=8, elapsed_s=s)
            for j, s in sorted(
                zip(card.OVERLAP.jobs + spec.jobs, (2299, 2259, 3000, 2700))
            )
        ]
        files = {
            f"{spec.timing}.json": timing,
            f"{spec.timing}-blocks.json": blocks,
            spec.quality: quality,
            card.ALLOCATIONS: dict(version=1, jobs=entries),
        }

        def read(path):
            return files[path.name] if path.name in files else archived(path)

        with (
            patch.object(card, "read", read),
            patch("pathlib.Path.exists", return_value=True),
        ):
            self.assertIn("10085 → 10086", progress.matched(spec, "Test")[0])
            lines = "\n".join(progress.concurrent_repeat())
            self.assertIn("5299 → 4959 s", lines)
            self.assertIn("+6.86%", lines)
            self.assertIn("24/24 faster blocks", lines)
            self.assertIn("Seed 43 checkpoint", lines)
            row = quality["pairs"][0]["per_seed"][1]
            with (
                patch.dict(row, delta=row["delta"] + 0.1),
                self.assertRaises(ValueError),
            ):
                progress.concurrent_repeat()
            blocks["jobs"].reverse()
            with self.assertRaises(ValueError):
                progress.concurrent_repeat()

    def test_mismatched_trial(self):
        original = progress.card.read
        for file, key, field in (
            ("zip-wide-12-suffix-gc-reverse", "candidate", "first_batch_cueq_multiply"),
            ("tpf-tri-768-pair", "tiles", "threshold"),
            ("stack-joint-768-pair-blocks", None, "faster_blocks"),
        ):

            def read(path, file=file, key=key, field=field):
                record = original(path)
                if path.stem == file:
                    row = record[key] if key else record
                    if field == "threshold":
                        row = row["preclip"]
                    row[field] -= 1
                return record

            with (
                self.subTest(field),
                patch.object(progress.card, "read", read),
                self.assertRaises(ValueError),
            ):
                progress.render(self.data)

    def test_pins(self):
        for group, key in (
            ("allocations", "job"),
            ("allocations", "elapsed_s"),
            ("controls", "tokens"),
            ("controls", "gpu"),
            ("controls", "total"),
        ):
            bad = copy.deepcopy(self.data)
            bad[group][0][key] += 1
            with self.assertRaises(ValueError):
                progress.compare(bad)
        with self.assertRaises(ValueError):
            progress.compare(self.data | dict(version=1))

    def test_allocation_mismatch(self):
        original = progress.card.read

        def read(path):
            record = original(path)
            if path.name == progress.card.ALLOCATIONS:
                for row in record["jobs"]:
                    if row["job"] == 9569:
                        row["elapsed_s"] += 1
            return record

        with patch.object(progress.card, "read", read), self.assertRaises(ValueError):
            progress.compare(json.loads(json.dumps(self.data)))
