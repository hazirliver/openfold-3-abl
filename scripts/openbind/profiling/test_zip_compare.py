"""Six synthetic clean continuations, including archive counters in every worker."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import (
    compare_runs,
    rerun,
    zip_replay,
)
from scripts.openbind.profiling import zip_compare as zc
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write
from scripts.openbind.profiling.test_observations import sample


def telemetry(folder, job, run):
    folder.mkdir(parents=True)
    seconds = int(zc.graph.read(run / "summary.json")["seconds_per_update"])
    for rank in range(8):
        write(
            folder / f"gpu-{rank:05d}.json",
            dict(
                job=str(job),
                rank=rank,
                local=rank,
                node=0,
                device=f"{rank:064x}",
                bounds=[[i + 200, seconds * i + 2] for i in range(201)],
                samples=[
                    dict(
                        sample(t),
                        limit_w=700,
                        gpu=100,
                        temp=55,
                        watts=640,
                        mj=640000 * t,
                    )
                    for t in range(1, seconds * 200 + 6, 4)
                ],
            ),
        )


def receipts(attempt, side):
    (attempt / "zip-stream").mkdir()
    (attempt / "zip-rss").mkdir()
    for rank in range(8):
        write(
            attempt / "zip-rss" / f"{side}-{rank}.json",
            dict(rank=rank, count=200, peak_kib=1024 + rank),
        )
        for n in (20, 44, 200):
            volumes = dict.fromkeys(zip_replay.FIELDS, n if side == "candidate" else 0)
            write(
                attempt / "zip-stream" / f"{side}-{rank}-{n}.json",
                dict(rank=rank, count=n, elapsed_ns=100 * n, cpu_ns=90 * n, **volumes),
            )


class ZipCompareTest(unittest.TestCase):
    depth = 8
    other = 12
    proof_path = zc.PROOF
    experiment = "zip-stream"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = root = Path(cls.tmp.name)
        # Use a synthetic proof in a temporary directory.
        # All other sources come from the same pinned files as a real rehearsal.
        proof = root / "test-proof"
        proof.mkdir()
        cls.expected = {
            k: dict.fromkeys(zc.VOLUME, 8 * n)
            for k, n in (("201_400", 200), ("221_400", 180), ("221_244", 24))
        }
        data = dict(
            job=9308,
            manifest_sha256=zc.CPU_MANIFEST,
            updates=200,
            ranks=8,
            matched_batches=1600,
            audited_batches_per_arm=1600,
            different_batches=0,
            baseline=dict(depth=cls.depth, tensors=100),
            candidate=dict(depth=cls.depth, tensors=100),
            stream={
                k: {"candidate": {"total": totals}}
                for k, totals in cls.expected.items()
            },
        )
        wide = cls.depth == 12
        if wide:
            data.update(job=12345, manifest_sha256="a" * 64, limits_mib=zc.WIDE_LIMITS)
            cls.enterClassContext(patch.object(zc, "WIDE_JOB", data["job"]))
            cls.enterClassContext(
                patch.object(zc, "WIDE_MANIFEST", data["manifest_sha256"])
            )
        proof_file = proof / cls.proof_path
        proof_file.parent.mkdir(parents=True)
        write(proof_file, data)
        cls.enterClassContext(
            patch.object(zc, "WIDE_SHA" if wide else "CPU_SHA", rerun.sha(proof_file))
        )
        # Substitute just the CPU document during staging.
        original_proof = zc.proof
        original_copy = rerun.copyfile

        def read_proof(src, experiment):
            return original_proof(proof if src == rerun.ROOT else src, experiment)

        def copyfile(src, dst):
            return original_copy(
                proof_file if src == rerun.ROOT / cls.proof_path else src, dst
            )

        with (
            patch.object(zc, "proof", read_proof),
            patch.object(rerun, "copyfile", copyfile),
        ):
            cls.plan = rerun.prepare(
                root,
                "S01",
                rerun.BASE,
                3,
                zip_stream=not wide,
                zip_wide_12=wide,
                turbo_runtime=8399,
            )
        cls.plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", cls.plan)
        ledger = []
        cls.attempts = {}
        for i, (side, key, _) in enumerate(cls.plan["jobs"], 1):
            ledger.append(f"{side} {key} {i}\n")
            attempt, run = fixture(root / side, key, str(i), cls.depth)
            receipts(attempt, side)
            telemetry(root / "observations" / f"{side}-{key}", i, run)
            cls.attempts[i] = attempt
        (root / "submission").mkdir()
        (root / "submission/ids").write_text("".join(ledger) + "analysis compare 7\n")

    def test_pairs(self):
        self.assertEqual(self.plan["experiment"], self.experiment)
        pairs = compare_runs.clean_results(self.root, self.plan)
        self.assertEqual(len(pairs), 3)
        for pair in pairs:
            self.assertEqual(zc.counts(pair["stream"]), self.expected)
            self.assertEqual(pair["worker_peak_kib"]["candidate"][-1], 1031)
            self.assertEqual(pair["throughput_pct"], 0)
            for hardware in pair["hardware"].values():
                self.assertEqual(hardware["limit_w"], 700)
                self.assertEqual(hardware["timed"]["watts"], 640)
                self.assertEqual(hardware["intervals_90pct"], hardware["intervals"])
                self.assertEqual(hardware["samples"], hardware["full_and_90pct"])
                self.assertEqual(hardware["max_rank_update_w"], 640)
        compare_runs.main(self.root)
        report = json.loads((self.root / "comparison.json").read_bytes())
        self.assertTrue(report["zip_stream"])
        text = (self.root / "comparison.md").read_text()
        self.assertNotIn("Depth 8 vs 12", text)
        self.assertIn(f"depth {self.depth}", text)
        if self.depth == 12:
            self.assertEqual(report["experiment"], self.experiment)
            self.assertEqual(report["zip_parity_sha256"], zc.WIDE_SHA)
        else:
            self.assertNotIn("experiment", report)
            self.assertNotIn("zip_parity_sha256", report)

    def test_worker_gate(self):
        for job in (1, 2):
            d = self.attempts[job]
            marker = d / "verified"
            marker.unlink()
            try:
                zc.check_attempt(Path((d / "run").read_text()), d, "clean-1")
            finally:
                marker.touch()
        with (
            replaced(
                self.attempts[2] / "zip-stream/candidate-6-200.json",
                '"native_members": 200',
                '"native_members": 0',
            ),
            self.assertRaises(ValueError),
        ):
            zc.check_attempt(
                Path((self.attempts[2] / "run").read_text()),
                self.attempts[2],
                "clean-1",
            )

    def test_dispatch_gate(self):
        attempt = self.attempts[2]
        run = Path((attempt / "run").read_text())
        for path, before, after in (
            (attempt / "job.log", f"depth={self.depth}", f"depth={self.other}"),
            (attempt / "config", "400", "244"),
            (
                run / "dispatch.json",
                f'"{zc.graph.GRAPH}": 20',
                f'"{zc.graph.GRAPH}": 19',
            ),
            (
                run / "dispatch.json",
                f'"{zc.graph.CLIP}": 1',
                f'"{zc.graph.CLIP}": true',
            ),
            (run / "dispatch.json", "376", "375"),
            (run / "dispatch.json", "328", "327"),
        ):
            with (
                self.subTest(before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                zc.check_attempt(run, attempt, "clean-1")

    def test_early_per_rank_gate(self):
        attempt = self.attempts[2]
        run = Path((attempt / "run").read_text())
        folder = attempt / "zip-stream"
        a = folder / "candidate-0-44.json"
        b = folder / "candidate-1-44.json"
        for field, value in (
            ("cpu_ns", 1000),
            ("elapsed_ns", 2001),
            ("native_ns", 20),
            ("fallback_ns", 19),
            ("rank", False),
            ("extra", 0),
        ):
            with self.subTest(field):
                original = a.read_text()
                try:
                    write(a, dict(json.loads(original), **{field: value}))
                    with self.assertRaises(ValueError):
                        zc.check_attempt(run, attempt, "clean-1")
                finally:
                    a.write_text(original)
        # Totals still match the CPU evidence, but one rank had no dispatch.
        original = [p.read_text() for p in (a, b)]
        try:
            for path, value in ((a, 20), (b, 68)):
                row = zc.graph.read(path)
                row.update(
                    {k: value for k in zip_replay.FIELDS if k.startswith("native")}
                )
                write(path, row)
            with self.assertRaisesRegex(ValueError, "Missing native"):
                zc.check_attempt(run, attempt, "clean-1")
        finally:
            for path, content in zip((a, b), original, strict=True):
                path.write_text(content)
        with replaced(a, '"cpu_ns": 3960, ', ""), self.assertRaises(ValueError):
            zc.check_attempt(run, attempt, "clean-1")
        extra = folder / "extra"
        extra.touch()
        try:
            with self.assertRaises(ValueError):
                zc.check_attempt(run, attempt, "clean-1")
        finally:
            extra.unlink()
        saved = a.rename(attempt / "saved")
        try:
            a.symlink_to(saved)
            with self.assertRaises(ValueError):
                zc.check_attempt(run, attempt, "clean-1")
        finally:
            saved.replace(a)

    def test_identity(self):
        for change in (
            dict(zip_stream=False),
            dict(observe=0),
            dict(crop=768),
            dict(train_seed=43),
            dict(shared_prefetch=8),
            dict(profiles=[]),
            dict(experiment="prefetch-12"),
            dict(zip_parity_sha256="0" * 64),
            dict(changes={"file": []}),
        ):
            with self.subTest(change), self.assertRaises(ValueError):
                zc.validate_plan(self.plan | change)
        with self.assertRaises(ValueError):
            zc.graph.validate_plan(self.plan)
        with self.assertRaises(ValueError):
            zc.proof(self.root, self.experiment)

    def test_corrupt_evidence(self):
        for path, before, after in (
            (
                self.attempts[6] / "zip-stream/candidate-7-44.json",
                '"native_members": 44',
                '"native_members": 45',
            ),
            (self.attempts[4] / "zip-rss/baseline-6.json", '"rank": 6', '"rank": 7'),
            (
                self.root / "candidate/src" / self.proof_path,
                '"updates": 200',
                '"updates": 199',
            ),
            (
                self.attempts[5] / "job.log",
                f"depth={self.depth}",
                f"depth={self.other}",
            ),
            (
                self.root / "observations/baseline-clean-1/gpu-00001.json",
                '"job": "1"',
                '"job": "6"',
            ),
            (
                self.root / "observations/candidate-clean-3/gpu-00000.json",
                '"limit_w": 700',
                '"limit_w": 600',
            ),
        ):
            with (
                self.subTest(path.name),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                zc.validate(self.root, self.plan)


class WideZipCompareTest(ZipCompareTest):
    """Repeat all dispatch, telemetry and archive checks at fixed depth 12."""

    depth = 12
    other = 8
    proof_path = zc.WIDE_PROOF
    experiment = "zip-wide-12"

    def test_unqualified_and_conflicting(self):
        for pin, invalid in (
            ("WIDE_JOB", 0),
            ("WIDE_SHA", "unqualified"),
            ("WIDE_MANIFEST", "unqualified"),
        ):
            with self.subTest(pin), patch.object(zc, pin, invalid):
                with self.assertRaisesRegex(ValueError, "Unqualified"):
                    zc.validate_plan(self.plan)
                with self.assertRaisesRegex(ValueError, "Unqualified"):
                    rerun.prepare(
                        self.root,
                        "S01",
                        rerun.BASE,
                        3,
                        turbo_runtime=8399,
                        zip_wide_12=True,
                    )
        with self.assertRaisesRegex(ValueError, "Choose one"):
            rerun.prepare(
                self.root,
                "S01",
                rerun.BASE,
                3,
                turbo_runtime=8399,
                zip_stream=True,
                zip_wide_12=True,
            )
        for extra in (
            ["--zip-stream"],
            ["--shared-graph-loop"],
            ["--shared-prefetch", "8"],
        ):
            argv = ["rerun.py", "S01", "--pairs", "3", "--zip-wide-12", *extra]
            with (
                self.subTest(extra),
                patch.object(sys, "argv", argv),
                patch.object(sys, "stderr", io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                rerun.main()
            self.assertEqual(error.exception.code, 2)

    def test_wrong_proof_even_if_digest_matches(self):
        src = self.root / "test-proof"
        path = src / self.proof_path
        for before, after in (
            ('"depth": 12', '"depth": 8'),
            ('"limits_mib":', '"unknown_budget":'),
            ('"output": 768', '"output": 256'),
            ('"inflated": 1280', '"inflated": 512'),
            ('"compressed": 64', '"compressed": 65'),
            ('"disk": 512', '"disk": 513'),
            ('"job": 12345', '"job": 9308'),
            (zc.WIDE_MANIFEST, "b" * 64),
            ('"matched_batches": 1600', '"matched_batches": 352'),
            ('"different_batches": 0', '"different_batches": 1'),
        ):
            with (
                self.subTest(before),
                replaced(path, before, after),
                patch.object(zc, "WIDE_SHA", rerun.sha(path)),
                self.assertRaises(ValueError),
            ):
                zc.proof(src, self.experiment)

    def test_mixed_modes(self):
        for side in ("baseline", "candidate"):
            manifests = self.plan["manifests"] | {
                f"{side}/core": zc.graph.CORE["baseline"]
            }
            with self.subTest(side), self.assertRaises(ValueError):
                zc.validate_plan(self.plan | dict(manifests=manifests))
        for change in (
            dict(experiment="zip-stream"),
            dict(zip_parity_sha256=zc.CPU_SHA),
        ):
            with self.subTest(change), self.assertRaises(ValueError):
                zc.validate_plan(self.plan | change)
        stripped = dict(self.plan)
        del stripped["zip_stream"]
        del stripped["shared_graph_loop"]
        with self.assertRaises(ValueError):
            compare_runs.clean_results(self.root, stripped)

    def test_worker_and_budget_pins(self):
        for job in (1, 2):
            attempt = self.attempts[job]
            src = attempt.parent / "src/scripts/openbind/profiling"
            run = Path((attempt / "run").read_text())
            for name, before, after in (
                ("archive_cost.py", "OUTPUT_LIMIT = 768", "OUTPUT_LIMIT = 256"),
                ("zip_worker.py", "prefetch_factor == 12", "prefetch_factor == 8"),
                ("zip_worker.py", '"zip-wide-12"', '"zip-stream"'),
            ):
                with (
                    self.subTest(job=job, before=before),
                    replaced(src / name, before, after),
                ):
                    with self.assertRaisesRegex(ValueError, "Unexpected ZIP helper"):
                        zc.check_attempt(run, attempt, "clean-1")
                    with self.assertRaises(ValueError):
                        zc.validate(self.root, self.plan)
