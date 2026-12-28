"""Exercise the private S01 layout with synthetic, relocatable receipts."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import prefetch_report as h1


def synthetic_run(root, depth=4, trace=True, ref=2):
    jobs = [[s, "clean-1", "off"] for s in h1.SIDES] + [
        [s, "S01", "nsys"] for s in h1.SIDES
    ]
    plan = dict(
        case="S01",
        backend="cueq",
        crop=384,
        rank=0,
        first=233,
        last=237,
        stop=244,
        nodes=1,
        per_node=8,
        jobs=jobs,
        changes={h1.SOURCE: [h1.DIGEST[ref], h1.DIGEST[depth]]},
    )
    if ref != 2:
        plan["reference_prefetch"] = ref
    (root / "plan.json").write_text(json.dumps(plan))
    (root / "submission").mkdir()
    ledger = []
    for job, (side, key, mode) in enumerate(jobs, 101):
        ledger.append(f"{side} {key} {job}\n")
        folder = root / side
        attempt = folder / f"cueq-384-{mode}.sample"
        attempt.mkdir(parents=True)
        (folder / "plan").mkdir(exist_ok=True)
        (folder / "plan" / key).write_text(f"/secret/{attempt.name}\n")
        (attempt / "id").write_text(str(job))
        (
            attempt / "verified" if mode == "off" else attempt / "partial-verified"
        ).touch()
        log = "secret metadata\n"
        effective = depth if side == "candidate" else ref
        if effective != 2:
            log += "".join(
                f"{r}: OF3_PREFETCH rank={r} workers=1 "
                f"depth={effective} persistent=False\n"
                for r in range(8)
            )
        log += "".join(f"2026-01-01T00:{mm}:00Z\n" for mm in ["00", "02", "30", "31"])
        (attempt / "job.log").write_text(log)
        if mode == "off":
            run = folder / "runs" / f"compare-cueq-384-{job}"
            run.mkdir(parents=True)
            (attempt / "run").write_text(f"/secret/{run.name}")
            seconds = 8 if side == "baseline" else 6
            summary = dict(
                run=run.name,
                complete=True,
                finite=True,
                start_step=200,
                end_step=400,
                world_size=8,
                distinct_devices=8,
                updates=200,
                timed_updates=180,
                crops=1600,
                diffusion_samples=32,
                matmul_precision="high",
                device="H100",
                precision="bf16-mixed",
                turbo_backend=None,
                torch_version="2.10",
                requested_backends={"use_cueq_triangle_kernels": True},
                provenance=dict(
                    dispatch_observed=True,
                    **dict.fromkeys(
                        ("placement", "runtime", "source", "data", "instrumentation"),
                        "b" * 64,
                    ),
                ),
                input_hashes=dict.fromkeys(
                    (
                        "pdb_id",
                        "tokens",
                        "crop_sha256",
                        "preferred_chain_or_interface",
                        "recycles",
                    ),
                    "a" * 64,
                ),
                all_updates_seconds=200 * seconds,
                warmup_seconds=20 * seconds,
                timed_seconds=180 * seconds,
                seconds_per_update=seconds,
                p50_max_rank_seconds=seconds,
                p95_max_rank_seconds=seconds + 3,
                mean_preclip_grad_norm=1,
                peak_allocated_bytes=99,
            )
            (run / "summary.json").write_text(json.dumps(summary))
        elif trace:
            for rank in range(8):
                out = attempt / f"rank-{rank}"
                out.mkdir()
                with (out / "trainer.jsonl").open("w") as stream:
                    for step in h1.STEPS:
                        for phase, a, b in [
                            ("wait", 1, 2 + rank),
                            ("reduce", 20 + rank, 28),
                            ("reduce", 30, 31),
                            ("reduce", 33, 34),
                            ("_sync_and_average_grads", 18, 35),
                        ]:
                            event = dict(
                                phase=phase,
                                rank=rank,
                                step=step,
                                start=a * 1000000,
                                end=b * 1000000,
                            )
                            print(json.dumps(event), file=stream)
    (root / "submission/ids").write_text("".join(ledger) + "analysis compare 105\n")
    comparison = dict(
        clean=[
            dict(baseline=8, candidate=6, throughput_pct=100 / 3, max_loss_delta=0.01)
        ]
    )
    for side in h1.SIDES:
        comparison[side] = dict(
            wait=1,
            wall_ms=100,
            busy_pct=99,
            nccl_without_other_activity_ms=2,
            mean_power_w=395,
        )
    (root / "comparison.json").write_text(json.dumps(comparison))


class PrefetchReportTest(unittest.TestCase):
    def setup_root(self, **kwargs):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        synthetic_run(root, **kwargs)
        return root

    def test_measures_clean_and_profiled_windows_separately(self):
        root = self.setup_root()
        data = h1.report(root, 4)
        self.assertNotIn("secret", json.dumps(data))
        self.assertAlmostEqual(data["median_throughput_pct"], 100 / 3)
        pair = data["pairs"][0]
        self.assertEqual(pair["baseline"]["srun_seconds"], 1680)
        self.assertEqual(pair["all_updates_saved_seconds"], 400)
        self.assertEqual(pair["p95_saved_seconds"], 2)
        self.assertEqual(pair["max_loss_delta"], 0.01)
        trace = data["diagnostic_233_237"]["baseline"]
        self.assertEqual(trace["rank0_busy_excluding_nccl_alone_pct"], 97)
        self.assertEqual(trace["all_gpu_replay_mean_w_including_startup_export"], 395)
        replay = data["diagnostic_233_237"]["baseline"]["all_rank_host"]
        self.assertEqual(replay["mean_last_wait_ms"], 8)
        self.assertEqual(replay["mean_arrival_spread_ms"], 7)
        self.assertEqual(replay["steps"][0]["last_rank"], 7)

    def test_gap_export(self):
        root = self.setup_root()
        window = dict(
            wall_ms=100,
            gpu_busy_ms=99,
            no_recorded_activity_ms=1,
            nccl_without_other_activity_ms=2,
            host={
                k: dict(
                    calls=1, union_ms=1, without_recorded_gpu_ms=0.5, private="secret"
                )
                for k in h1.PHASES
            },
        )
        trace = dict(
            rank=0,
            coverage=dict(joined_RUNTIME=17, device_records=17),
            dropped_records=0,
            warnings=[],
            windows={str(step): window for step in h1.STEPS},
        )
        for side in h1.SIDES:
            path = root / "traces" / side / "analysis.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(trace))
        gaps = h1.report(root, 4, gaps_only=True)
        self.assertNotIn("secret", json.dumps(gaps))
        self.assertEqual(gaps["candidate"]["job"], 104)
        data = gaps["candidate"]["windows"]["235"]
        self.assertEqual(data["host_rank0_ms"]["wait"], 1.0)
        self.assertEqual(data["median_host_peer_ms"]["wait"], 5.0)
        for invalid in (
            dict(warnings=["lost"]),
            dict(dropped_records=1),
            dict(coverage=dict(joined_RUNTIME=1, device_records=2)),
        ):
            path.write_text(json.dumps({**trace, **invalid}))
            with self.assertRaises(h1.InvalidReport):
                h1.report(root, 4, gaps_only=True)
        window["host"]["wait"]["without_recorded_gpu_ms"] = 2
        path.write_text(json.dumps(trace))
        with self.assertRaises(h1.InvalidReport):
            h1.report(root, 4, gaps_only=True)
        with self.assertRaises(h1.InvalidReport):
            h1.report(root, 4, clean_only=True, gaps_only=True)

    def test_early_and_partial_results(self):
        root = self.setup_root(depth=8, trace=False)
        data = h1.report(root, 8)
        self.assertIsNone(data["diagnostic_233_237"]["baseline"]["all_rank_host"])
        (root / "comparison.json").unlink()
        self.assertTrue(h1.report(root, 8, True)["provisional"])
        with self.assertRaises(ValueError):
            h1.report(root, 4, True)

    def test_verified_patched_references(self):
        for ref, depth in [(4, 8), (8, 12)]:
            with self.subTest(ref=ref, depth=depth):
                root = self.setup_root(ref=ref, depth=depth)
                result = h1.report(root, depth)
                self.assertEqual(result["baseline_depth_verified"], ref)
                self.assertEqual(result["candidate_depth_verified"], depth)
                self.assertNotIn("stock_depth_assumed", result)
                for side in h1.SIDES:
                    log = root / side / "cueq-384-off.sample/job.log"
                    original = log.read_text()
                    log.write_text("missing markers\n")
                    with self.assertRaisesRegex(ValueError, "prefetch markers"):
                        h1.report(root, depth, True)
                    log.write_text(original)

    def test_depth12_requires_qualified_pair(self):
        root = self.setup_root(ref=4, depth=12)
        with self.assertRaisesRegex(ValueError, "reference depth"):
            h1.report(root, 12)
        root = self.setup_root(ref=8, depth=12)
        path = root / "plan.json"
        plan = json.loads(path.read_text())
        plan["changes"][h1.SOURCE][1] = h1.DIGEST[8]
        path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "Expected isolated"):
            h1.report(root, 12, True)

    def test_depth12_clean_cli(self):
        root = self.setup_root(ref=8, depth=12)
        (root / "comparison.json").unlink()
        result = subprocess.run(
            [sys.executable, "-B", h1.__file__, root, "--depth", "12", "--clean-only"],
            capture_output=True,
            check=True,
            text=True,
        )
        self.assertNotIn("secret", result.stdout + result.stderr)
        data = json.loads(result.stdout)
        self.assertTrue(data["provisional"])
        self.assertEqual(data["baseline_depth_verified"], 8)
        self.assertEqual(data["candidate_depth_verified"], 12)

    def test_bad_receipts_fail_closed(self):
        for rel, old, new in [
            ("candidate/cueq-384-off.sample/job.log", "rank=7", "rank=6"),
            ("candidate/cueq-384-nsys.sample/job.log", "depth=4", "depth=8"),
            ("baseline/cueq-384-off.sample/run", "384-101", "384-102"),
            ("candidate/runs/compare-cueq-384-102/summary.json", "a" * 64, "e" * 64),
            ("candidate/runs/compare-cueq-384-102/summary.json", "b" * 64, "f" * 64),
            (
                "candidate/runs/compare-cueq-384-102/summary.json",
                '"all_updates_seconds": 1200',
                '"all_updates_seconds": 1600',
            ),
            (
                "candidate/runs/compare-cueq-384-102/summary.json",
                '"timed_updates": 180',
                '"timed_updates": 179',
            ),
            ("comparison.json", '"baseline": 8', '"baseline": 10'),
            ("submission/ids", "104", "103"),
            (
                "candidate/cueq-384-nsys.sample/rank-4/trainer.jsonl",
                '"rank": 4',
                '"rank": 0',
            ),
            (
                "candidate/cueq-384-nsys.sample/rank-4/trainer.jsonl",
                '"phase": "reduce"',
                '"phase": "other"',
            ),
        ]:
            with self.subTest(path=rel, old=old):
                root = self.setup_root()
                file = root / rel
                original = file.read_text()
                self.assertIn(old, original)
                file.write_text(original.replace(old, new, 1))
                with self.assertRaises(ValueError):
                    h1.report(root, 4)

    def test_cli_errors_hide_private_paths(self):
        root = self.setup_root()
        result = subprocess.run(
            [sys.executable, "-B", h1.__file__, root / "secret"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("secret", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
