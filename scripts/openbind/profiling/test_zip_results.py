"""Synthetic GPU evidence and both real, pinned CPU traffic profiles."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, zip_compare, zip_results
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write
from scripts.openbind.profiling.test_zip_compare import receipts, telemetry


def counters(attempt, side, proof):
    receipts(attempt, side)
    timed = proof["221_400"]
    for rank in range(8):
        for n in (20, 44, 200):
            path = attempt / "zip-stream" / f"{side}-{rank}-{n}.json"
            row = json.loads(path.read_bytes())
            # The archive clock is summed independently of training wall time.
            row.update(
                elapsed_ns=n * (10**9 if side == "candidate" else 2 * 10**9),
                cpu_ns=n * (9 * 10**8 if side == "candidate" else 15 * 10**8),
            )
            if side == "candidate":
                for k in zip_compare.VOLUME:
                    total = proof["201_400"][k]
                    if n < 200:
                        total -= timed[k]
                    if n == 44:
                        total += proof["221_244"][k]
                    row[k] = total // 8 + int(rank < total % 8)
                if not row["fallback_members"]:
                    row["fallback_ns"] = 0
            write(path, row)


def campaign(root, depth):
    root.mkdir()
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        3,
        zip_stream=depth == 8,
        zip_wide_12=depth == 12,
        turbo_runtime=8399,
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    write(root / "plan.json", plan)
    proof = zip_compare.proof(root / "candidate/src", plan["experiment"])
    ledger = []
    for job, (side, key, _) in enumerate(plan["jobs"], 1):
        ledger.append(f"{side} {key} {job}\n")
        folder, run = fixture(root / side, key, str(job), depth)
        audit = json.loads((folder / "audit.json").read_bytes())
        audit["audit"] = "audit-8047"
        write(folder / "audit.json", audit)
        counters(folder, side, proof)
        # Gains +25%, -16.7%, +20%. The ratio of arm medians would be 1.
        seconds = (5, 4, 6, 5, 6, 5)[job - 1]
        for path in (run / "metrics").glob("*.jsonl"):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows[1:-2]:
                row.update(seconds=seconds, peak_reserved_bytes=200)
            rows[-2]["timed_seconds"] = seconds * 180
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        write(run / "summary.json", compare_runs.load_run(run)[0])
        telemetry(root / "observations" / f"{side}-{key}", job, run)
    (root / "submission").mkdir()
    (root / "submission/ids").write_text("".join(ledger) + "analysis compare 7\n")
    compare_runs.main(root)
    return root


class ZipResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.roots = {n: campaign(Path(tmp.name) / f"private-{n}", n) for n in (8, 12)}

    def stdin(self, depth):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", str(depth)],
            cwd=self.roots[depth],
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(zip_results.__file__).read_text(),
            text=True,
            capture_output=True,
        )

    def test_both_archived_formats(self):
        for depth in (8, 12):
            with self.subTest(depth=depth):
                result = self.stdin(depth)
                self.assertEqual(result.returncode, 0, result.stderr)
                for marker in (
                    "private",
                    "sha256",
                    "example",
                    "rank-00000",
                    str(self.roots[depth]),
                ):
                    self.assertNotIn(marker, result.stdout)
                out = json.loads(result.stdout)
                self.assertEqual(out["cpu_job"], 9308 if depth == 8 else 9330)
                self.assertEqual(out["analysis_job"], 7)
                self.assertEqual(out["faster_pairs"], 2)
                self.assertEqual(out["pairs"][1]["candidate"]["job"], 3)
                self.assertEqual(out["pairs"][1]["baseline"]["job"], 4)
                self.assertEqual(
                    [p["candidate_first"] for p in out["pairs"]], [0, 1, 0]
                )
                stats = out["variation"]["paired"]
                self.assertAlmostEqual(stats["throughput_pct"]["median"], 20)
                self.assertAlmostEqual(stats["throughput_pct"]["min"], -100 / 6)
                self.assertEqual(stats["all_updates_saved_s"]["median"], 200)
                self.assertEqual(stats["p95_saved_s"]["median"], 1)
                self.assertEqual(stats["archive_elapsed_saved_pct"]["median"], 50)
                self.assertAlmostEqual(stats["archive_cpu_saved_pct"]["median"], 40)
                first = out["pairs"][0]
                self.assertEqual(first["faster_workers"], 8)
                self.assertEqual(
                    first["archive_elapsed_saved_s_per_worker"]["min"], 180
                )
                candidate = first["candidate"]
                self.assertEqual(candidate["worker_peak_kib"], 1031)
                self.assertEqual(candidate["tokens_s"], 602)
                self.assertEqual(candidate["archive_elapsed_s"], 1440)
                self.assertEqual(candidate["archive_elapsed_s_per_worker"]["max"], 180)
                self.assertEqual(candidate["power"]["full_and_90pct"], 1440)
                self.assertEqual(candidate["power"]["intervals_90pct"], 1432)
                self.assertEqual(candidate["power"]["max_rank_update_w"], 640)
                self.assertEqual(candidate["telemetry"]["j_update"], 640 * 8 * 4)
                traffic = out["candidate_traffic_per_run"]["221_400"]
                self.assertEqual(
                    traffic["native_members"], 12941 if depth == 8 else 14093
                )
                self.assertEqual(traffic["fallback_members"], 1152 if depth == 8 else 0)

    def test_changed_saved_report_is_redacted(self):
        with replaced(
            self.roots[8] / "comparison.json", '"clean":', '"private": 1, "clean":'
        ):
            result = self.stdin(8)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("ZIP verification failed", result.stderr)
        self.assertNotIn("private", result.stderr)

    def test_wrong_depth_or_missing_pair(self):
        for depth in (12, 9, 8.0):
            with self.assertRaises(ValueError):
                zip_results.extract(self.roots[8], depth)
        with (
            replaced(self.roots[8] / "submission/ids", "candidate clean-3 6\n", ""),
            self.assertRaises(ValueError),
        ):
            zip_results.extract(self.roots[8], 8)

    def test_damaged_readings(self):
        root = self.roots[12]
        for path, before, after in (
            (
                root / "comparison.json",
                '"intervals_90pct": 1792',
                '"intervals_90pct": 0',
            ),
            (
                root / "candidate/cueq-384-off.job2/zip-stream/candidate-0-200.json",
                '"native_members": 1936',
                '"native_members": 1937',
            ),
            # An interior boundary shift preserves the timed duration and energy.
            (
                root / "observations/baseline-clean-1/gpu-00003.json",
                "[221, 107]",
                "[221, 108]",
            ),
        ):
            with (
                self.subTest(path=path),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                zip_results.extract(root, 12)

    def test_bool_is_not_a_count(self):
        self.assertFalse(zip_results.matches({"count": True}, {"count": 1}))
        self.assertFalse(zip_results.matches([1, 2], [1, 2, 3]))
        self.assertTrue(zip_results.matches(1.0, 1.0 + 1e-14))
