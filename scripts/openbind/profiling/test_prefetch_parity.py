"""Local CPU checks for the prefetch replay digest and aggregation."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import prefetch_parity as parity
from scripts.openbind.profiling import prefetch_report, rerun


class ParityTest(unittest.TestCase):
    def test_isolated_decoder_limits(self):
        from scripts.openbind.profiling import archive_cost as cost

        normal = parity.stream_limits("zip-prefix", cost)
        self.assertEqual(
            normal, dict(output=256, compressed=64, disk=512, inflated=512)
        )
        with self.assertRaises(ValueError):
            parity.stream_limits("zip-wide-prefix", cost)
        for mode in ("zip-wide-prefix", "zip-wide-full", "zip-wide-12-full"):
            result = subprocess.run(
                ["bash", str(rerun.HERE / "input_probe.sh"), "dry", mode, "worker-1"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(str(normal | dict(output=768, inflated=1280)), result.stdout)
            depth = 12 if mode == "zip-wide-12-full" else 8
            self.assertIn(
                f"shared_prefetch {depth} {rerun.READER_LOADERS[depth]}", result.stdout
            )
            plan = dict(experiment="msa-readinto", shared_prefetch=depth)
            parity.check_profile_plan(plan, mode)
            with self.assertRaisesRegex(ValueError, f"depth-{depth}"):
                parity.check_profile_plan(plan | dict(shared_prefetch=20 - depth), mode)
        with (
            patch.object(cost, "COMPRESSED_LIMIT", 65 * cost.MIB),
            self.assertRaises(ValueError),
        ):
            parity.stream_limits("zip-full", cost)
        self.assertEqual(parity.stream_limits("zip-full", cost), normal)

    def test_archive_profile(self):
        result = subprocess.run(
            [
                "bash",
                str(rerun.HERE / "input_probe.sh"),
                "dry",
                "archive-cost",
                "worker-0",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("shared_prefetch 8 " + prefetch_report.DIGEST[8], result.stdout)
        self.assertIn(rerun.READER_SHA256, result.stdout)
        with patch.dict(sys.modules, archive_cost=SimpleNamespace(probe="archive")):
            self.assertEqual(parity.profiler("archive").probe, "archive")
        with self.assertRaisesRegex(ValueError, "Unknown worker diagnostic"):
            parity.profiler("other")

    def test_cost_probe(self):
        result = subprocess.run(
            [
                "bash",
                str(rerun.HERE / "input_probe.sh"),
                "dry",
                "worker-cost",
                "worker-0",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("shared_prefetch 8 " + prefetch_report.DIGEST[8], result.stdout)
        self.assertIn(rerun.READER_SHA256, result.stdout)
        plan = dict(experiment="msa-readinto", shared_prefetch=8)
        parity.check_profile_plan(plan)
        for wrong in (dict(shared_prefetch=12), dict(experiment="pack-perms")):
            with self.assertRaises(ValueError):
                parity.check_profile_plan(plan | wrong)

    def test_require_prefix_before_reporting_costs(self):
        worker = SimpleNamespace(summarize=lambda folder: folder.name)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, worker_cost=worker),
        ):
            path = Path(tmp)
            for rank in range(8):
                (path / f"prefix-{rank}").write_text("44")
            summary = parity.profile_summary(path)
            self.assertEqual(summary["audited_batches"], 352)
            self.assertEqual(summary["profile"], "cost")
            self.assertEqual((summary["first"], summary["last"]), (221, 244))
            (path / "prefix-7").write_text("43")
            with self.assertRaisesRegex(ValueError, "Incomplete audited prefix"):
                parity.profile_summary(path)

    def test_shared_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for exp in ("pack-perms", "msa-readinto", "pack-readinto"):
                plan = dict(
                    case="suite", experiment=exp, shared_prefetch=8, turbo_runtime=8399
                )
                (path / "plan.json").write_text(json.dumps(plan))
                with patch.dict("os.environ", RUNTIME="8399"):
                    self.assertEqual(parity.select_depth(path), 8)
                with (
                    patch.dict("os.environ", RUNTIME="8017"),
                    self.assertRaises(ValueError),
                ):
                    parity.select_depth(path)
                plan["shared_prefetch"] = 4
                (path / "plan.json").write_text(json.dumps(plan))
                with self.assertRaises(ValueError):
                    parity.select_depth(path)
                plan["shared_prefetch"] = 12
                (path / "plan.json").write_text(json.dumps(plan))
                with patch.dict("os.environ", RUNTIME="8399"):
                    if exp == "msa-readinto":
                        self.assertEqual(parity.select_depth(path), 12)
                    else:
                        with self.assertRaises(ValueError):
                            parity.select_depth(path)

    def test_reader_probe_12(self):
        command = ["bash", str(rerun.HERE / "input_probe.sh"), "dry"]
        with patch.dict("os.environ", RUNTIME="8399"):
            result = subprocess.run(
                [*command, "msa-readinto-12", "worker-0"],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn("shared_prefetch 12 " + prefetch_report.DIGEST[12], result.stdout)
        self.assertIn("msa-readinto {", result.stdout)
        self.assertIn(rerun.READER_SHA256, result.stdout)
        rejected = subprocess.run(
            [*command, "pack-perms-12", "worker-0"], capture_output=True
        )
        self.assertEqual(rejected.returncode, 2)

    def test_select_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for exp, case, depth in [
                ("prefetch-4", "S01", 4),
                ("prefetch-8", "S01", 8),
                ("prefetch-12", "S01", 12),
                ("msa-parallel", "S01", 2),
                ("prefetch-8", "suite", None),
                ("prefetch-12", "suite", None),
                ("packed-qkv", "S01", None),
            ]:
                (path / "plan.json").write_text(
                    json.dumps(dict(experiment=exp, case=case))
                )
                if depth:
                    self.assertEqual(parity.select_depth(path), depth)
                else:
                    with self.assertRaises(ValueError):
                        parity.select_depth(path)

    def test_patched_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for ref, depth in [(4, 8), (8, 12), (4, 12), (8, 8)]:
                plan = dict(
                    experiment=f"prefetch-{depth}",
                    case="S01",
                    reference_prefetch=ref,
                )
                (path / "plan.json").write_text(json.dumps(plan))
                if (ref, depth) in [(4, 8), (8, 12)]:
                    self.assertEqual(parity.select_depth(path), depth)
                else:
                    with self.assertRaisesRegex(ValueError, "reference depth"):
                        parity.select_depth(path)

    def test_digest(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires torch")
        tensor = torch.arange(6).reshape(2, 3).T
        batch = dict(
            ids=["sample"],
            nested=[{1: tensor}],
            other=torch.tensor(0.5, dtype=torch.bfloat16),
            empty=torch.empty(0),
        )
        original, count = parity.fingerprint(batch)
        self.assertEqual(count, 3)
        copy = dict(reversed(list(batch.items())))
        copy["nested"] = [{1: tensor.contiguous()}]
        self.assertEqual(parity.fingerprint(copy)[0], original)
        for value in (tensor + 1, tensor.float(), tensor.reshape(-1)):
            copy["nested"] = [{1: value}]
            self.assertNotEqual(parity.fingerprint(copy)[0], original)
        with self.assertRaises(ValueError):
            parity.fingerprint(dict(unsupported=object()))

        def maps(a, b):
            return parity.permutation_receipt(
                dict(ref_space_uid_to_perm=[{5: a, 6: b}])
            )

        left, right = tensor[:1], tensor[1:]
        packed, separate = maps(left, right), maps(left.clone(), right.clone())
        self.assertEqual(packed[0], separate[0])
        self.assertEqual(packed[1:], (2, 1))
        self.assertEqual(separate[1:], (2, 2))

    def test_archive_prefix_uses_both_snapshots(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(parity.DEPTHS, baseline=8, candidate=8),
            patch.dict(
                sys.modules, archive_cost=SimpleNamespace(summarize=lambda _: {})
            ),
        ):
            folder = Path(tmp)
            for rank in range(8):
                (folder / f"prefix-{rank}").write_text("44")
                for side in parity.DEPTHS:
                    row = dict(
                        rank=rank,
                        depth=8,
                        audit="a" * 64,
                        generator="b" * 64,
                        draws=[["c" * 64, 3] for _ in range(44)],
                        rank_peak_kib=100,
                        worker_peak_kib=200,
                        min_shm_free_bytes=5000,
                        elapsed_s=55.0,
                        waits_s=[0.1] * 44,
                        worker_cpu_s=45.0,
                    )
                    file = folder / f"{side}-{rank}.json"
                    file.write_text(json.dumps(row))
            result = parity.profile_summary(folder, "archive")["prefix_parity"]
            self.assertEqual(result["matched_batches"], 352)
            self.assertEqual(result["updates"], 44)
            with self.assertRaises(ValueError):
                parity.compare(folder)  # A prefix cannot prove full-epoch parity.
            for key, bad in [
                ("generator", "d" * 64),
                ("draws", row["draws"][1:]),
                ("draws", [["e" * 64, 3], *row["draws"][1:]]),
                ("waits_s", row["waits_s"][:-1]),
            ]:
                file.write_text(json.dumps(row | {key: bad}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    parity.profile_summary(folder, "archive")

    def test_rank_accounting(self):
        for baseline, candidate in [(2, 4), (2, 12), (8, 12), (8, 8), (12, 12)]:
            with (
                self.subTest(baseline=baseline, candidate=candidate),
                patch.dict(parity.DEPTHS, baseline=baseline, candidate=candidate),
            ):
                self._check_rank_accounting()

    def _check_rank_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for side, depth in parity.DEPTHS.items():
                for rank in range(parity.RANKS):
                    record = dict(
                        rank=rank,
                        depth=depth,
                        draws=[["a" * 64, 3] for _ in range(200)],
                        audit="b" * 64,
                        generator="c" * 64,
                        rank_peak_kib=100 + rank,
                        worker_peak_kib=200 + rank,
                        min_shm_free_bytes=500 - rank,
                        waits_s=[10.0] + [1.0] * 199,
                        elapsed_s=210.0 + rank,
                        worker_cpu_s=200.0,
                    )
                    file = path / f"{side}-{rank}.json"
                    record["permutations"] = [
                        ["d" * 64, 3, 3 if side == "baseline" else 1]
                        for _ in range(200)
                    ]
                    file.write_text(json.dumps(record))
            report = parity.compare(path)
            self.assertEqual(report["matched_batches"], 1600)
            for side, depth in parity.DEPTHS.items():
                self.assertEqual(report[side]["depth"], depth)
            self.assertEqual(report["baseline"]["tensors"], 4800)
            self.assertEqual(report["candidate"]["max_rank_rss_kib"], 107)
            self.assertEqual(report["candidate"]["elapsed_s_by_rank"][-1], 217.0)
            self.assertEqual(report["baseline"]["p95_next_s"], 1.0)
            self.assertNotIn("a" * 64, json.dumps(report))
            if parity.DEPTHS["baseline"] == parity.DEPTHS["candidate"]:
                packed = parity.compare(path, packing=True)
                self.assertEqual(packed["candidate"]["permutation_storages"], 1600)
                self.assertEqual(packed["baseline"]["multi_storage_batches"], 1600)
                record["permutations"][77][0] = "a" * 64
                file.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "Permutation keys"):
                    parity.compare(path, packing=True)
                record["permutations"][77][0] = "d" * 64
            record["draws"][117][0] = "e" * 64
            file.write_text(json.dumps(record))
            self.assertEqual(parity.compare(path)["different_batches"], 1)
            for k, bad in [
                ("rank", 0),
                ("depth", 2),
                ("draws", record["draws"][:-1]),
                ("generator", "f" * 64),
            ]:
                with self.subTest(k=k):
                    file.write_text(json.dumps({**record, k: bad}))
                    with self.assertRaises(ValueError):
                        parity.compare(path)


if __name__ == "__main__":
    unittest.main()
