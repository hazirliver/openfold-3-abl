"""Synthetic CPU replay receipts, with no loader or archive access."""

import io
import json
import sys
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import zip16_proof as proof


def example():
    receipt = dict(
        job=10001,
        manifest_sha256="1" * 64,
        loader_sha256=rerun.READER_LOADERS[12],
        reader_sha256=rerun.READER_SHA256,
        crop=384,
        train_seed=42,
        turbo_runtime=8399,
        parent_job=8433,
        audit_job=8431,
        workers_per_rank=1,
        nodes=1,
        cpus_per_task=4,
        ranks=16,
        updates=200,
        audited_batches_per_arm=3200,
        matched_batches=3200,
        different_batches=0,
        limits_mib=dict(output=768, compressed=64, disk=512, inflated=1280),
        stream={},
    )
    for side, tick in (("baseline", 1_100_000_001), ("candidate", 1_200_000_003)):
        receipt[side] = dict(
            depth=12,
            tensors=94512,
            max_rank_rss_kib=1111,
            max_worker_rss_kib=2222,
            min_sampled_node_shm_free_bytes=3333,
            elapsed_s_by_rank=[450.0] * 16,
            worker_cpu_s_by_rank=[410.0] * 16,
            median_next_s=1.0,
            p95_next_s=4.2,
            p99_next_s=6.7,
        )
        for window, steps in (("201_400", 200), ("221_244", 24), ("221_400", 180)):
            elapsed = [(tick + i) * steps for i in range(16)]
            cpu = [v - steps * 100 for v in elapsed]
            volumes = []
            for rank in range(16):
                n = steps * (rank + 2) if side == "candidate" else 0
                volumes.append(
                    dict(
                        native_members=n,
                        native_input_bytes=n * 100,
                        native_output_bytes=n * 2000,
                        fallback_members=0,
                        fallback_input_bytes=0,
                        fallback_output_bytes=0,
                    )
                )
            total = {k: sum(v[k] for v in volumes) for k in volumes[0]}
            total.update(
                elapsed_ns=sum(elapsed),
                cpu_ns=sum(cpu),
                native_ns=total["native_members"] * 100,
                fallback_ns=0,
            )
            receipt["stream"].setdefault(window, {})[side] = dict(
                total=total,
                elapsed_s_by_rank=[t / 1e9 for t in elapsed],
                cpu_s_by_rank=[t / 1e9 for t in cpu],
                volume_by_rank=volumes,
            )
    return receipt


class Zip16ProofTest(unittest.TestCase):
    def test_anonymous_cpu_only_including_slower_candidate(self):
        data = example()
        summary = proof.validate(data, job=10001, manifest="1" * 64)
        self.assertEqual(summary["matched_batches"], 3200)
        self.assertEqual(summary["tensors_per_arm"], 94512)
        self.assertEqual(summary["cpu_loader"]["baseline"]["worker_cpu_sum_s"], 6560)
        self.assertEqual(
            summary["worker_windows"]["221_244"]["candidate"]["native_members"],
            24 * sum(range(2, 18)),
        )
        raw = json.dumps(summary, allow_nan=False)
        for private in ("sha256", "job", "by_rank", "forecast", "gpu"):
            self.assertNotIn(private, raw)
        for pins in (dict(job=10002), dict(manifest="2" * 64)):
            with self.assertRaises(ValueError):
                proof.validate(data, **pins)

    def test_scope_and_matching(self):
        for change in (
            dict(job=True),
            dict(manifest_sha256="invalid"),
            dict(loader_sha256=rerun.READER_LOADERS[8]),
            dict(reader_sha256="0" * 64),
            dict(crop=768),
            dict(train_seed=41),
            dict(turbo_runtime=8398),
            dict(parent_job=8051),
            dict(audit_job=8047),
            dict(workers_per_rank=True),
            dict(nodes=2),
            dict(cpus_per_task=2),
            dict(ranks=8),
            dict(updates=44),
            dict(audited_batches_per_arm=1600),
            dict(matched_batches=3199, different_batches=1),
            dict(different_batches=False),
            dict(worker_name="private"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                proof.validate(example() | change)
        data = example()
        data["limits_mib"]["output"] = 256
        with self.assertRaises(ValueError):
            proof.validate(data)

    def test_loader_fields(self):
        for change in (
            dict(depth=8),
            dict(tensors=94511),
            dict(max_worker_rss_kib=None),
            dict(min_sampled_node_shm_free_bytes=-1),
            dict(p99_next_s=float("nan")),
            dict(median_next_s=5.0),
            dict(worker_cpu_s_by_rank=[float("inf")] * 16),
            dict(worker_cpu_s_by_rank=[0.5] * 16),
            dict(elapsed_s_by_rank=[0.1] * 16),
            dict(elapsed_s_by_rank=[400] * 8),
        ):
            data = example()
            data["baseline"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                proof.validate(data)

    def test_window_coverage_and_dispatch(self):
        for field, value in (
            ("fallback_members", 1),
            ("fallback_input_bytes", 1),
            ("fallback_ns", 100),
            ("native_ns", 0),
            ("native_ns", 10**18),
            ("native_output_bytes", 1),
            ("cpu_ns", True),
            ("extra", "private"),
        ):
            data = example()
            arm = data["stream"]["221_244"]["candidate"]
            arm["total"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                proof.validate(data)
        data = example()
        del data["stream"]["221_400"]
        with self.assertRaises(ValueError):
            proof.validate(data)
        data = example()
        arm = data["stream"]["221_400"]["baseline"]
        arm["volume_by_rank"][15]["native_members"] = arm["total"]["native_members"] = 1
        with self.assertRaises(ValueError):
            proof.validate(data)

    def test_tampering_preserving_aggregate_totals(self):
        for field in ("native_members", "native_input_bytes", "native_output_bytes"):
            data = example()
            volumes = data["stream"]["201_400"]["candidate"]["volume_by_rank"]
            # Move volume between ranks, making rank zero's warmup negative.
            transfer = volumes[0][field] // 5
            volumes[0][field] -= transfer
            volumes[15][field] += transfer
            with self.subTest(field=field), self.assertRaises(ValueError):
                proof.validate(data)
        data = example()
        arm = data["stream"]["221_244"]["candidate"]
        arm["volume_by_rank"][0]["native_input_bytes"] += 2**36
        arm["total"]["native_input_bytes"] += 2**36
        with self.assertRaises(ValueError):
            proof.validate(data)

    def test_rank_clocks_and_deltas(self):
        for clock in ("elapsed", "cpu"):
            data = example()
            arm = data["stream"]["201_400"]["candidate"]
            arm["total"][clock + "_ns"] += 1
            with self.assertRaises(ValueError):
                proof.validate(data)
            data = example()
            times = data["stream"]["201_400"]["baseline"][clock + "_s_by_rank"]
            times[0] -= 30
            times[-1] += 30
            with self.assertRaises(ValueError):
                proof.validate(data)
        data = example()
        row = data["stream"]["201_400"]["candidate"]["total"]
        row["native_ns"] = row["elapsed_ns"] // 2
        with self.assertRaises(ValueError):
            proof.validate(data)

    def test_stdin_and_duplicate_keys(self):
        raw = json.dumps(example())
        argv = ["zip16_proof.py", "-", "--job", "10001", "--manifest", "1" * 64]
        out = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", out):
            with patch.object(sys, "stdin", io.StringIO(raw)):
                proof.main()
            self.assertEqual(json.loads(out.getvalue()), proof.validate(example()))
            duplicate = '{"job":10001,' + raw[1:]
            with (
                patch.object(sys, "stdin", io.StringIO(duplicate)),
                self.assertRaises(ValueError),
            ):
                proof.main()


if __name__ == "__main__":
    unittest.main()
