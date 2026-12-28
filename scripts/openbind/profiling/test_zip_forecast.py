"""Offline software timing tests for the staged decoder forecast."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import hopper_queue
from scripts.openbind.profiling import zip_forecast as zf


def marker():
    # Long service bursts periodically exhaust a depth-eight queue.
    timeline, refills = {}, []
    ready = -7000
    origin = 0
    for i in range(180):
        start = max(ready, refills[i - 8]) if i >= 8 else ready
        ready = start + (9800 if i % 30 == 15 else 350)
        acquired = max(origin, ready) + 10
        refills.append(acquired)
        worker = dict(
            create_all_features=[start - origin, ready - origin],
            create_msa_features=[start - origin + 50, ready - origin - 50],
            collate=[ready - origin, ready - origin],
        )
        timeline[str(i + 221)] = dict(
            ranks=[
                dict(
                    rank=r,
                    wait=[0, acquired - origin],
                    arrival=acquired - origin + 900,
                    end=acquired - origin + 990,
                    worker=worker,
                )
                for r in range(8)
            ]
        )
        origin = acquired + 990
    summary = dict(
        depth=8,
        crop=384,
        world_size=8,
        timed_updates=180,
        matched_samples=1600,
        finite=True,
    )
    return dict(summary=summary, timeline=timeline)


def clean():
    return dict(
        baseline_depth_verified=8,
        candidate_depth_verified=12,
        provisional=False,
        shared_graph_loop=True,
        pairs=[
            dict(
                baseline=dict(seconds_per_update=4.6),
                candidate=dict(seconds_per_update=v),
            )
            for v in (4.45, 4.5, 4.51)
        ],
    )


def receipts(n):
    pair = dict(
        ranks=8,
        updates=n,
        matched_batches=8 * n,
        audited_batches_per_arm=8 * n,
        different_batches=0,
        stream={},
    )
    for side in zf.ARMS:
        pair[side] = dict(depth=8, tensors=42)
        candidate = side == "candidate"
        for lo, hi in {(201, 200 + n), (221, 244), (221, 200 + n)}:
            # Distinguish partial, timed, and warmup windows.
            ratio = 1 if not candidate else 0.9 if hi == 244 else 0.95
            values = [(hi - lo + 1) * ratio] * 8
            ns = round(sum(values) * 1e9)
            use = int(candidate)
            pair["stream"].setdefault(f"{lo}_{hi}", {})[side] = dict(
                total=dict(
                    elapsed_ns=ns,
                    cpu_ns=ns,
                    native_ns=use,
                    native_members=use,
                    native_input_bytes=use,
                    native_output_bytes=use,
                    fallback_ns=0,
                ),
                cpu_s_by_rank=values,
                elapsed_s_by_rank=values,
            )
    return pair


class ForecastTest(unittest.TestCase):
    def test_uniform_and_signed(self):
        timeline = marker()["timeline"]
        for depth in zf.DEPTHS:
            for f in (0, 0.1, 0.2):
                self.assertAlmostEqual(
                    zf.replay(timeline, depth, [f] * 8),
                    hopper_queue.simulate(
                        timeline, depth, reference_depth=8, msa_fraction=f
                    ),
                )
                for before in (100, 500):
                    self.assertAlmostEqual(
                        zf.replay(timeline, depth, [f] * 8, before_ms=before),
                        hopper_queue.simulate(
                            timeline,
                            depth,
                            reference_depth=8,
                            msa_fraction=f,
                            before_ms=before,
                        ),
                    )
            for invalid in (True, -1, float("nan"), 901):
                with self.assertRaises(ValueError):
                    zf.replay(timeline, depth, before_ms=invalid)
        self.assertLess(zf.replay(timeline, 8, [-0.1] + [0.1] * 7), 0)
        self.assertAlmostEqual(zf.replay(timeline, 8, [0] + [0.1] * 7), 0)

    def test_auto_and_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in (
                ("graph-loop-prefetch-8-gc", marker()),
                ("graph-loop-prefetch-8-vs-12", clean()),
                ("zip-prefix-parity", receipts(44)),
            ):
                (root / (name + ".json")).write_text(json.dumps(data))
            prefix = zf.load(root)
            self.assertEqual(prefix["cpu_window"], [221, 244])
            self.assertTrue(prefix["extrapolated"])
            self.assertAlmostEqual(prefix["service_reduction"]["elapsed_pooled"], 0.1)
            path = root / "zip-full-parity.json"
            path.write_text(json.dumps(receipts(200)))
            full = zf.load(root)
            self.assertEqual(full["cpu_window"], [221, 400])
            self.assertFalse(full["extrapolated"])
            self.assertAlmostEqual(full["service_reduction"]["elapsed_pooled"], 0.05)
            self.assertEqual(
                [r["rank"] for r in full["worker_service_ms"]], list(range(8))
            )
            for row in full["worker_service_ms"]:
                self.assertAlmostEqual(
                    row["projected"], row["recorded"] - 0.05 * row["msa"]
                )
            for d in ("8", "12"):
                pred = full["depths"][d]
                self.assertNotIn("no_gain_after_244_ms", pred)
                self.assertIn("no_gain_after_244_ms", prefix["depths"][d])
                for point, interval in (
                    ("throughput_pct", "sensitivity_pct"),
                    ("projected_s", "sensitivity_s"),
                    ("saved_ms", "sensitivity_ms"),
                ):
                    lo, hi = pred[interval]
                    self.assertTrue(lo <= pred[point] <= hi)
                self.assertAlmostEqual(
                    pred["throughput_pct"],
                    100 * (pred["clean_median_s"] / pred["projected_s"] - 1),
                )
            bad = receipts(200)
            bad["different_batches"] = 1
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                zf.load(root)
            self.assertEqual(zf.load(root, "prefix"), prefix)

    def test_rejected(self):
        for mutate in (
            lambda p: p["candidate"].update(depth=12),
            lambda p: p["baseline"].update(tensors=43),
            lambda p: p["stream"]["221_244"]["candidate"]["total"].update(native_ns=0),
            lambda p: p["stream"]["221_244"]["candidate"]["total"].update(cpu_ns=4),
            lambda p: p["stream"]["201_244"]["candidate"]["cpu_s_by_rank"].pop(),
        ):
            pair = receipts(44)
            mutate(pair)
            with self.assertRaises(ValueError):
                zf.service(pair, 44)
        with self.assertRaises(ValueError):
            zf.forecast(receipts(44), marker(), clean() | dict(provisional=True), 44)
        trace = marker()
        trace["timeline"]["310"]["ranks"].reverse()
        with self.assertRaises(ValueError):
            zf.forecast(receipts(44), trace, clean(), 44)

    @unittest.skipUnless(
        all(
            (zf.EVIDENCE / name).is_file()
            for name in (
                "zip-wide-prefix-parity.json",
                "zip-prefix-parity.json",
                "graph-loop-prefetch-8-gc.json",
                "graph-loop-prefetch-8-vs-12.json",
            )
        ),
        "Archived CPU capacity comparison unavailable",
    )
    def test_capacity(self):
        result = zf.load(zf.EVIDENCE, "prefix", wide=True)
        self.assertAlmostEqual(result["depths"]["8"]["saved_ms"], 299.445, places=3)
        small, wide = (
            json.loads((zf.EVIDENCE / f"{stem}-prefix-parity.json").read_bytes())
            for stem in ("zip", "zip-wide")
        )
        with self.assertRaises(ValueError):
            zf.check_wide(small, small, 44)
        with self.assertRaises(ValueError):
            zf.check_wide(wide, small, 44)
        wide["stream"]["201_244"]["candidate"]["total"]["native_input_bytes"] += 1
        with self.assertRaises(ValueError):
            zf.check_wide(small, wide, 44)

    @unittest.skipUnless(
        all(
            (zf.EVIDENCE / name).is_file()
            for name in (
                "zip-prefix-parity.json",
                "graph-loop-prefetch-8-gc.json",
                "graph-loop-prefetch-8-vs-12.json",
            )
        ),
        "Archived CPU prefix unavailable",
    )
    def test_archived_prefix(self):
        result = zf.load(zf.EVIDENCE, "prefix")
        self.assertAlmostEqual(result["depth_only"]["model_ms"], 225.327, places=3)
        self.assertAlmostEqual(result["depths"]["8"]["saved_ms"], 168.362, places=3)
        self.assertAlmostEqual(result["depths"]["12"]["saved_ms"], 101.779, places=3)
