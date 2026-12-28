"""Host checks for the dedicated 8138 SR replay. No CUDA launch or capture."""

import hashlib
import json
import unittest
from importlib.util import find_spec
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import hopper_checks
from scripts.openbind.profiling import tpf_tune_banks as banks
from scripts.openbind.profiling import tpf_tune_sr as sr
from scripts.openbind.profiling import tpf_tune_stats as probe

TPF = find_spec("turbopairformer")


def function(source, name):
    start = source.index(b"void " + name + b"(")
    return source[start : source.index(b"\n}\n", start) + 3]


class StatsTest(unittest.TestCase):
    def test_receipt_requires_stats_variant(self):
        # Use a real 24-trio timing schema without treating the prior
        # experiment's measurements as results for this variant.
        folder = Path(__file__).resolve().parents[3]
        path = folder / "docs/research/profiling/hopper-20261225/sr-banks-768.json"
        row = json.loads(path.read_bytes())
        for name in ("job_id", "manifest_sha256", "experiment", "capture_job"):
            del row[name]
        validate = hopper_checks.sr_bound
        validate([row], 8138, probe.CAPTURE, banks=True)
        with self.assertRaises(ValueError):
            validate([row], 8138, probe.CAPTURE, stats=True)
        mock = json.loads(json.dumps(row).replace("banks", "stats"))
        mock.update(probe.EVIDENCE)
        mock["build"]["source_sha256"]["stats"] = probe.STATS
        validate([mock], 8138, probe.CAPTURE, stats=True)
        for key in probe.EVIDENCE:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate([mock | {key: 0}], 8138, probe.CAPTURE, stats=True)

    def test_stats_addressing(self):
        # The four disjoint waves in 8943 and 9414. Every plane is covered.
        waves = probe.EVIDENCE["leaf_waves"]
        self.assertEqual(waves, [56, 56, 56, 24])
        ends = list(accumulate(waves))
        self.assertEqual(ends, [56, 112, 168, 192])
        # Check first and last leaf per wave, both ends of the head range,
        # every query tile and both statistics. Addresses are in FP32 words.
        words = probe.EVIDENCE["stats_copy_bytes"] // 4
        self.assertEqual(words, 4)
        for end, count in zip(ends, waves, strict=True):
            for leaf in (end - count, end - 1):
                for head in (0, 3):
                    for tile in range(24):
                        parity = tile & 1
                        staged = {}
                        for lane in range(32):
                            slot, vector = divmod(lane, 8)
                            plane = leaf * 4 + slot
                            col = vector * words
                            src = (plane * 4 + head) * 768 + tile * 32 + col
                            dst = (parity * 4 + slot) * 32 + col
                            self.assertEqual((src % words, dst % words), (0, 0))
                            self.assertLessEqual(src + words, 768 * 4 * 768)
                            self.assertLessEqual(dst + words, 2 * 4 * 32)
                            staged.update((dst + i, src + i) for i in range(words))
                        # Scalar indexing in the stock reconstruction loop.
                        base = parity * 128
                        expected = [
                            ((leaf * 4 + slot) * 4 + head) * 768 + tile * 32 + q
                            for slot in range(4)
                            for q in range(32)
                        ]
                        self.assertEqual(staged, dict(enumerate(expected, base)))

    def test_shared_memory_envelope(self):
        # Resident K/V, two Q/dO buffers, score gradients and bias.
        bf16 = 2 * 4 * 64 * 32 + 4 * 4 * 32 * 32 + (4 + 2) * 32 * 72
        masks = 4 * 64
        dynamic = [2 * bf16 + 4 * (masks + 2 * 32 * pitch) for pitch in (65, 68)]
        self.assertEqual(dynamic, [110848, probe.EVIDENCE["dynamic_shared_bytes"]])
        static = 2 * 2 * 4 * 32 * 4
        self.assertEqual(static, probe.EVIDENCE["stats_bytes"])
        blocks = probe.EVIDENCE["min_ctas_per_sm"]
        self.assertEqual(blocks, 2)
        self.assertLessEqual(blocks * (dynamic[1] + static + 1024), 228 * 1024)
        self.assertLessEqual(blocks * 256 * 128, 65536)

    def test_reject_foreign_source(self):
        with self.assertRaises(ValueError):
            probe.transform(banks.ORIGINAL)

    @unittest.skipUnless(TPF, "Installed TPF source unavailable")
    def test_private_leaf_and_dispatch(self):
        package = Path(TPF.origin).parent
        original = (package / sr.SOURCE).read_bytes()
        (wheel,) = (package / "_ext").glob("*dq_dbias_sm90a*.so")
        self.assertEqual(sr.digest(wheel), sr.WHEEL)
        edited = probe.transform(original)
        self.assertEqual(hashlib.sha256(edited).hexdigest(), probe.STATS)
        with self.assertRaises(ValueError):
            probe.transform(banks.transform(original))
        with patch.object(probe, "STATS", sr.STOCK), self.assertRaises(ValueError):
            probe.transform(original)

        leaf = function(edited, probe._VARIANT)
        self.assertIn(probe._DECL + banks.PADDED, leaf)
        self.assertEqual(leaf.count(probe._STAGE), 1)
        stage = leaf.index(probe._STAGE)
        commit = leaf.index(b"sr_cp_async_commit();")
        wait = leaf.index(b"sr_cp_async_wait_all();")
        barrier = leaf.index(b"__syncthreads();", wait)
        self.assertTrue(stage < commit < wait < barrier)
        self.assertIn(b"query_start + kSrQueryTile, parity ^ 1", leaf[barrier:])
        for name in (b"of3_lse", b"of3_delta"):
            self.assertIn(name + b"[parity][slot][query_in_tile]", leaf[barrier:])
        self.assertNotIn(b"[stats]", leaf)

        host = function(edited, b"launch_sr")
        self.assertIn(probe._GUARD, host)
        self.assertIn(probe._WAVE, host)
        self.assertNotIn(b"launch_leaf(", host)
        self.assertNotIn(b"select_sr_leaf_launcher", host)
        self.assertEqual(host.count(b"<<<grid, kThreadsWg, kStatsShared, stream>>>"), 1)
        self.assertIn(probe._VARIANT + b"<32, true, true>\n      <<<", host)
        self.assertIn(b"++stats_waves;", host)
        self.assertIn(b"TORCH_CHECK(stats_waves == 4);", host)
        # Remove the additional specialization and restore the SR launch
        # loop. Everything else must match the stock package byte for byte.
        start = edited.rindex(b"template <", 0, edited.index(leaf))
        rest = edited[: start - 1] + edited[edited.index(leaf) + len(leaf) :]
        self.assertEqual(rest.replace(host, function(original, b"launch_sr")), original)

    def setUp(self):
        self.torch = Mock()
        self.torch.get_rng_state.return_value = b"cpu"
        self.torch.cuda.get_rng_state.return_value = b"device"
        self.torch.equal.side_effect = lambda a, b: a == b
        self.case = dict(step=236, args=[SimpleNamespace(shape=(1, 768, 4, 768, 32))])
        self.folder = Path("synthetic")
        self.original = sr.transform, sr.BOUNDED

    def replay(self, case, folder, profile):
        self.assertIs(sr.transform, probe.transform)
        self.assertEqual(sr.BOUNDED, probe.STATS)
        self.assertIs(case, self.case)
        self.assertEqual(folder, self.folder)
        data = dict(
            build=dict(
                source_sha256=dict(stock=sr.STOCK, bounded=sr.BOUNDED),
                binary_sha256=dict(wheel=sr.WHEEL, stock="a" * 64, bounded="b" * 64),
            ),
            exact_bitwise_parity=sr.LABELS,
            sr_dispatch_verified=sr.ARMS,
        )
        if profile:
            return dict(**data, profile=profile)
        return dict(
            **data,
            timings=dict(
                orders=sr.ORDERS,
                median_ms=dict(bounded=[1, 2, 3]),
                median_paired_speedup=dict(bounded_vs_wheel=[1], bounded_vs_stock=[2]),
            ),
        )

    def test_replay_labels_and_profiles(self):
        with patch.object(sr, "run", self.replay):
            for name in (None, "stock", "stats"):
                data = probe.run(self.torch, self.case, self.folder, name)
                self.assertEqual(data.get("profile"), name)
                self.assertNotIn("bounded", json.dumps(data))
                self.assertEqual(
                    data["sr_dispatch_verified"], ["wheel", "stock", "stats"]
                )
                self.assertEqual(data["build"]["source_sha256"]["stats"], probe.STATS)
                self.assertIs(data["rng_unchanged"], True)
                for key, value in probe.EVIDENCE.items():
                    self.assertEqual(data[key], value)
                if name is None:
                    timing = data["timings"]
                    self.assertEqual(timing["orders"][0], data["sr_dispatch_verified"])
                    self.assertEqual(timing["median_ms"]["stats"], [1, 2, 3])
                    self.assertEqual(
                        timing["median_paired_speedup"],
                        dict(stats_vs_wheel=[1], stats_vs_stock=[2]),
                    )
                else:
                    self.assertNotIn("timings", data)
        self.assertEqual((sr.transform, sr.BOUNDED), self.original)

    def test_reject_wrong_case_and_dispatch(self):
        with patch.object(sr, "run") as replay:
            for case, name in (
                (self.case, "banks"),
                (self.case | {"step": 235}, None),
                (
                    dict(step=236, args=[SimpleNamespace(shape=(1, 384, 4, 384, 32))]),
                    None,
                ),
            ):
                with self.assertRaises(ValueError):
                    probe.run(self.torch, case, self.folder, name)
            replay.assert_not_called()
            with patch.multiple(sr, transform=probe.transform, BOUNDED=probe.STATS):
                valid = self.replay(self.case, self.folder, None)
            for change in (
                dict(sr_dispatch_verified=sr.ARMS[:-1]),
                dict(exact_bitwise_parity=sr.LABELS[:-1]),
                dict(
                    build=dict(source_sha256=dict(stock=sr.STOCK, bounded=banks.BANKS))
                ),
            ):
                replay.return_value = valid | change
                with self.assertRaisesRegex(ValueError, "parity"):
                    probe.run(self.torch, self.case, self.folder)

    def test_rng_and_restore(self):
        for generator in (self.torch, self.torch.cuda):
            with (
                patch.object(generator, "get_rng_state", side_effect=(b"one", b"two")),
                patch.object(sr, "run", self.replay),
                self.assertRaisesRegex(ValueError, "RNG"),
            ):
                probe.run(self.torch, self.case, self.folder)
            self.assertEqual((sr.transform, sr.BOUNDED), self.original)
        with (
            patch.object(sr, "run", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            probe.run(self.torch, self.case, self.folder)
        self.assertEqual((sr.transform, sr.BOUNDED), self.original)


if __name__ == "__main__":
    unittest.main()
