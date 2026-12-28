"""Synthetic validation of scratch addressing and the isolated replay wrapper."""

import hashlib
import itertools
import json
import sys
import tempfile
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import tpf_tune_banks as probe
from scripts.openbind.profiling import tpf_tune_sr as sr

TPF = find_spec("turbopairformer")


class BanksTest(unittest.TestCase):
    def test_scalar_lane_map_and_finalizer(self):
        for pitch, unique, peak in ((65, 14, 4), (68, 32, 1)):
            cells = set()
            for warp, column, half, pair in itertools.product(
                range(4), range(4), range(2), range(2)
            ):
                addresses = [
                    (column * 8 + (lane % 4) * 2 + pair) * pitch
                    + warp * 16
                    + lane // 4
                    + half * 8
                    for lane in range(32)
                ]
                counts = Counter(addr % 32 for addr in addresses)
                self.assertEqual((len(counts), max(counts.values())), (unique, peak))
                self.assertEqual(len(set(addresses)), 32)
                cells.update(addresses)
            # Each warpgroup writes all 32x64 logical cells exactly once per slot.
            self.assertEqual(
                cells, {q * pitch + k for q in range(32) for k in range(64)}
            )
            self.assertLess(max(cells), 32 * pitch)

    def test_reject_unpinned_source(self):
        with self.assertRaises(ValueError):
            probe.transform(probe.ORIGINAL)

    @unittest.skipUnless(TPF, "Installed TPF source unavailable")
    def test_pinned_source_diff(self):
        package = Path(TPF.origin).parent
        original = (package / sr.SOURCE).read_bytes()
        (wheel,) = (package / "_ext").glob("*dq_dbias_sm90a*.so")
        self.assertEqual(sr.digest(wheel), sr.WHEEL)
        edited = probe.transform(original)
        self.assertEqual(hashlib.sha256(edited).hexdigest(), probe.BANKS)
        self.assertEqual(edited.count(probe.PADDED), 1)
        self.assertEqual(edited.replace(probe.PADDED, probe.ORIGINAL), original)
        self.assertNotIn(sr.INSERT, edited)
        with self.assertRaises(ValueError):
            probe.transform(sr.transform(original))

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
        self.assertEqual(sr.BOUNDED, probe.BANKS)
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
        # Use the actual 9074 timing loop with deterministic fake CUDA events.
        state = SimpleNamespace(_EXTENSION=None)
        state.load_extension = lambda: state._EXTENSION
        clock = 0

        class Event:
            def __init__(self, enable_timing):
                self.time = None

            def record(self):
                self.time = clock

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return other.time - self.time

        def forward():
            nonlocal clock
            clock += 1

        def backward(y):
            nonlocal clock
            clock += state._EXTENSION

        self.torch.cuda.Event = Event
        modules = dict(wheel=4, stock=3, bounded=2)
        data["timings"] = sr.measure(self.torch, state, modules, forward, backward)
        return data

    def test_timing_and_arm_labels(self):
        with patch.object(sr, "run", self.replay):
            data = probe.run(self.torch, self.case, self.folder)
        self.assertEqual((sr.transform, sr.BOUNDED), self.original)
        self.assertNotIn("bounded", json.dumps(data))
        self.assertIs(data["rng_unchanged"], True)
        self.assertEqual(data["scratch_words"], [65, 68])
        arms = ("wheel", "stock", "banks")
        self.assertEqual(data["sr_dispatch_verified"], list(arms))
        self.assertEqual(data["build"]["source_sha256"]["banks"], probe.BANKS)
        timing = data["timings"]
        self.assertEqual(timing["warmup_trios"], 4)
        self.assertEqual(
            Counter(map(tuple, timing["orders"])),
            dict.fromkeys(itertools.permutations(arms), 4),
        )
        for arm, duration in zip(arms, (4, 3, 2), strict=True):
            row = [1, duration, 1 + duration]
            self.assertEqual(timing["samples_ms"][arm], [row] * 24)
            self.assertEqual(timing["median_ms"][arm], row)
        self.assertEqual(
            timing["median_paired_speedup"],
            dict(banks_vs_wheel=[1, 2, 5 / 3], banks_vs_stock=[1, 1.5, 4 / 3]),
        )

    def test_profile_selection(self):
        with patch.object(sr, "run", self.replay):
            for name in ("stock", "banks"):
                data = probe.run(self.torch, self.case, self.folder, name)
                self.assertEqual(data["profile"], name)
                self.assertNotIn("timings", data)
            with self.assertRaises(ValueError):
                probe.run(self.torch, self.case, self.folder, "bounded")

    def test_reject_rng_change_and_restore(self):
        for generator in (self.torch, self.torch.cuda):
            with (
                patch.object(generator, "get_rng_state", side_effect=(b"one", b"two")),
                patch.object(sr, "run", self.replay),
                self.assertRaisesRegex(ValueError, "RNG"),
            ):
                probe.run(self.torch, self.case, self.folder, "banks")
            self.assertEqual((sr.transform, sr.BOUNDED), self.original)
        with (
            patch.object(sr, "run", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            probe.run(self.torch, self.case, self.folder)
        self.assertEqual((sr.transform, sr.BOUNDED), self.original)

    def test_reject_wrong_dimensions_and_proof(self):
        with patch.object(sr, "run") as replay:
            for change in (
                dict(step=200),
                dict(args=[SimpleNamespace(shape=(1, 640, 4, 640, 32))]),
            ):
                with self.assertRaises(ValueError):
                    probe.run(self.torch, self.case | change, self.folder)
            replay.assert_not_called()
            replay.return_value = dict(
                build=dict(source_sha256={"bounded": sr.BOUNDED})
            )
            with self.assertRaisesRegex(ValueError, "parity"):
                probe.run(self.torch, self.case, self.folder)

    def test_bad_capture_rejected_before_load(self):
        self.torch.cuda.device_count.return_value = 1
        self.torch.cuda.get_device_capability.return_value = (9, 0)
        self.torch.cuda.get_device_name.return_value = "NVIDIA H100 80GB HBM3"
        self.torch.__version__ = "2.10.0+cu128"
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "input"
            file.write_bytes(b"wrong")
            with (
                patch.object(sys, "argv", ["tpf_tune_banks", str(file)]),
                patch.dict(
                    sys.modules,
                    {
                        "torch": self.torch,
                        "openfold3.entry_points.import_utils": Mock(),
                    },
                ),
                patch.object(probe.signal, "alarm") as alarm,
                self.assertRaisesRegex(ValueError, "8138"),
            ):
                probe.main()
            self.torch.load.assert_not_called()
            self.assertEqual([a.args for a in alarm.call_args_list], [(540,), (0,)])


if __name__ == "__main__":
    unittest.main()
