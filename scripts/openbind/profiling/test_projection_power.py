"""Synthetic ABBA receipts and graph/NVML acquisition without a GPU."""

import json
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import projection_power as probe


def example():
    """Synthetic 25-reading windows, with unequal durations and group counts."""
    windows = []
    for i, case in enumerate(("control", "fused", "fused", "control")):
        samples = []
        for j in range(25):
            ms = 250 * j + (10 * i if j else 0)
            samples.append(
                dict(
                    energy_ns=ms * 1_000_000,
                    energy_mj=ms * (600 + 20 * i),
                    power_ns=ms * 1_000_000 + 100_000,
                    power_mw=620_000,
                    sm_mhz=1650 + 10 * i,
                    activity_pct=100 if j else 95,
                    memory_activity_pct=70,
                    limit_w=700.0,
                    temp_c=63,
                    reasons=4 if j < 3 else 0,
                )
            )
        elapsed = 6000.0 + 10 * i
        calls = 32 * (150, 338, 316, 166)[i]
        windows.append(
            probe.sustained.result(
                case,
                probe.metadata()["spec"],
                dict(calls=1600, cuda_ms=2000.0, wall_ms=2000.1),
                dict(calls=calls, cuda_ms=elapsed, wall_ms=elapsed),
                samples,
            )
        )
    return probe.report(windows)


class ProjectionTest(unittest.TestCase):
    def test_aggregate_from_work_and_time(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row)
        self.assertEqual(row["spec"]["flops"], 4 * 768**2 * 128 * 512)
        self.assertEqual(row["spec"]["minimum_bytes"], 755236864)
        a = row["totals"]["control"]
        self.assertEqual(a["groups"], 316)
        self.assertEqual(a["calls"], 316 * 32)
        self.assertEqual(a["logical_flops"], 316 * 32 * 154618822656)
        self.assertAlmostEqual(a["ms_per_call"], 12030 / (316 * 32))
        self.assertAlmostEqual(a["tflops"], a["logical_flops"] / 12030e9)
        self.assertAlmostEqual(a["watts"], (6000 * 600 + 6030 * 660) / 12030)
        self.assertAlmostEqual(a["mean_activity_pct"], 99.8)
        self.assertEqual(a["mean_sm_mhz"], 1665)
        self.assertEqual(a["sample_count"], 50)
        self.assertEqual(a["clock_event_counts"]["sw_power_cap"], 6)
        self.assertAlmostEqual(row["speedup"], (338 + 316) / 316)

    def test_invalid(self):
        for path, value in (
            (("assignment_verified",), 1),
            (("calls_per_graph",), 1),
            (("graphs_per_group",), 4),
            (("spec", "flops"), 77309411328),
            (("windows", 2, "case"), "control"),
            (("windows", 0, "precondition", "calls"), 1601),
            (("windows", 1, "cuda_ms"), 5999.0),
            (("windows", 3, "calls"), 0),
            (("windows", 2, "samples", 0, "energy_ns"), 1),
            (("windows", 1, "samples", 4, "sm_mhz"), 0),
            (("windows", 0, "samples", 9, "reasons"), 2048),
            (("windows", 2, "samples", 13, "power_mw"), 1000),
            (("windows", 1, "samples", 14, "activity_pct"), True),
            (("windows", 1, "trapezoid_w"), 630.0),
            (("totals", "control", "mean_sm_mhz"), 1666.0),
            (("totals", "fused", "logical_flops"), 1),
            (("totals", "control", "tflops"), float("nan")),
            (("totals", "fused", "watts"), 700.0),
            (("speedup",), 1.0),
            (("uuid",), "private"),
        ):
            with self.subTest(path=path):
                row = example()
                target = row
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    probe.validate(row)
        for change in (
            lambda w: w.pop(),
            lambda w: w[1]["samples"].pop(),
            lambda w: [s.update(limit_w=680.0) for s in w[1]["samples"]],
        ):
            row = example()
            change(row["windows"])
            with self.assertRaises(ValueError):
                probe.validate(row)
        self.assertEqual(probe.base.GROUP_GRAPHS, 4)

    def test_acquisition_and_cleanup(self):
        from scripts.openbind.profiling.test_shape_sustain import FakeDevice

        nv = FakeDevice()
        nv.nvmlInit, nv.nvmlShutdown = Mock(), Mock()
        nv.nvmlDeviceGetHandleByUUID = Mock(return_value=7)
        nv.nvmlDeviceGetUUID = Mock(return_value=b"GPU-test")
        stream = Mock()
        graphs = []

        def capture():
            ns = (40 if not graphs else 20) * 1_000_000

            def replay():
                nv.ns += ns

            graph = SimpleNamespace(replay=Mock(side_effect=replay))
            graphs.append(graph)
            return graph

        cuda = SimpleNamespace(
            get_device_name=lambda: probe.base.GPU,
            get_device_capability=lambda: (9, 0),
            current_device=lambda: 0,
            get_device_properties=lambda _: SimpleNamespace(uuid="test"),
            current_stream=lambda: stream,
            default_stream=lambda: None,
            CUDAGraph=capture,
            graph=lambda g, stream: nullcontext(),
            Event=lambda enable_timing: nv.event(),
        )
        torch = SimpleNamespace(
            cuda=cuda, __version__=probe.base.TORCH, is_grad_enabled=lambda: False
        )
        original = probe.sustained.window
        a, b = Mock(), Mock()
        with (
            patch.dict(sys.modules, torch=torch, pynvml=nv),
            patch.object(
                probe.sustained,
                "window",
                side_effect=lambda *args: original(*args, clock=lambda: nv.ns),
            ) as window,
        ):
            row = probe.measure(stream, a, b)
            self.assertEqual((a.call_count, b.call_count), (32, 32))
            self.assertEqual([g.replay.call_count for g in graphs], [401, 801])
            self.assertEqual(nv.energy_reads, 100)
            self.assertEqual(row["windows"][0]["calls"], 150 * 32)
            self.assertEqual(row["windows"][1]["calls"], 300 * 32)
            self.assertAlmostEqual(row["speedup"], 2.0)
            window.side_effect = RuntimeError("NVML failure")
            with self.assertRaisesRegex(RuntimeError, "NVML failure"):
                probe.measure(stream, a, b)
            self.assertEqual(probe.base.GROUP_GRAPHS, 4)
            self.assertEqual(nv.nvmlShutdown.call_count, 2)
            with self.assertRaises(ValueError):
                probe.measure(None, a, b)


if __name__ == "__main__":
    unittest.main()
