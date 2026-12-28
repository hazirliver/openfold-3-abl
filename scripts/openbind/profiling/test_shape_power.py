"""Offline shape, graph timing, energy and CPU checks without an NVML install."""

import importlib.util
import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import check_shape_power as probe


def example():
    """One path-free, synthetic receipt for the offline result collector."""
    row = probe.metadata()
    windows = []
    for i, name in enumerate([*row["cases"], *reversed(row["cases"])]):
        spec = row["cases"][name]
        calls = (256 - 10 * (i % 10)) * 128
        ms = 1250.0 / calls
        watts = 380.0 + i
        w = dict(
            case=name,
            precondition=dict(calls=12800, cuda_ms=500.0, wall_ms=500.1),
            calls=calls,
            cuda_ms=1250.0,
            wall_ms=1250.1,
            energy_ms=1251.0,
            energy_mj=int(watts * 1251),
            sample_after_ms=630.0,
            sm_mhz=1980,
            activity_pct=99,
            memory_activity_pct=60,
            limit_w=700.0,
            ms_per_call=ms,
            watts=watts,
            tflops=spec["flops"] / (ms * 1e9) if spec["flops"] else None,
            minimum_gb_s=spec["minimum_bytes"] / (ms * 1e6),
        )
        windows.append(w)
    row.update(
        windows=windows,
        observed_maxima=dict(
            matrix_tflops=max(w["tflops"] or 0 for w in windows),
            add_minimum_gb_s=max(
                w["minimum_gb_s"] for w in windows if w["case"].startswith("add")
            ),
            window_watts=399.0,
        ),
    )
    return row


class ReceiptTest(unittest.TestCase):
    def test_round_trip_and_nominal_work(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row)
        specs = row["cases"]
        self.assertEqual(len(specs), 10)
        for n in (384, 768):
            m = n**2
            for k, c in ((128, 128), (128, 512), (512, 128)):
                spec = specs[f"mm_{n}_{k}_{c}"]
                self.assertEqual(
                    [spec["a"], spec["b"], spec["out"]], [[m, k], [c, k], [m, c]]
                )
                self.assertEqual(spec["flops"], 2 * m * k * c)
                self.assertEqual(spec["minimum_bytes"], 2 * (m * k + k * c + m * c))
            self.assertEqual(specs[f"bmm_{n}"]["flops"], 256 * n**3)
            self.assertIsNone(specs[f"add_{n}"]["flops"])
            for op in ("bmm", "add"):
                self.assertEqual(specs[f"{op}_{n}"]["minimum_bytes"], 6 * m * 128)

    def test_guardrails(self):
        head = ("windows", 0)
        for path, value in (
            (("device",), "unapproved"),
            (("assignment_verified",), False),
            (("bitwise_equal",), 1),
            (("cases", "mm_384_128_512", "b"), [128, 512]),
            (("cases", "bmm_768", "flops"), 1),
            (("checks_per_shape",), 2),
            (("windows", 10, "case"), "bmm_384"),
            ((*head, "precondition", "cuda_ms"), 499.9),
            ((*head, "calls"), 12801),
            ((*head, "cuda_ms"), 1249.9),
            ((*head, "wall_ms"), float("nan")),
            ((*head, "activity_pct"), 101),
            ((*head, "memory_activity_pct"), True),
            ((*head, "energy_mj"), 0),
            ((*head, "energy_ms"), 1240.0),
            ((*head, "energy_ms"), 1250.5),
            ((*head, "sample_after_ms"), 0.5),
            ((*head, "sm_mhz"), 0),
            ((*head, "limit_w"), 600.0),
            ((*head, "watts"), 390.0),
            ((*head, "tflops"), 50.0),
            ((*head, "ms_per_call"), float("inf")),
            ((*head, "minimum_gb_s"), 10.0),
            ((*head, "uuid"), "unexpected"),
            (("windows", 4, "tflops"), 0.0),
            (("observed_maxima", "window_watts"), 380.0),
            (("private",), True),
        ):
            with self.subTest(path=path):
                row = example()
                target = row
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    probe.validate(row)
        row = example()
        row["windows"].pop()
        with self.assertRaises(ValueError):
            probe.validate(row)


class FakeDevice:
    """One graph replay takes 1.25 ms, two energy reads cost 2 and 4 ms."""

    NVML_CLOCK_SM = 1

    def __init__(self):
        self.ns = 0
        self.replays = 0
        self.energy_reads = iter(((2, 10000), (4, 511200)))
        self.samples = []

    def replay(self):
        self.ns += 1_250_000
        self.replays += 1

    def nvmlDeviceGetTotalEnergyConsumption(self, device):
        ms, mj = next(self.energy_reads)
        self.ns += ms * 1_000_000
        return mj

    def nvmlDeviceGetUtilizationRates(self, device):
        self.samples.append(self.ns)
        return SimpleNamespace(gpu=98, memory=75)

    def nvmlDeviceGetClockInfo(self, device, clock):
        return 1980

    def nvmlDeviceGetEnforcedPowerLimit(self, device):
        return 700000

    def event(self):
        device = self

        class Event:
            def record(self):
                self.ns = device.ns

            def synchronize(self):
                pass

            def elapsed_time(self, stop):
                return (stop.ns - self.ns) / 1e6

        return Event()


class TimingTest(unittest.TestCase):
    def test_mapping(self):
        seen = []
        nv = SimpleNamespace(
            nvmlDeviceGetHandleByUUID=lambda key: seen.append(key) or 7,
            nvmlDeviceGetUUID=lambda handle: b"GPU-ABC",
        )
        self.assertEqual(probe.assigned(nv, "abc"), 7)
        self.assertEqual(probe.assigned(nv, "GPU-abc"), 7)
        self.assertEqual(seen, ["GPU-abc", "GPU-abc"])
        with self.assertRaises(ValueError):
            probe.assigned(nv, "other")

    def test_midpoint_energy_and_event_rates(self):
        fake = FakeDevice()
        spec = probe.cases()["mm_384_128_128"]
        row = probe.window(
            "mm_384_128_128",
            spec,
            fake,
            [fake.event(), fake.event()],
            fake,
            7,
            lambda: fake.ns,
        )
        self.assertEqual(fake.replays, 1400)
        self.assertEqual(fake.samples, [1_132_000_000])
        self.assertEqual(row["precondition"]["calls"], 12800)
        self.assertEqual(row["calls"], 32000)
        self.assertEqual(row["cuda_ms"], 1250.0)
        self.assertEqual(row["wall_ms"], 1250.0)
        self.assertEqual(row["sample_after_ms"], 625.0)
        self.assertEqual(row["energy_ms"], 1253.0)
        self.assertEqual(row["energy_mj"], 501200)
        self.assertEqual(row["watts"], 400.0)
        self.assertEqual(row["limit_w"], 700.0)
        self.assertEqual(row["ms_per_call"], 1.25 / 32)
        self.assertTrue(
            math.isclose(row["tflops"], 2 * 384**2 * 128**2 * 32000 / 1.25e12)
        )

    def test_energy_reset(self):
        fake = FakeDevice()
        fake.energy_reads = iter(((2, 2000), (4, 1000)))
        with self.assertRaises(ValueError):
            probe.window(
                "add_384",
                probe.cases()["add_384"],
                fake,
                [fake.event(), fake.event()],
                fake,
                7,
                lambda: fake.ns,
            )


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
class CpuTest(unittest.TestCase):
    def test_eager_reference_poison_and_immutability(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        gen = torch.Generator().manual_seed(42)
        for op, a, b, out in (
            ("mm", [64, 16], [32, 16], [64, 32]),
            ("bmm", [2, 16, 16], [2, 16, 16], [2, 16, 16]),
            ("add", [64, 16], [64, 16], [64, 16]),
        ):
            spec = dict(op=op, a=a, b=b, out=out)
            call, verify = probe.operation(spec, gen, "cpu")
            for _ in range(2):
                call()
                verify()
            with self.assertRaises(ValueError):
                verify()

        original = torch.add

        def corrupt(x, y, **kwargs):
            result = original(x, y, **kwargs)
            if "out" in kwargs:
                x.zero_()
            return result

        with patch.object(torch, "add", corrupt):
            call, verify = probe.operation(spec, gen, "cpu")
            call()
            with self.assertRaises(ValueError):
                verify()


if __name__ == "__main__":
    unittest.main()
