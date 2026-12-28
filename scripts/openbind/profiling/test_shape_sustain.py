"""Sustained shape calibration checks with synthetic telemetry and CPU data."""

import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import check_shape_sustain as probe


def example():
    """Independent synthetic report with nonuniform dual-clock intervals."""
    row = probe.metadata()
    windows = []
    for name in [*row["cases"], *reversed(row["cases"])]:
        spec = row["cases"][name]
        watts = 540 if spec["op"] == "add" else 710
        samples = []
        for i in range(25):
            ms = i * 250 + (20 if i == 1 else 0)
            samples.append(
                dict(
                    energy_ns=ms * 1_000_000,
                    energy_mj=ms * watts,
                    power_ns=ms * 1_000_000 + 100_000 + i * 10_000,
                    power_mw=1000 * (watts + 10 - (150 if i == 0 else 0)),
                    sm_mhz=1620,
                    activity_pct=100,
                    memory_activity_pct=65,
                    limit_w=700.0,
                    temp_c=61,
                    reasons=(4, 12, 136, 96)[i] if i < 4 else 0,
                )
            )
        # Only the first power sample differs from the plateau.
        span = 6_000_240_000
        twice = 2000 * (watts + 10) * span - 150_000 * 270_010_000
        power = twice / (2000 * span)
        ms = 6000.0 / 38400
        windows.append(
            dict(
                case=name,
                precondition=dict(calls=12800, cuda_ms=2000.0, wall_ms=2000.1),
                calls=38400,
                cuda_ms=6000.0,
                wall_ms=6000.0,
                energy_ms=6000.0,
                energy_mj=6000 * watts,
                samples=samples,
                trapezoid_ms=6000.24,
                trapezoid_mj=twice / 2e9,
                trapezoid_w=power,
                trapezoid_minus_energy_w=power - watts,
                clock_event_counts=dict(
                    sw_power_cap=2,
                    hw_slowdown=2,
                    sw_thermal=1,
                    hw_thermal=1,
                    hw_power_brake=1,
                ),
                watts=float(watts),
                ms_per_call=ms,
                tflops=spec["flops"] / (ms * 1e9) if spec["flops"] else None,
                minimum_gb_s=spec["minimum_bytes"] / (ms * 1e6),
            )
        )
    row.update(
        windows=windows,
        observed_maxima=dict(
            matrix_tflops=max(w["tflops"] or 0.0 for w in windows),
            add_minimum_gb_s=windows[3]["minimum_gb_s"],
            window_watts=710.0,
        ),
    )
    return row


class ReceiptTest(unittest.TestCase):
    def test_schedule_and_counter_difference(self):
        row = json.loads(json.dumps(example()))
        probe.validate(row)
        names = ["mm_768_128_128", "mm_768_128_512", "bmm_768", "add_768"]
        self.assertEqual([w["case"] for w in row["windows"]], names + names[::-1])
        w = row["windows"][0]
        self.assertGreater(w["watts"], w["samples"][0]["limit_w"])
        self.assertAlmostEqual(w["trapezoid_w"], 720 - 75 * 270.01 / 6000.24)
        self.assertAlmostEqual(w["trapezoid_minus_energy_w"], w["trapezoid_w"] - 710)

    def test_invalid(self):
        head = ("windows", 0)
        samples = (*head, "samples")
        for path, value in (
            (("cases", "mm_768_128_128", "b"), [128, 512]),
            (("event_masks", "sw_power_cap"), 8),
            (("inputs_unchanged",), 1),
            (("assignment_verified",), False),
            (("windows", 4, "case"), "bmm_768"),
            ((*head, "precondition", "cuda_ms"), 1999.0),
            ((*head, "calls"), 127),
            ((*head, "wall_ms"), 6001.0),
            ((*head, "cuda_ms"), 5999.9),
            ((*head, "trapezoid_w"), 700.0),
            ((*head, "trapezoid_minus_energy_w"), 0.0),
            ((*head, "clock_event_counts", "hw_slowdown"), 0),
            ((*head, "watts"), 700.0),
            ((*head, "tflops"), 0.0),
            ((*samples, 0, "energy_ns"), 1),
            ((*samples, 0, "energy_mj"), 1),
            ((*samples, 1, "power_ns"), 270_000_001),
            ((*samples, 3, "power_mw"), -1),
            ((*samples, 6, "energy_mj"), 1),
            ((*samples, 7, "sm_mhz"), 0),
            ((*samples, 9, "activity_pct"), 101),
            ((*samples, 10, "memory_activity_pct"), True),
            ((*samples, 11, "temp_c"), 200),
            ((*samples, 12, "reasons"), -1),
            ((*samples, 13, "reasons"), 128),
            ((*samples, 15, "limit_w"), 650.0),
            ((*samples, 19, "uuid"), "unexpected"),
            ((*samples, 24, "energy_mj"), 5_000_000),
            (("observed_maxima", "window_watts"), float("nan")),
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
        samples = row["windows"][0]["samples"]
        samples[10]["energy_ns"] += 200_000_000
        samples[10]["power_ns"] += 200_000_000
        with self.assertRaises(ValueError):
            probe.validate(row)
        samples.pop(10)
        with self.assertRaises(ValueError):
            probe.validate(row)


class FakeDevice:
    NVML_CLOCK_SM = 1
    NVML_TEMPERATURE_GPU = 0

    def __init__(self):
        self.ns = 100_000_000_000
        self.energy_reads = 0
        self.syncs = 0

    def replay(self):
        self.ns += 5_000_000

    def event(self):
        device = self

        class Event:
            def record(self):
                self.ns = device.ns

            def synchronize(self):
                device.syncs += 1

            def elapsed_time(self, stop):
                return (stop.ns - self.ns) / 1e6

        return Event()

    def nvmlDeviceGetTotalEnergyConsumption(self, device):
        self.energy_reads += 1
        self.ns += 20_000
        return (self.ns - 10_000) * 600 // 1_000_000

    def nvmlDeviceGetPowerUsage(self, device):
        self.ns += 40_000
        return 620_000

    def nvmlDeviceGetUtilizationRates(self, device):
        return SimpleNamespace(gpu=98, memory=70)

    def nvmlDeviceGetClockInfo(self, device, clock):
        return 1620

    def nvmlDeviceGetEnforcedPowerLimit(self, device):
        return 700000

    def nvmlDeviceGetTemperature(self, device, sensor):
        return 60

    def nvmlDeviceGetCurrentClocksEventReasons(self, device):
        return 4 | 8 | 128


class AcquisitionTest(unittest.TestCase):
    def test_queued_sampling_and_relative_timestamps(self):
        fake = FakeDevice()
        name = "mm_768_128_128"
        w = probe.window(
            name,
            probe.metadata()["cases"][name],
            fake,
            [fake.event(), fake.event()],
            fake,
            7,
            lambda: fake.ns,
        )
        self.assertEqual(fake.syncs, 400)
        self.assertEqual(fake.energy_reads, 25)
        self.assertEqual(w["precondition"]["calls"], 12800)
        self.assertEqual(w["calls"], 38400)
        self.assertEqual(w["samples"][0]["energy_ns"], 0)
        self.assertEqual(w["samples"][0]["energy_mj"], 0)
        self.assertEqual(w["samples"][0]["power_ns"], 30000)
        self.assertEqual(w["samples"][0]["temp_c"], 60)
        self.assertAlmostEqual(w["energy_ms"], w["wall_ms"] + 0.06)
        self.assertAlmostEqual(w["watts"], 600.0)
        self.assertEqual(w["trapezoid_w"], 620.0)
        self.assertEqual(w["clock_event_counts"]["sw_power_cap"], 25)
        self.assertEqual(w["clock_event_counts"]["hw_power_brake"], 25)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
    def test_matching_omitted_draws(self):
        import torch

        small = {name: dict(a=[2, 3], b=[2, 4]) for name in probe.base.cases()}

        def capture(spec, stream, generator):
            return [
                torch.randn(spec[key], dtype=torch.bfloat16, generator=generator)
                for key in ("a", "b")
            ]

        g = torch.Generator().manual_seed(42)
        expected = {name: capture(spec, None, g) for name, spec in small.items()}
        with (
            patch.object(probe.base, "cases", return_value=small),
            patch.object(probe.base, "capture", side_effect=capture) as calls,
        ):
            actual = probe.prepare(None, torch.Generator().manual_seed(42))
        self.assertEqual(calls.call_count, 4)
        self.assertEqual(tuple(actual), probe.NAMES)
        for key, operands in actual.items():
            for a, b in zip(operands, expected[key], strict=True):
                self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
