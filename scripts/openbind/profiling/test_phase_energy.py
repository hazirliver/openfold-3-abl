"""CPU-only replay of eight synthetic monitors and calibrated phase clocks."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.openbind.profiling import phase_clock, phase_energy
from scripts.openbind.profiling.test_phase_clock import BASE, example


def observer(rank, job="100"):
    """45 host ticks, a 100 ms monitor, 500 W counter and 630 W direct."""
    origin = BASE // 10**9
    return dict(
        rank=rank,
        job=str(job),
        node=0,
        local=rank,
        device=f"{rank + 8:064x}",
        bounds=[[i, origin + i - 220 - 0.001] for i in range(200, 245)],
        samples=[
            dict(
                t=origin + i / 10,
                mj=2**54 + (i + 201) * 50000,
                watts=630.0,
                temp=57,
                gpu=100,
                memory=55,
                used_gib=50.25,
                sm_mhz=1980,
                mem_mhz=2619,
                reasons=5,
                limit_w=700.0,
            )
            for i in range(-201, 242)
        ],
    )


class PhaseEnergyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        for rank in range(8):
            for kind, row in (("gpu", observer(rank)), ("phase", example())):
                (cls.folder / f"{kind}-{rank:05d}.json").write_text(json.dumps(row))

    def test_full_window(self):
        result = phase_energy.summarize(self.folder, 100)
        self.assertEqual((result["first"], result["last"]), (221, 244))
        self.assertEqual(result["rank_updates"], 192)
        self.assertEqual(result["limit_w"], 700)
        total = result["total"]
        self.assertAlmostEqual(total["seconds"], 8 * 24.000000025)
        self.assertAlmostEqual(total["joules"], total["seconds"] * 500)
        self.assertAlmostEqual(total["watts"], 500)
        self.assertEqual(total["direct_w"], 630)
        self.assertEqual(total["sm_mhz"], 1980)
        self.assertEqual(total["memory_pct"], 55)
        for key in ("activity_pct", "limited_pct", "power_cap_pct"):
            self.assertEqual(total[key], 100)
        for key in phase_energy.POINTS:
            self.assertEqual(total[key], 240 * 8)
        self.assertEqual(total["interior_samples"], 238 * 8)
        self.assertEqual(total["counter_intervals"], 239 * 8)
        self.assertEqual(total["counter_at_90pct"], 0)
        self.assertEqual(total["sustained_intervals"], 23 * 8)
        self.assertEqual(total["sustained_seconds"], 23 * 8)
        self.assertEqual(total["sustained_direct_at_90pct"], 23 * 8)
        self.assertEqual(total["sustained_counter_at_90pct"], 0)
        self.assertEqual(total["sustained_both_at_90pct"], 0)
        self.assertEqual(len(result["ranks"]), 8)
        for rank, row in enumerate(result["ranks"]):
            self.assertEqual(row["rank"], rank)
            self.assertAlmostEqual(row["joules"], total["joules"] / 8)
            self.assertEqual(row["median_sample_ms"], 100)
            self.assertAlmostEqual(row["max_sample_ms"], 100, delta=3e-6)
            self.assertEqual(row["drift_ms"], 25e-6)
            self.assertEqual(row["uncertainty_ms"], 10e-6)
        encoded = json.dumps(result, allow_nan=False)
        for token in (observer(0)["device"], str(BASE), str(self.folder), '"job"'):
            self.assertNotIn(token, encoded)

    def test_exclusive(self):
        result = phase_energy.summarize(self.folder, "100")
        phases = result["phases"]
        self.assertEqual(set(phases), phase_clock.LABELS | {"unassigned"})
        for name, duration in (
            ("pairformer_stack", 225),
            ("run_trunk", 27),
            ("_rollout", 4),
            ("clip_and_accumulate", 35),
            ("_sync_and_average_grads", 60),
        ):
            self.assertAlmostEqual(
                phases[name]["seconds"], 192 * duration / 1000, places=5
            )
        self.assertEqual(phases["backward"]["interior_samples"], 192)
        self.assertEqual(phases["backward"]["interior_full_and_90pct"], 192)
        self.assertEqual(phases["backward"]["counter_intervals"], 384)
        self.assertEqual(phases["template"]["interior_samples"], 0)
        self.assertEqual(phases["template"]["counter_intervals"], 0)
        self.assertGreater(phases["unassigned"]["seconds"], 0)
        # All segments are short, even though each label covers many updates.
        self.assertTrue(all(c["sustained_intervals"] == 0 for c in phases.values()))
        for key in ("seconds", "joules", "alignment_seconds", *phase_energy.POINTS):
            self.assertAlmostEqual(
                sum(c[key] for c in phases.values()), result["total"][key]
            )

    def test_counter_pulse_and_neighbor_sensitivity(self):
        gpu, record = observer(0), example()
        # Repeating 700 W pulse at [500,600) ms, otherwise 200 W. Backward
        # covers [572,802) ms, so shifts overlap 100, 28, then 0 ms per step.
        energy = 2**54
        for i, s in enumerate(gpu["samples"], -201):
            energy += 70000 if i % 10 == 6 else 20000
            s.update(mj=energy, reasons=1, gpu=80, watts=420)
        sensor = phase_energy.Telemetry(gpu, record)
        union, part = Counter(), Counter()
        sensor.integrate(union, 0, sensor.end)
        self.assertEqual(union["counter_at_90pct"], 24)
        for label, a, b in phase_energy.segments(record, sensor.start, sensor.end):
            if label == "backward":
                sensor.integrate(part, a, b)
        report = phase_energy.report(part)
        self.assertEqual(report["counter_at_90pct"], 0)
        self.assertEqual(report["limited_pct"], 0)
        self.assertEqual(report["full_activity"], 0)
        for value, overlap in zip(report["alignment_w"], (100, 28, 0), strict=True):
            self.assertAlmostEqual(value, 200 + 500 * overlap / 230, places=4)
        self.assertAlmostEqual(report["watts"], report["alignment_w"][1])

    def test_counter_aliasing(self):
        # Alternating 100 ms deltas make exactly half the raw intervals
        # look saturated regardless of the underlying mean.
        for watts in (550, 650):
            for direct in (550, 650):
                with self.subTest(watts=watts, direct=direct):
                    gpu = observer(0)
                    mj = 2**54
                    for i, row in enumerate(gpu["samples"]):
                        mj += 100 * (watts + (200 if i % 2 else -200))
                        row.update(mj=mj, watts=direct)
                    sensor = phase_energy.Telemetry(gpu, example())
                    counts = Counter()
                    sensor.integrate(counts, sensor.times[202], sensor.times[222])
                    self.assertEqual(counts["counter_at_90pct"], 10)
                    self.assertEqual(counts["sustained_intervals"], 2)
                    for name, mean in (
                        ("direct", direct),
                        ("counter", watts),
                        ("both", min(watts, direct)),
                    ):
                        self.assertEqual(
                            counts[f"sustained_{name}_at_90pct"],
                            2 if mean >= 630 else 0,
                        )

    def test_sustained_uses_elapsed_time_and_whole_samples(self):
        gpu = observer(0)
        # 125 ms cadence, 630 W by direct trapezoids and energy.
        for i, row in enumerate(gpu["samples"], -201):
            row.update(
                t=BASE // 10**9 + i / 8,
                mj=2**54 + i * 78750,
                watts=670 if i % 2 else 590,
            )
        sensor = phase_energy.Telemetry(gpu, example())
        ts = sensor.times
        counts = Counter()
        sensor.integrate(counts, ts[202], ts[218])
        self.assertEqual(counts["sustained_intervals"], 2)
        self.assertEqual(counts["sustained_both_at_90pct"], 2)
        # Losing even one edge sample drops the partial window. Adjacent
        # complete windows may share an endpoint, but cannot overlap.
        clipped = Counter()
        sensor.integrate(clipped, ts[202] + 1, ts[218])
        self.assertEqual(clipped["sustained_intervals"], 1)
        self.assertEqual(phase_energy.report(clipped)["sustained_seconds"], 1)

    def test_clipped_gauge_and_sample_edges(self):
        gpu, record = observer(0), example()
        for i, value in enumerate([200, 640, 300], 202):
            gpu["samples"][i].update(watts=value, reasons=4 if i == 203 else 0)
        sensor = phase_energy.Telemetry(gpu, record)
        a, b, c = sensor.times[202:205]
        # Split exactly on the 640 W reading. Clip half of each adjacent
        # interval, then integrate the two linear segments independently.
        left, right, whole = Counter(), Counter(), Counter()
        lo, hi = (a + b) // 2, (b + c) // 2
        sensor.integrate(left, lo, b)
        sensor.integrate(right, b, hi)
        sensor.integrate(whole, lo, hi)
        phase_energy.reconcile(whole, (left, right))
        self.assertEqual(left["samples"], 0)
        self.assertEqual(right["full_and_90pct"], 1)
        self.assertEqual(whole["counter_intervals"], 0)
        self.assertAlmostEqual(phase_energy.report(whole)["direct_w"], 542.5, places=4)
        self.assertAlmostEqual(
            phase_energy.report(whole)["power_cap_pct"], 75, places=4
        )

    def test_zero_duration_child_keeps_one_parent_segment(self):
        record = example()
        child = record["spans"][4]
        self.assertEqual(child["label"], "template")
        child["cuda_ms"][0] = child["cuda_ms"][1]
        sensor = phase_energy.Telemetry(observer(0), record)
        pieces = phase_energy.segments(record, sensor.start, sensor.end)
        trunk = [(a, b) for name, a, b in pieces if name == "run_trunk"]
        self.assertAlmostEqual((trunk[0][1] - trunk[0][0]) / 1e6, 20)

    def test_bad_receipts(self):
        for kind, route, value in (
            ("gpu", ("job",), "101"),
            ("gpu", ("node",), 1),
            ("gpu", ("rank",), 1),
            ("gpu", ("local",), False),
            ("gpu", ("device",), observer(1)["device"]),
            ("gpu", ("bounds", 0, 0), 199),
            ("gpu", ("bounds", 20, 1), BASE / 1e9 + 0.3),
            ("gpu", ("bounds", 21, 1), BASE / 1e9 + 0.5),
            ("gpu", ("bounds", 44, 1), BASE / 1e9 + 0.03 + 24),
            ("gpu", ("samples", 210, "gpu"), True),
            ("gpu", ("samples", 210, "memory"), 101),
            ("gpu", ("samples", 210, "watts"), float("nan")),
            ("gpu", ("samples", 210, "t"), BASE / 1e9 + 0.8),
            ("gpu", ("samples", 210, "mj"), 0),
            ("gpu", ("samples", 210, "limit_w"), 650),
            ("gpu", ("samples", 210, "reasons"), -1),
            ("phase", ("drift_ns",), 0),
            ("phase", ("spans", 0, "label"), "unknown"),
        ):
            path = self.folder / f"{kind}-00000.json"
            saved = path.read_bytes()
            # Mutate a fresh private receipt, then restore it for the next case.
            raw = json.loads(saved)
            row = raw
            for key in route[:-1]:
                row = row[key]
            row[route[-1]] = value
            try:
                path.write_text(json.dumps(raw))
                with self.subTest(route=route), self.assertRaises(ValueError):
                    phase_energy.summarize(self.folder, 100)
            finally:
                path.write_bytes(saved)

    def test_insufficient_coverage(self):
        for error in ("gap", "frozen", "late", "early", "missing", "uncertain"):
            gpu, record = observer(0), example()
            rows = gpu["samples"]
            if error == "gap":
                del rows[240:246]
            elif error == "frozen":
                for row in rows:
                    row["mj"] = 10
            elif error == "early":
                del rows[-2:]
            elif error == "late":
                del rows[:2]
            elif error == "missing":
                record["spans"] = [s for s in record["spans"] if s["label"] != "adam"]
            else:
                record["end_ns"][1] += 200000000
                record.update(
                    phase_clock.calibration(
                        record["start_ns"], record["end_ns"], record["elapsed_ms"]
                    )
                )
            with self.subTest(error=error), self.assertRaises(ValueError):
                phase_energy.Telemetry(gpu, record)


if __name__ == "__main__":
    unittest.main()
