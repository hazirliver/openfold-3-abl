"""Clock, energy, placement and trace failure cases with known ground truth."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import observations as obs
from scripts.openbind.profiling.verify_observations import energy


def sample(t):
    return dict(
        t=t,
        mj=1000 * (12 + t * 100),
        gpu=50,
        memory=20,
        used_gib=8,
        watts=100,
        temp=40 + t / 10,
        sm_mhz=1700,
        mem_mhz=2500,
        reasons=4 if t == 41 else 1,
        ticks=100 * t,
        idle=60 * t,
        read=t * 2**20,
        write=t * 2**19,
        ram_gib=60,
    )


def fixture():
    return dict(
        bounds=[[i + 200, i * 2 + 2] for i in range(201)],
        samples=[sample(i) for i in range(1, 405, 2)],
        device="fake",
        job="1",
        rank=0,
        local=0,
        node=0,
    )


class ObservationsTest(unittest.TestCase):
    def test_offsets_and_phases(self):
        record = fixture()
        (warm, timed), steps = obs.device(record, 8)
        self.assertEqual(len(steps), 200)
        self.assertAlmostEqual(warm["joules"], 4000)
        self.assertAlmostEqual(timed["joules"], 36000)
        self.assertAlmostEqual(
            energy(record["samples"], 402) - energy(record["samples"], 42),
            timed["joules"],
        )
        self.assertAlmostEqual(timed["temp"], 62.2)
        self.assertEqual(timed["cpu"], 40)
        self.assertEqual(timed["read_mib_s"], 1)
        self.assertEqual(steps[0]["write_mib_s"], 0.5)
        self.assertEqual(warm["reason_mask"], 5)
        total = obs.combine([timed] * 8, 180)
        self.assertAlmostEqual(total["j_update"], 1600)
        self.assertEqual(total["watts"], 100)

    def test_fail_closed(self):
        for change in (
            lambda r: r["samples"].pop(0),
            lambda r: r["samples"].pop(),
            lambda r: r["samples"][20].update(mj=1),
            lambda r: r["samples"][20].update(read=0),
            lambda r: r["samples"][0].update(watts=float("inf")),
            lambda r: r["samples"][19].update(memory=101),
            lambda r: r["bounds"].pop(20),
            lambda r: r["bounds"][1].__setitem__(1, 1),
            lambda r: r.update(node=2),
            lambda r: r["samples"].__delitem__(slice(1, 10)),
        ):
            record = fixture()
            change(record)
            with self.assertRaises(ValueError):
                obs.device(record, 8)

    def test_wrong_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "observations/native-1"
            folder.mkdir(parents=True)
            (folder / "gpu-00000.json").write_text(json.dumps(fixture()))
            with self.assertRaisesRegex(ValueError, "Wrong rank"):
                obs.training(
                    root,
                    dict(nodes=1, per_node=1),
                    "native-1",
                    dict(run="native-2"),
                    123,
                    None,
                )

    def test_trace(self):
        window = dict(
            wall_ms=10,
            gpu_busy_ms=7,
            no_recorded_activity_ms=3,
            nccl_without_other_activity_ms=1,
            activity={"nccl": {"busy_ms": 3}},
            host={"wait": {"without_recorded_gpu_ms": 2}},
        )
        report = dict(
            rank=8,
            warnings=[],
            requested_steps=[233, 237],
            windows={str(s): window for s in range(233, 238)},
            coverage={"attributed_records": 1},
            kernels={"x": dict(ms=1, calls=1)},
        )
        summary = obs.trace_summary(report, 8)
        self.assertEqual(summary["busy"], 70)
        self.assertEqual(summary["overlap"], 2)
        self.assertEqual(summary["wait"], 2)
        with self.assertRaises(ValueError):
            obs.trace_summary(report, 0)
        window["gpu_busy_ms"] = 11
        with self.assertRaises(ValueError):
            obs.trace_summary(report, 8)
