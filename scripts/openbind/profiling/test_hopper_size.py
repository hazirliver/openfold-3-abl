"""Check rank migration, queue propagation and the archived shape join."""

import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import hopper_queue, hopper_size
from scripts.openbind.profiling.test_hopper_checks import loss_compile
from scripts.openbind.profiling.test_hopper_interval import marker


def fixture():
    report = marker("markers")
    schedule = list(map(int, hopper_size.SCHEDULES[42][20:]))
    control = dict(backend="cueq", crop=384, recycles=schedule, valid=[800] * 180)
    report["summary"]["valid_tokens"] = sum(control["valid"])
    dims = {}
    for name, stop in (("S01", 245), ("S06", 330)):
        dims[name] = [
            {
                str(i): dict(
                    counts=dict(token_mask=100, atom_mask=4401),
                    dims=dict(atom_mask=[4401]),
                )
                for i in range(221, stop)
            }
            for _ in range(8)
        ]
    for i, entry in enumerate(report["timeline"].values()):
        for row in entry["ranks"]:
            # Constant 240 ms updates, worker starts eight draws ahead.
            row.update(
                cycles=schedule[i] + 1,
                wait=[0, 3],
                loss=[80, 90 + i / 100],
                backward=[92, 120 + i / 100],
                worker=dict(
                    create_all_features=[-1917, -1817],
                    create_msa_features=[-1917, -1827],
                    collate=[-1817, -1807],
                ),
            )
    return dims, control, report


def panel_fixture(complete=False):
    dims, control, report = fixture()
    shapes = dims["S01"]
    panel = dict(
        mode="nsys",
        backend="cueq",
        crop=384,
        rank=0,
        first=232,
        last=238,
        stop=244,
        valid=control["valid"][:24],
        recycles=control["recycles"][:24],
    )
    timeline = {str(s): report["timeline"][str(s)] for s in hopper_size.RETAINED}
    for rank, batch in enumerate(shapes):
        for step, item in batch.items():
            item["dims"].update(
                msa=[1, 384], msa_mask=[1, 384], template_restype=[4, 384]
            )
            if step not in timeline and rank == 7:
                # Only unobserved updates have a 4x work ratio in this fixture.
                item["counts"]["atom_mask"] *= 2
                item["dims"]["atom_mask"][0] *= 2
            row = report["timeline"][step]["ranks"][rank]
            row["sample"] = item["counts"].copy()
    if complete:
        full = {
            str(s): hopper_size.hopper_windows.project(report["timeline"][str(s)])
            for s in hopper_size.PREFIX
        }
        return shapes, panel, timeline, deepcopy(full)
    return shapes, panel, timeline


class SizeTest(unittest.TestCase):
    def test_paired_compiler_anchors(self):
        for size in hopper_size.ANCHORS:
            probe = hopper_size.compiler(loss_compile(size), size)
            # Difference of medians is 8 ms. The paired median is 6.5 ms.
            self.assertEqual(probe.saving, 6.5)
            self.assertEqual(probe.normalized, 6.5 * (4401 / size) ** 2)
            self.assertEqual(probe.cold_ms, 294.5)
            self.assertEqual(probe.payback(probe.saving), 46)
            self.assertEqual(probe.stock_peak - probe.compiled_peak, 16)

    def test_reject_failed_or_corrupt_compiler_probe(self):
        source = loss_compile(4401)
        for mode in ("numerical", "median", "atoms", "graph", "rng"):
            probe = deepcopy(source)
            rows = probe["records"]
            if mode == "numerical":
                rows[3].update(grad_l2=0.01, within_tolerance=False)
                rows[-1]["within_tolerance"] = False
                # Integrity alone is insufficient to use this observation.
                hopper_size.hopper_checks.loss_compile(rows, 4401)
            if mode == "median":
                rows[-1]["median_vs_stock_ms"] += 1
            if mode == "atoms":
                probe["atoms"] = 14388
            if mode == "graph":
                rows[1]["graphs"] = 2
            if mode == "rng":
                rows[-2]["rng_equal"] = False
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                hopper_size.compiler(probe, 4401)

    def test_prefix_bounds_use_only_known_arrivals(self):
        observed, sizes = hopper_size.profile("S01", *panel_fixture())
        self.assertEqual(tuple(observed), hopper_size.RETAINED)
        self.assertEqual(len(sizes), 24)
        # Eight known 2 ms advances plus 16 advances in [2, 8] ms.
        self.assertEqual(hopper_size.prefix_bounds(observed, sizes, 2), (2, 6))
        for _, batch in observed.values():
            batch[7] *= 2
        # The new last moves to rank 6 on the eight observed updates.
        self.assertEqual(hopper_size.raw(observed.values(), 2), (8, 4, 8))
        self.assertEqual(
            hopper_size.prefix_bounds(observed, sizes, 2), (64 / 24, 160 / 24)
        )

    def test_profile_join_guards(self):
        source = panel_fixture()
        for field in (
            "width",
            "counts",
            "valid",
            "panel",
            "schedule",
            "missing",
            "arrival",
            "late",
            "rank",
            "sample",
            "cycles",
            "backward",
        ):
            shapes, panel, timeline = deepcopy(source)
            row = timeline["232"]["ranks"][1]
            if field == "width":
                shapes[2]["244"]["dims"]["msa"][1] = 768
            if field == "counts":
                shapes[2]["244"]["counts"]["atom_mask"] += 1
            if field == "valid":
                panel["valid"][0] -= 1
            if field == "panel":
                panel["crop"] = 640
            if field == "schedule":
                panel["recycles"][-1] += 1
            if field == "missing":
                del timeline["242"]
            if field == "arrival":
                row["arrival"] += 1
            if field == "late":
                timeline["232"]["late"] = 2
            if field == "rank":
                row["rank"] = 0
            if field == "sample":
                row["sample"]["atom_mask"] += 1
            if field == "cycles":
                row["cycles"] += 1
            if field == "backward":
                row["backward"][1] = 201
            with self.subTest(field=field), self.assertRaises(ValueError):
                hopper_size.profile("S01", shapes, panel, timeline)

    def test_complete_join(self):
        source = panel_fixture(complete=True)
        windows, _ = hopper_size.profile("S01", *source)
        self.assertEqual(tuple(windows), tuple(hopper_size.PREFIX))
        # On the added 16 updates, shortening rank 7 by 8 ms moves the
        # maximum to rank 6 for an effective gain of only 4 ms.
        self.assertEqual(hopper_size.raw(windows.values(), 2), (6, 80 / 24, 16))
        for field in (
            "missing",
            "original",
            "retained",
            "sample",
            "cycle",
            "order",
            "extra",
        ):
            shapes, panel, timeline, full = deepcopy(source)
            row = full["244"]["ranks"][2]
            if field == "missing":
                del full["244"]
            if field == "original":
                timeline["232"]["ranks"][2]["loss"][0] -= 0.1
            if field == "retained":
                full["242"]["ranks"][2]["backward"][0] += 0.1
            if field == "sample":
                row["sample"]["atom_mask"] += 1
            if field == "cycle":
                row["cycles"] += 1
            if field == "order":
                row["backward"][1] = 201
            if field == "extra":
                row["identifier"] = "private"
            with self.subTest(field=field), self.assertRaises(ValueError):
                hopper_size.profile("S01", shapes, panel, timeline, full)

    def test_last_rank_changes(self):
        windows = hopper_size.join(*fixture())
        for _, sizes in windows:
            sizes[7] *= 2
        # Original last arrives at 202 and saves 8 ms. Its peer arrives at
        # 200 and saves 2 ms. Their new maximum is 198.
        self.assertEqual(hopper_size.raw(windows, 2), (8, 4, 109))
        self.assertEqual(hopper_size.queued(windows, 2, 8), 4)

    def test_same_recurrence_as_queue_reader(self):
        dims, control, report = fixture()
        for blocked in (False, True):
            if blocked:
                for entry in report["timeline"].values():
                    for row in entry["ranks"]:
                        row["worker"].update(
                            create_all_features=[-120, -10],
                            create_msa_features=[-120, -12],
                            collate=[-10, 1],
                        )
            prefix = hopper_size.join(dims, control, report)
            full = [
                (entry["ranks"], [4401] * 8) for entry in report["timeline"].values()
            ]
            self.assertEqual(
                hopper_size.queued(prefix, 10, 8), 10 / 109 if blocked else 10
            )
            for depth in (8, 12):
                expected = hopper_queue.simulate(
                    report["timeline"], depth, before_ms=10, reference_depth=8
                )
                self.assertEqual(hopper_size.queued(full, 10, depth), expected)

    def test_unmatched_inputs(self):
        for field in ("overlap", "shape", "schedule", "rank", "tokens", "phase"):
            dims, control, report = fixture()
            if field == "overlap":
                dims["S01"][7]["221"]["dims"]["atom_mask"] = [42]
            if field == "shape":
                del dims["S06"][0]["329"]
            if field == "schedule":
                for row in report["timeline"]["400"]["ranks"]:
                    row["cycles"] = row["cycles"] % 4 + 1
            if field == "rank":
                report["timeline"]["221"]["ranks"].reverse()
            if field == "tokens":
                control["valid"][0] += 1
                control["valid"][1] -= 1
            if field == "phase":
                report["timeline"]["250"]["ranks"][3]["loss"][1] = 101
            with self.subTest(field=field), self.assertRaises(ValueError):
                hopper_size.join(dims, control, report)

    @unittest.skipUnless(
        (hopper_size.ROOT / "hopper-20261225/msa-readinto-ipc.json").is_file(),
        "Archived traces unavailable",
    )
    def test_archive(self):
        text = subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(Path(hopper_size.__file__)),
                "--target-ms",
                "90",
            ],
            text=True,
        )
        self.assertIn("872 rank updates", text)
        self.assertIn("0.714", text)
        self.assertIn("0.946", text)
        self.assertIn("66.69 | 54.27 | 53.78 | 4/109 | 22.71 | 37.51", text)
        self.assertIn("128.05 | 120.65 | 12/109 | 51.89 | 77.82", text)
        self.assertIn("192.44 | 156.60 | 145.80 | 15/109 | 63.17 | 93.31", text)
        self.assertIn("183.02 | 148.94 | 139.07 | 14/109 | 60.14 | 89.16", text)
        self.assertIn("58.45 | 58.40 | 304", text)
        self.assertIn("22,906.6 | 6,718.0 | 16,188.6", text)
        self.assertIn("relative audit path", text)
        self.assertIn("timing evidence only", text)
        if (hopper_size.ROOT / "hopper-20261225/arrival-windows.json").is_file():
            self.assertIn("S01 | 4,401 | 175.99 | 142.65 | 134.58 | 2/24", text)
            self.assertIn("S04 | 14,388 | 481.15 | 433.63 | 405.86 | 4/24", text)
            self.assertIn("S05 | 4,401 | 832.81 | 695.99 | 686.84 | 2/24", text)
            self.assertIn("598.86 | 1956.10 | 90", text)
            self.assertIn("12.4%–12.5%", text)
            self.assertNotIn("24-update bounds", text)
        self.assertIn("14,388 at update 244", text)
        self.assertNotIn("Assume 60 ms", text)
        record = json.loads(
            (hopper_size.ROOT / "hopper-20261225/loss-reuse-4401.json").read_bytes()
        )
        record["records"][-1]["median_saved_ms"] += 1
        with self.assertRaises(ValueError):
            hopper_size.replay(record)

    @unittest.skipUnless(
        (hopper_size.ROOT / "hopper-20261225/msa-readinto-ipc.json").is_file(),
        "Archived traces unavailable",
    )
    def test_original_archive_without_reexport(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = "h100-20261223"
            (root / original).symlink_to(
                hopper_size.ROOT / original, target_is_directory=True
            )
            latest = root / "hopper-20261225"
            latest.mkdir()
            for name in (
                "msa-readinto-ipc",
                "loss-reuse-4401",
                "loss-compile-4401",
                "loss-compile-14388",
            ):
                path = latest / f"{name}.json"
                path.symlink_to(hopper_size.ROOT / latest.name / path.name)
            text = subprocess.check_output(
                [sys.executable, "-B", hopper_size.__file__, "--root", root], text=True
            )
            self.assertIn("S01 | 4,401 | 175.99 | 175.99 | 0/8", text)
            self.assertIn("S04 | 14,388 | 481.15 | 481.15 | 0/8", text)
            self.assertIn("S05 | 4,401 | 858.29 | 832.81 | 1/8", text)
            self.assertIn("281.22–680.35", text)
            self.assertNotIn("complete re-export", text)
