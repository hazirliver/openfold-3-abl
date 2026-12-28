"""Reject receipts that cannot certify a fresh-process replay."""

import json
import unittest
from copy import deepcopy

from scripts.openbind.profiling import check_compile_handoff as subject


def receipt(n):
    base = subject.base
    gpu = n == base.ATOMS
    runs = []
    for mode in subject.ORDER:
        checks = []
        for h in subject.heights(n):
            timing = (
                dict(forward_ms=15.0, backward_ms=8.0, wall_ms=23.0, extra_peak_mib=1.5)
                if gpu
                else {}
            )
            checks.append(
                dict(
                    height=h,
                    calls=32,
                    masked=h == 73,
                    seconds=0.05,
                    fixture=f"{h:064x}",
                    digest=f"{h + 1:064x}",
                    timing=timing,
                    **dict.fromkeys(base.ERRORS, 0.0 if h == 73 else 1e-7),
                )
            )
        runs.append(
            dict(
                mode=mode,
                captures=int(mode == "build"),
                process_s=2.0,
                bind_s=1.0,
                artifact_bytes=4096,
                digest="b" * 64,
                source="e" * 64,
                detached_rejected=True,
                files_before=4 if mode == "shared" else 0,
                files_bound=4,
                files_first=4,
                files_after=4,
                bind_counts=subject._counts({}),
                first_counts=subject._counts({}),
                later_counts=subject._counts({}),
                checks=checks,
            )
        )
    return dict(n=n, device=base.GPU if gpu else "cpu", torch=base.TORCH, runs=runs)


class Handoff(unittest.TestCase):
    def test_devices(self):
        for n in (117, subject.base.ATOMS):
            value = receipt(n)
            self.assertEqual(subject.validate(value, n), value)
            with self.assertRaises(ValueError):
                subject.validate(value, 117 if n != 117 else subject.base.ATOMS)

    def reject(self, path, value, n=117):
        sample = receipt(n)
        obj = sample["runs"]
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = value
        with self.subTest(path=path, value=value), self.assertRaises(ValueError):
            subject.validate(sample, n)

    def test_arms(self):
        for key, value in (
            ("mode", "shared"),
            ("detached_rejected", 1),
            ("captures", False),
            ("captures", 1),
            ("bind_s", float("nan")),
            ("process_s", 1.05),
            ("artifact_bytes", 4097),
            ("files_before", 1),
            ("files_first", -1),
            ("source", "a" * 64),
            ("digest", "c" * 64),
            ("path", "/tmp"),
        ):
            self.reject([2, key], value)
        self.reject([0, "files_after"], 8)
        self.reject([0, "bind_counts", "fx_hit"], False)
        self.reject([1, "first_counts", "async_compile_cache_hit"], -1)
        self.reject([2, "later_counts", "fx_miss"], 1.0)

    def test_replay(self):
        for key, value in (
            ("height", 117),
            ("calls", 31),
            ("masked", 0),
            ("seconds", float("inf")),
            ("timing", {"wall_ms": 1.0}),
            ("digest", "d" * 64),
            ("fixture", "e" * 64),
            ("loss_l2", 1e-4),
            ("grad_max_abs", 0.0),
            ("extra", True),
        ):
            self.reject([2, "checks", 2, key], value)
        rows = receipt(117)
        for row in rows["runs"]:
            row["checks"][3]["grad_max_abs"] = 1e-12
        with self.assertRaises(ValueError):
            subject.validate(rows, 117)

    def test_repeat(self):
        original = receipt(117)
        for k, v in (("fixture", "f" * 64), ("digest", "a" * 64), ("grad_l2", 1e-8)):
            rows = deepcopy(original)
            for row in rows["runs"]:
                row["checks"][1][k] = v
            with self.assertRaises(ValueError):
                subject.validate(rows, 117)

    def test_hopper_clocks(self):
        self.reject([0, "checks", 1, "timing", "wall_ms"], 24.0, subject.base.ATOMS)
        self.reject([1, "checks", 0, "seconds"], 0.022, subject.base.ATOMS)

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            json.loads('{"n":117,"n":117}', object_pairs_hook=subject._unique)
