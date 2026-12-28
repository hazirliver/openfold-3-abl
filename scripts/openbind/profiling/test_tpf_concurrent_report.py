"""Exercise the paired start reader with isolated CPU fixtures."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_concurrent_prefix as fixture
from scripts.openbind.profiling import tpf_concurrent_report as reader

prefix = reader.prefix


def start(mode, job):
    with tempfile.TemporaryDirectory() as tmp, patch.object(fixture, "JOB", job):
        directory = Path(tmp)
        for i in range(8):
            (directory / f"rank-{i}").mkdir()
        fixture.fixture(directory, mode)
        data = dict(
            startup=prefix.gate.export(directory, job),
            build=prefix.build._read(directory / "joint-build.json"),
            job=job,
            build_job=prefix.prior.CAL,
            bundle_sha256=prefix.BUNDLE,
            helpers_sha256=prefix.HELPERS[mode],
            native_gradient_checks=6240,
            compiled_calls=1280,
            per_rank_update=fixture.old.prior()[1],
        )
        return prefix.collect(data, job, mode)


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(
            patch.object(prefix.prior, "pins", return_value=prefix.prior.pins())
        )
        cls.serial = start("serial", 10015)
        cls.concurrent = start("concurrent", 10016)

    def test_report(self):
        text = reader.report(self.serial, self.concurrent)
        self.assertIn("+17.550 s", text)
        self.assertIn("22.091", text)
        self.assertIn("32.849", text)
        self.assertIn("**within**", text)

    def test_install_tail(self):
        serial = self.serial["timing"]
        trial = self.concurrent["timing"].copy()
        trial["installed_s"] += 6.0
        trial["slowest_install_s"] += 8.0
        release, install = reader.charges(serial, trial)
        self.assertAlmostEqual(release, 17.55)
        self.assertAlmostEqual(install, 23.55)

    def test_seed_cutoffs(self):
        limits = [(42, 0, 0, 22), (43, 0, 0, 32)]
        self.assertEqual(
            reader.headroom(22, limits), "**within** budget for both seeds"
        )
        self.assertEqual(
            reader.headroom(23, limits), "**within** budget only for seed 43"
        )
        self.assertEqual(reader.headroom(33, limits), "**over** budget for both seeds")

    def test_bad_pair(self):
        with self.assertRaises(ValueError):
            reader.report(self.concurrent, self.serial)
        for change in (
            lambda r: r["timing"].update(wrapper_s=0),
            lambda r: r.update(world_size=7),
            lambda r: r["startup"]["ranks"][0].update(install=0),
            lambda r: r.update(helpers_sha256=prefix.HELPERS["serial"]),
            lambda r: r.update(extra=0),
        ):
            row = deepcopy(self.concurrent)
            change(row)
            with self.assertRaises(ValueError):
                reader.checked(row, "concurrent")
