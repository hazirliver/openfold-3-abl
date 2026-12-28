"""Exercise the counter reader without CUDA or profiler installations."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from scripts.openbind.profiling import residual_extract as report
from scripts.openbind.profiling.test_hopper_checks import stage
from scripts.openbind.profiling.test_hopper_extract import profiles
from scripts.openbind.profiling.test_residual_counters import example


def fixture(root):
    folder = stage(
        root, dict(job_id=99, experiment="residual-bf16", crop=768, records=[])
    )
    (root / "selection").write_text("residual-counters 768 worker-23")
    with (root / "hopper.sha256").open("a") as log:
        for name in (
            "residual_counters.py",
            "residual_counters.sh",
            "residual_extract.py",
            "hopper_checks.py",
            "hopper_extract.py",
            "norm_extract.py",
            "norm_counters.py",
        ):
            relative = "scripts/openbind/profiling/" + name
            (root / relative).write_text("PRIVATE")
            log.write(f"{report.trace.digest(root / relative)}  {relative}\n")
    (folder / "requested.txt").write_text(",".join(report.counters.METRICS))
    (folder / "ncu.version").write_text("Version 2025.3.2")
    (folder / "check.log").write_text(json.dumps(example()))
    for arm in report.ARMS:
        profiles(folder, arm, {})
        for tool in ("nsys", "ncu"):
            (folder / f"{arm}.{tool}.runs").write_text("start ok\n")
        with closing(sqlite3.connect(folder / f"{arm}.sqlite")) as db:
            if arm.endswith("-fused"):
                db.execute(
                    "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=22"
                )
                db.execute("UPDATE StringIds SET value='_residual' WHERE id=2")
                path = folder / f"{arm}.csv"
                path.write_text(
                    "\n".join(
                        path.read_text()
                        .replace("void elementwise_kernel<int>(int)", "_residual")
                        .splitlines()[:3]
                    )
                    + "\n"
                )
            else:
                db.execute(
                    "UPDATE NVTX_EVENTS SET text='forward' WHERE text='backward'"
                )
            db.commit()
    return folder


class ResidualReaderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = fixture(Path(tmp.name))

    def test_complete(self):
        data = report.extract(self.folder)
        for arm, values in data["profiles"].items():
            self.assertEqual(values["hbm_bytes"], 20 if arm.endswith("-fused") else 40)
        text = json.dumps(data)
        for token in ("PRIVATE", "worker-23", str(self.folder)):
            self.assertNotIn(token, text)

    def test_missing_phase(self):
        with closing(sqlite3.connect(self.folder / "dense-native.sqlite")) as db:
            db.execute("UPDATE NVTX_EVENTS SET text='backward' WHERE start>0")
            db.commit()
        with self.assertRaises(ValueError):
            report.extract(self.folder)

    def test_provenance(self):
        for name in (
            "requested.txt",
            "dense-fused.nsys.runs",
            "dense-native.ncu.runs",
            "check.log",
            "../selection",
            "../scripts/openbind/profiling/residual_counters.py",
        ):
            path = self.folder / name
            before = path.read_bytes()
            path.write_bytes(before + b"PRIVATE")
            with self.subTest(name), self.assertRaises(ValueError):
                report.extract(self.folder)
            path.write_bytes(before)
