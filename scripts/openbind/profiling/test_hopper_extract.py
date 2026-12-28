"""Exercise the private-stage extractor with synthetic traces and fake identifiers."""

import csv
import json
import math
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from scripts.openbind.profiling import hopper_extract as extract


def fixture():
    case = dict(
        crop=384,
        step=236,
        relative_l2=dict(output=0.004, dq=0.005, dk=0.006, dv=0.007, dbias=0.008),
    )
    events = [
        dict(arm=arm, median_ms=[1, 2, 3], samples_ms=[[1, 2, 3] for _ in range(20)])
        for arm in extract.ARMS
    ]
    return case, events


def profiles(folder, arm, case):
    check = json.dumps(case) + "\n"
    (folder / f"{arm}.nsys.log").write_text(check)
    (folder / f"{arm}.ncu.log").write_text(check + "test - 11 passes\n" * 2)
    for suffix in ("nsys-rep", "ncu-rep", "sass"):
        (folder / f"{arm}.{suffix}").write_text("PRIVATE")
    with closing(sqlite3.connect(folder / f"{arm}.sqlite")) as db:
        db.executescript("""
        CREATE TABLE META_DATA_CAPTURE(name, value);
        INSERT INTO META_DATA_CAPTURE VALUES ('PROCESS_0:ARGUMENT_0','--profile');
        CREATE TABLE META_DATA_EXPORT(name, value);
        INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_PRODUCT_VERSION','2025.3.2');
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES
            (1, 'PRIVATE'), (2, 'elementwise_kernel'), (3, 'PRIVATE');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            deviceId, globalPid, correlationId, demangledName, shortName,
            mangledName, gridX, gridY, gridZ, blockX, blockY, blockZ, start, end);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (0, 0, 21, 1, 2, 3, 8, 1, 1, 32, 1, 1, 500, 1500),
            (0, 0, 22, 1, 2, 3, 9, 1, 1, 64, 1, 1, 2100, 4100);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(correlationId, globalTid, start);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (21, 1, 4), (22, 2, 16);
        CREATE TABLE NVTX_EVENTS(start, end, text);
        INSERT INTO NVTX_EVENTS VALUES (0, 10, 'forward'), (10, 20, 'backward');
        """)
        db.execute(
            "INSERT INTO META_DATA_CAPTURE VALUES('PROCESS_0:ARGUMENT_1',?)", (arm,)
        )
        db.commit()
    with (folder / f"{arm}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "ID",
                "Host Name",
                "Grid Size",
                "Block Size",
                "Kernel Name",
                *extract.METRICS,
            ]
        )
        writer.writerow([""] * (5 + len(extract.METRICS)))
        for i in range(2):
            writer.writerow(
                [
                    i,
                    "PRIVATE",
                    f"({8 + i}, 1, 1)",
                    f"({32 * (i + 1)}, 1, 1)",
                    "void elementwise_kernel<int>(int)",
                    *([20] * len(extract.METRICS)),
                ]
            )


def prepare(root):
    folder = root / "results-12"
    folder.mkdir()
    (folder / "verified").touch()
    (folder / "input.sha256").write_text("a" * 64)
    (folder / "requested.txt").write_text(",".join(extract.METRICS))
    (root / "id").write_text("12\n")
    (root / "selection").write_text("attention 7 worker-2\n")
    (root / "job.log").write_text("NVIDIA H100 80GB HBM3, 580.173.02, 700.00 W\n")
    tools = root / "scripts/openbind/profiling"
    tools.mkdir(parents=True)
    with (root / "hopper.sha256").open("w") as out:
        for name in ("hopper.sbatch", "hopper_attention.py"):
            path = tools / name
            path.write_bytes((Path(__file__).parent / name).read_bytes())
            out.write(f"{extract.digest(path)}  {path.relative_to(root)}\n")
    case, events = fixture()
    (folder / "check.log").write_text("\n".join(json.dumps(x) for x in [case, *events]))
    for arm in extract.ARMS:
        profiles(folder, arm, case)
    return folder


class TestHopperExtract(unittest.TestCase):
    def test_verified_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = prepare(Path(tmp))
            data = extract.extract(folder)
            self.assertEqual(data["job_id"], 12)
            self.assertEqual(data["capture_job"], 7)
            self.assertEqual(data["shape"], [1, 384, 384, 4, 32])
            self.assertEqual(data["acquisition"]["power_limit_w"], 700)
            for arm in extract.ARMS:
                p = data["profiles"][arm]
                self.assertEqual(p["summed_us"], {"forward": 1.0, "backward": 2.0})
                self.assertEqual(p["entries"][1]["geometry"], (9, 1, 1, 64, 1, 1))
                self.assertEqual(p["entries"][0]["passes"], 11)
                self.assertEqual(data["timings"][arm]["median_ms"], [1, 2, 3])
            clean = json.dumps(data)
            for needle in ("PRIVATE", "worker-2", str(tmp)):
                self.assertNotIn(needle, clean)

    def test_event_integrity(self):
        for mutate in (
            lambda r: r.pop(),
            lambda r: r[0]["samples_ms"].pop(),
            lambda r: r[1]["median_ms"].__setitem__(0, 3),
            lambda r: r[1]["samples_ms"][13].__setitem__(0, math.nan),
            lambda r: r[1]["samples_ms"][4].__setitem__(2, 5),
        ):
            _, records = fixture()
            mutate(records)
            with self.assertRaises(ValueError):
                extract.events(records)

    def test_replay_checks(self):
        for mutate in (
            lambda c: c.update(step=237),
            lambda c: c.update(crop=512),
            lambda c: c["relative_l2"].pop("dbias"),
            lambda c: c["relative_l2"].update(dq=0.051),
            lambda c: c["relative_l2"].update(dk=math.inf),
        ):
            case, _ = fixture()
            mutate(case)
            with self.assertRaises(ValueError):
                extract.logs(json.dumps(case))

    def test_invalid_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = prepare(Path(tmp))
            for name, before, after in (
                ("turbo.csv", "0,PRIVATE", "1,PRIVATE"),
                ("cueq.csv", "(8, 1, 1)", "(9, 1, 1)"),
                ("cueq.csv", "(64, 1, 1)", "(32, 1, 1)"),
                ("turbo.csv", "elementwise_kernel", "vectorized_elementwise_kernel"),
                ("cueq.csv", "20,20", "nan,20"),
                ("cueq.ncu.log", "11 passes", "missing"),
                ("turbo.nsys.log", "384", "640"),
                ("input.sha256", "aa", "zz"),
            ):
                path = folder / name
                saved = path.read_text()
                path.write_text(saved.replace(before, after, 1))
                with (
                    self.subTest(name=name, before=before),
                    self.assertRaises(ValueError),
                ):
                    extract.extract(folder)
                path.write_text(saved)
            (folder / "verified").unlink()
            with self.assertRaisesRegex(ValueError, "completion"):
                extract.extract(folder)

    def test_mismatched_phase_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = prepare(Path(tmp))
            with closing(sqlite3.connect(folder / "turbo.sqlite")) as db:
                db.execute("INSERT INTO NVTX_EVENTS VALUES (0, 10, 'forward')")
                db.commit()
            with self.assertRaisesRegex(ValueError, "launch mapping"):
                extract.extract(folder)

    def test_changed_timing_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = prepare(root)
            path = root / "scripts/openbind/profiling/hopper_attention.py"
            old = extract.digest(path)
            path.write_text("for i in range(20): pass")
            receipt = root / "hopper.sha256"
            receipt.write_text(receipt.read_text().replace(old, extract.digest(path)))
            with self.assertRaisesRegex(ValueError, "timing protocol"):
                extract.extract(folder)
