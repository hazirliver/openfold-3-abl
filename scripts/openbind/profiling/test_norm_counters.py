"""Offline N05 profiler fixtures. No CUDA or Nsight installation required."""

import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, closing
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import norm_counters, norm_extract

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "docs/research/profiling/hopper-20261225/pair-grad-768.json"


def launches(folder, arm):
    up = (
        "vectorized_elementwise_kernel",
        "direct_copy_kernel_cuda(BFloat16)",
        36864,
        128,
    )
    reduction = ("reduce_kernel", "private", 1, 32)
    kernels = [("_forward", "forward", 147456, 128)]
    if arm == "direct":
        kernels.extend(
            [
                up,
                up,
                ("layer_norm_grad_input_kernel_vectorized", "dx", 589824, 128),
                ("GammaBetaBackwardCUDAKernelTemplate", "partial", 4, 32),
                reduction,
                reduction,
                (
                    "vectorized_elementwise_kernel",
                    "bfloat16_copy_kernel_cuda(float)",
                    36864,
                    128,
                ),
            ]
        )
    else:
        kernels.extend(
            [("_backward", "grad", 2048, 128), ("_affine", "affine", 32, 256)]
        )
    with (
        closing(sqlite3.connect(folder / f"{arm}.sqlite")) as db,
        (folder / f"{arm}.csv").open("w", newline="") as csv_file,
    ):
        db.executescript("""
            CREATE TABLE META_DATA_CAPTURE(name, value);
            INSERT INTO META_DATA_CAPTURE VALUES ('PROCESS_0:ARGUMENT_1','--profile');
            CREATE TABLE META_DATA_EXPORT(name, value);
            INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_PRODUCT_VERSION','2025.3.2');
            CREATE TABLE StringIds(id, value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                deviceId,globalPid,correlationId,demangledName,shortName,mangledName,
                gridX,gridY,gridZ,blockX,blockY,blockZ,start,end);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(correlationId,globalTid,start);
            CREATE TABLE NVTX_EVENTS(start,end,text);
            INSERT INTO NVTX_EVENTS VALUES (0,10,'forward'),(10,100,'backward');
        """)
        db.execute(
            "INSERT INTO META_DATA_CAPTURE VALUES('PROCESS_0:ARGUMENT_2',?)", (arm,)
        )
        if arm == "direct":
            db.executescript("""
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(
                    globalPid, correlationId, bytes, value, start, end);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES
                    (0,17,4,0,5100,5200), (0,18,4,0,6100,6200);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (17,2,50),(18,2,60);
            """)
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "ID",
                "Host Name",
                "Grid Size",
                "Block Size",
                "Kernel Name",
                *norm_extract.METRICS,
            ]
        )
        writer.writerow(["", "", "", "", "", "byte", "%", "byte", "%"])
        for i, (name, signature, grid, threads) in enumerate(kernels):
            key = i * 3
            db.executemany(
                "INSERT INTO StringIds VALUES (?,?)",
                [(key, signature), (key + 1, name), (key + 2, "PRIVATE-" + signature)],
            )
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL "
                "VALUES (0,0,?,?,?,?,?,1,1,?,1,1,?,?)",
                (i, key, key + 1, key + 2, grid, threads, 1000 * i, 1000 * (i + 1)),
            )
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)",
                (i, 1 if i == 0 else 2, i * 10 + 1),
            )
            writer.writerow(
                [
                    i,
                    "PRIVATE",
                    f"({grid}, 1, 1)",
                    f"({threads}, 1, 1)",
                    name,
                    "1,024",
                    80,
                    2048,
                    42,
                ]
            )
        db.commit()
    for suffix in ("nsys-rep", "ncu-rep", "nsys.log", "ncu.log"):
        (folder / f"{arm}.{suffix}").write_text("PRIVATE")
    (folder / f"{arm}.nsys.runs").write_text("start ok\n")
    (folder / f"{arm}.ncu.runs").write_text("start ok\n" * 3)


def stage(root):
    folder = root / "results-12"
    folder.mkdir()
    (root / "id").write_text("12\n")
    (root / "selection").write_text("norm-counters 8181 worker-2\n")
    (root / "job.log").write_text(
        "PRIVATE\nNVIDIA H100 80GB HBM3, 580.173.02, 700.00 W\n"
    )
    (folder / "verified").touch()
    archived = json.loads(ARCHIVE.read_text())
    (folder / "input.sha256").write_text(archived["input_sha256"])
    (folder / "check.log").write_text("PRIVATE\n" + json.dumps(archived["records"][0]))
    (folder / "ncu.version").write_text("Version 2025.3.1.0\n")
    metrics = (
        (HERE / "norm_counters.sh").read_text().split("metrics=")[1].splitlines()[0]
    )
    (folder / "requested.txt").write_text(metrics)
    with (root / "hopper.sha256").open("w") as manifest:
        files = [
            "pyproject.toml",
            "openfold3/__init__.py",
            "scripts/openbind/turbo.py",
            *(
                "scripts/openbind/profiling/" + name
                for name in (
                    "hopper.sbatch",
                    "hopper_checks.py",
                    "hopper_extract.py",
                    "pair_norm.py",
                    "norm_extract.py",
                    *norm_extract.PINNED,
                )
            ),
        ]
        for name in files:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.startswith("scripts/openbind/profiling/"):
                path.write_bytes((HERE / path.name).read_bytes())
            else:
                path.write_text("PRIVATE")
            manifest.write(f"{norm_extract.trace.digest(path)}  {name}\n")
    for arm in ("direct", "grad"):
        launches(folder, arm)
    return folder


class TestNormCounters(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = stage(self.root)

    def exported(self):
        return subprocess.run(
            [sys.executable, "-B", "-", self.folder.name],
            cwd=self.root,
            input=(HERE / "norm_extract.py").read_bytes(),
            capture_output=True,
        )

    def test_staged_roundtrip(self):
        subprocess.run(["bash", "-n", str(HERE / "norm_counters.sh")], check=True)
        result = self.exported()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertNotIn(b"PRIVATE", result.stdout)
        self.assertNotIn(b"worker-2", result.stdout)
        self.assertNotIn(str(self.root).encode(), result.stdout)
        self.assertEqual(data["capture_job"], 8181)
        self.assertEqual(data["timings"]["pairs"], 20)
        for arm, count in (("direct", 7), ("grad", 2)):
            profile = data["profiles"][arm]
            self.assertEqual(profile["application_runs"], dict(nsys=1, ncu=3))
            self.assertEqual(
                profile["backward_zero_fills"]["logical_bytes"],
                8 if arm == "direct" else 0,
            )
            self.assertEqual(
                profile["phases"]["backward"],
                dict(
                    launches=count,
                    hbm_bytes=1024 * count,
                    l2_bytes=2048 * count,
                    summed_nsys_us=float(count),
                ),
            )
            self.assertEqual(profile["phases"]["forward"]["launches"], 1)
        self.assertEqual(
            data["profiles"]["direct"]["entries"][-1]["role"], "dx_to_bf16"
        )
        self.assertEqual(
            data["profiles"]["grad"]["entries"][-1]["role"], "affine_reduce"
        )

    def test_generic_upcast_requires_pinned_symbol_and_geometry(self):
        _, kernels = norm_extract.trace.launches(
            self.folder / "direct.sqlite", "direct"
        )
        symbol = "generic-cast"
        for i in (1, 2):
            kernels[i] = (
                kernels[i][0],
                "direct_copy_kernel_cuda LoadWithCast StoreWithCast",
                "unrolled_elementwise_kernel",
                symbol,
                147456,
                *kernels[i][5:],
            )
        with self.assertRaises(ValueError):
            norm_extract.roles(kernels, "direct")
        digest = hashlib.sha256(symbol.encode()).hexdigest()
        with patch.object(norm_extract, "CAST_SYMBOL", digest):
            self.assertEqual(norm_extract.roles(kernels, "direct")[1], "dy_to_fp32")
            for i in (1, 2):
                kernels[i] = (*kernels[i][:4], 4096, *kernels[i][5:])
            with self.assertRaises(ValueError):
                norm_extract.roles(kernels, "direct")

    def test_profile_integrity(self):
        for name, old, new in (
            ("../selection", "8181", "8180"),
            ("../job.log", "H100", "H200"),
            ("input.sha256", "3b84", "bbbb"),
            ("requested.txt", norm_extract.OCC, "PRIVATE"),
            ("grad.ncu.runs", "start ok", "start"),
            ("direct.ncu.runs", "start ok", "start ok\n" * 9),
            ("grad.csv", "2048, 1, 1", "2049, 1, 1"),
            ("grad.csv", "_affine", "_other"),
            ("grad.csv", "80,2048", "n/a,2048"),
            ("direct.csv", "1,024", "nan"),
            ("direct.csv", "0,PRIVATE", "1,PRIVATE"),
            ("direct.csv", "reduce_kernel", "other"),
        ):
            path = self.folder / name
            contents = path.read_text()
            self.assertIn(old, contents)
            path.write_text(contents.replace(old, new, 1))
            with self.subTest(name=name, new=new), self.assertRaises(ValueError):
                norm_extract.extract(self.folder)
            path.write_text(contents)

    def test_timing_checks(self):
        for mutate in (
            lambda r: r.update(private="PRIVATE"),
            lambda r: r.update(within_tolerance=False),
            lambda r: r.update(median_paired_speedup=1.0),
            lambda r: r["relative_l2"].update(input=1e-3),
            lambda r: r["samples"][0].update(first=1),
            lambda r: r["samples"][0]["grad"].update(forward_ms=42),
            lambda r: r["medians"]["direct"].update(backward_ms=0.1),
            lambda r: r["samples"].pop(),
        ):
            row = json.loads(ARCHIVE.read_text())["records"][0]
            mutate(row)
            with self.assertRaises(ValueError):
                norm_extract.timings(row)

    def test_missing_launch_and_transfer(self):
        for sql in (
            "UPDATE StringIds SET value='PRIVATE' WHERE value LIKE 'direct_copy%'",
            "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=2",
            "INSERT INTO NVTX_EVENTS VALUES (10,100,'backward')",
            "UPDATE CUPTI_ACTIVITY_KIND_MEMSET SET bytes=4096",
            "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(bytes); "
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1)",
        ):
            path = self.folder / "direct.sqlite"
            clean = path.read_bytes()
            with closing(sqlite3.connect(path)) as db:
                db.executescript(sql)
                db.commit()
            with self.subTest(sql), self.assertRaises(ValueError):
                norm_extract.extract(self.folder)
            path.write_bytes(clean)

    def test_source_and_privacy(self):
        path = self.root / "scripts/openbind/profiling/norm_counters.sh"
        digest = norm_extract.trace.digest
        old = digest(path)
        path.write_text("PRIVATE")
        manifest = self.root / "hopper.sha256"
        manifest.write_text(manifest.read_text().replace(old, digest(path)))
        result = self.exported()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertEqual(result.stderr, b"Norm counter verification failed\n")

    def test_replay_cap(self):
        with chdir(self.root):
            for _ in range(8):
                path = norm_counters.begin("direct", "ncu")
                with path.open("a") as f:
                    f.write("ok\n")
            with self.assertRaises(RuntimeError):
                norm_counters.begin("direct", "ncu")
            norm_counters.begin("grad", "ncu")
            with self.assertRaises(RuntimeError):
                norm_counters.begin("grad", "ncu")


if __name__ == "__main__":
    unittest.main()
