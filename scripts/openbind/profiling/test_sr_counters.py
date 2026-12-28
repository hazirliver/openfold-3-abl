"""Synthetic NCU exports and a shell rehearsal without launching a profiler."""

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import sr_counters as sr

HERE = Path(__file__).resolve().parent


def proof(arm):
    return dict(
        input_sha256=sr.INPUT,
        crop=768,
        step=236,
        tpf="0.1.3.post1",
        torch="2.10.0+cu128",
        gpu=sr.GPU,
        profile=arm,
        rng_unchanged=True,
        scratch_words=[65, 68],
        sr_dispatch_verified=["wheel", "stock", "banks"],
        exact_bitwise_parity=["output", "dq", "dk", "dv", "dbias"],
        build=dict(
            arch="sm_90a",
            nvcc="13.0.88",
            cxx11_abi=True,
            source_sha256=sr.SOURCES.copy(),
            binary_sha256=dict(wheel=sr.WHEEL, stock="1" * 64, banks="2" * 64),
        ),
    )


def make_csv(folder, arm, *, change=None, count=4, dynamic=True):
    with (folder / f"{arm}.csv").open("w", newline="") as stream:
        base = ["ID", "Kernel Name", "Grid Size", "Block Size", "Host Name"]
        fields = base + list(sr.METRICS.values())
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({})
        for i in range(count):
            shape = sr.GEOMETRY[i % 4]
            row = dict(
                zip(
                    base,
                    [
                        i,
                        sr.KERNEL + "<32,true,true>",
                        str(tuple(shape[:3])),
                        str(tuple(shape[3:])),
                        "private",
                    ],
                    strict=True,
                )
            )
            values = dict(
                load_conflicts=60 if arm == "stock" else 10,
                store_conflicts=0,
                load_wavefronts="10,500",
                store_wavefronts=2500,
                local_loads=80,
                local_stores=15,
                hbm_bytes=100_000_000,
                registers_per_thread=128,
                occupancy_pct=24 + i,
                tensor_pct=11.6,
                hbm_pct=17.25,
                dynamic_shared_bytes=sr.SCRATCH[arm] if dynamic else "n/a",
            )
            row.update({sr.METRICS[k]: v for k, v in values.items()})
            if change and i == 3:
                row.update(change)
            writer.writerow(row)


class Counters(unittest.TestCase):
    def setUp(self):
        root = self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = self.folder = root / "results-123"
        folder.mkdir()
        (folder / "verified").touch()
        (root / "id").write_text("123\n")
        (root / "selection").write_text("sr-counters 8138 worker-7\n")
        (root / "job.log").write_text(f"private\n{sr.GPU}, 580.173.02, 700.00 W\n")
        (folder / "input.sha256").write_text(sr.INPUT)
        (folder / "requested.txt").write_text(",".join(sr.METRICS.values()) + "\n")
        (folder / "ncu.version").write_text("Version 2025.3.2\n")
        self.sources = [
            "pyproject.toml",
            "openfold3/__init__.py",
            "scripts/openbind/turbo.py",
            "scripts/openbind/profiling/hopper.sbatch",
        ]
        for name in self.sources:
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        for name in sr.PINNED:
            path = "scripts/openbind/profiling/" + name
            shutil.copyfile(HERE / name, root / path)
            self.sources.append(path)
        self.manifest()
        for arm in sr.ARMS:
            (folder / f"{arm}.ncu-rep").write_text("private " + arm)
            self.log(arm, proof(arm))
            make_csv(folder, arm)

    def manifest(self):
        (self.root / "hopper.sha256").write_text(
            "".join(f"{sr.digest(self.root / f)}  {f}\n" for f in self.sources)
        )

    def log(self, arm, row, n=4):
        (self.folder / f"{arm}.ncu.log").write_text(
            "private\n" + "==PROF== ... - 2 passes\n" * n + json.dumps(row) + "\n"
        )

    def stdin(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", self.folder.name],
            cwd=self.root,
            input=Path(sr.__file__).read_text(),
            capture_output=True,
            text=True,
        )

    def test_standalone(self):
        result = self.stdin()
        self.assertEqual(result.returncode, 0, result.stderr)
        for word in ("private", "worker-7", str(self.root), "timings"):
            self.assertNotIn(word, result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["capture_job"], 8138)
        self.assertEqual(
            data["manifest_sha256"], sr.digest(self.root / "hopper.sha256")
        )
        self.assertEqual(
            data["sha256"]["stock.csv"], sr.digest(self.folder / "stock.csv")
        )
        stock = data["profiles"]["stock"]
        self.assertEqual(len(stock["entries"]), 4)
        self.assertEqual(stock["summary"]["load_wavefronts"], 42000)
        self.assertEqual(stock["summary"]["occupancy_pct"], 25.5)
        change = data["comparison"]["banks_minus_stock"]
        self.assertEqual(change["load_conflicts"], -200)
        self.assertEqual(change["dynamic_shared_bytes"], 768)

    def test_shell_arguments_without_ncu(self):
        script = HERE / "sr_counters.sh"
        # The timeout stub records its arguments instead of running a command.
        program = 'timeout() { printf "%s\\n" "$*" >> calls; }; source "$0"'
        subprocess.run(
            ["bash", "-ec", program, script, self.folder / "input.sha256"],
            cwd=self.folder,
            check=True,
        )
        calls = (self.folder / "calls").read_text().splitlines()
        self.assertEqual(len(calls), 5)
        self.assertLessEqual(
            sum(int(v[:-1]) for c in calls for v in c.split()[1:3]), 1200
        )
        for arm, line in zip(sr.ARMS, calls[1::2], strict=True):
            for expected in (
                "--profile-from-start off",
                "--replay-mode kernel",
                "--cache-control all",
                "--clock-control none",
                "--kernel-name regex:" + sr.KERNEL,
                "--metrics " + ",".join(sr.METRICS.values()),
                "scripts.openbind.profiling.tpf_tune_banks",
            ):
                self.assertIn(expected, line)
            self.assertTrue(line.endswith("--profile " + arm))

    def test_invalid_launch_or_counter(self):
        for key, bad in (
            ("ID", "2"),
            ("Kernel Name", sr.KERNEL + "_wrong"),
            ("Grid Size", "(12,4,56)"),
            ("Block Size", "(128,1,1)"),
            ("load_conflicts", "n/a"),
            ("load_wavefronts", 0),
            ("occupancy_pct", 101),
            ("local_stores", -1),
            ("store_wavefronts", 1.25),
            ("hbm_pct", "inf"),
            ("tensor_pct", "nan"),
            ("registers_per_thread", 127),
            ("dynamic_shared_bytes", sr.SCRATCH["stock"]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                make_csv(self.folder, "banks", change={sr.METRICS.get(key, key): bad})
                sr.extract(self.folder)
        for n in (3, 5):
            with self.subTest(count=n), self.assertRaises(ValueError):
                make_csv(self.folder, "banks", count=n)
                sr.extract(self.folder)

    def test_dynamic_scratch_optional_on_both_arms_together(self):
        make_csv(self.folder, "banks", dynamic=False)
        with self.assertRaises(ValueError):
            sr.extract(self.folder)
        make_csv(self.folder, "stock", dynamic=False)
        data = sr.extract(self.folder)
        self.assertNotIn(
            "dynamic_shared_bytes", data["comparison"]["banks_minus_stock"]
        )

    def test_build_parity_and_capture(self):
        for key, value in (
            ("rng_unchanged", 1),
            ("profile", "stock"),
            ("exact_bitwise_parity", []),
            ("input_sha256", "0" * 64),
            ("extra", "private"),
            ("scratch_words", [65, 65]),
        ):
            self.log("banks", proof("banks") | {key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                sr.extract(self.folder)
        for key, value in (
            ("nvcc", "13.0.87"),
            ("binary_sha256", dict.fromkeys(["wheel", "stock", "banks"], sr.WHEEL)),
            ("source_sha256", dict(sr.SOURCES, banks="a" * 64)),
        ):
            row = proof("banks")
            row["build"][key] = value
            self.log("banks", row)
            with self.subTest(key=key), self.assertRaises(ValueError):
                sr.extract(self.folder)
        self.log("banks", proof("banks"), n=3)
        with self.assertRaises(ValueError):
            sr.extract(self.folder)

    def test_renumbered_or_corrupted_sources_are_rejected(self):
        (self.root / "id").write_text("234")
        with self.assertRaises(ValueError):
            sr.extract(self.folder)
        (self.root / "id").write_text("123")
        (self.root / self.sources[-1]).write_text("private")
        with self.assertRaises(ValueError):
            sr.extract(self.folder)
        self.manifest()
        result = self.stdin()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.strip(), "SR counter verification failed")

    def test_missing_or_linked_receipts(self):
        for name in ("verified", "banks.ncu-rep", "input.sha256"):
            path = self.folder / name
            source = path.rename(self.folder / "saved")
            path.symlink_to(source)
            with self.subTest(name=name), self.assertRaises(ValueError):
                sr.extract(self.folder)
            path.unlink()
            source.rename(path)


if __name__ == "__main__":
    unittest.main()
