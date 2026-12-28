"""Synthetic nccl-tests output and private rank logs, no scheduler or devices."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import placement_collective as reader


def fixture(root, *, four_host=False, edges=None):
    n = 4 if four_host else 2
    world = 8 * n
    hosts = [f"worker-{i if four_host else 20 + i}" for i in range(n)]
    if edges is None:
        edges = [(i, (i + 1) % n) for i in range(n)]
    script = Path(reader.__file__).with_suffix(".sbatch")
    if four_host:
        script = script.with_name("placement_collective_32.sbatch")
    (root / script.name).write_bytes(script.read_bytes())
    (root / "id").write_text("9901\n")
    (root / "nodes").write_text("".join(s + "\n" for s in hosts))
    (root / "job.log").touch()
    (root / "completed").touch()
    lines = [
        "# Collective test starting: all_reduce_perf",
        "# nThread 1 nGpus 1 minBytes 2097152 maxBytes 2147483648 step: 2(factor)"
        " warmup iters: 2 iters: 3 agg iters: 1 validation: 1 graph: 0",
        "# Using devices",
    ]
    for rank in range(world):
        host = hosts[rank // 8]
        dev = rank % 8
        pid = 1500 + dev
        bus = 18 + dev
        lines.append(
            f"#  Rank {rank:2d} Group 0 Pid {pid} on {host} device {dev}"
            f" [0000:{bus:02X}:00] NVIDIA H100 80GB HBM3"
        )
        init = (
            f"ncclCommInitRank comm 0xab rank {rank} nranks {world} cudaDev {dev} "
            f"nvmlDev {dev} busId {bus:x}000 commId 0xabc112 - Init "
        )
        entries = [
            "Bootstrap : Using eth0:192.0.2.1",
            "NET/IB : Using "
            + " ".join(f"[{i}]mlx5_{i}:1/IB" for i in range(9))
            + " [RO]; OOB eth0:192.0.2.1",
            "Using network IB",
            init + "START",
            f"comm 0xab rank {rank} nRanks {world} nNodes {n} "
            f"localRanks 8 localRank {dev} MNNVL 0",
            init + "COMPLETE",
        ]
        for src, dst in edges:
            route = f"Channel 01/0 : {src * 8}[0] -> {dst * 8}[0]"
            if rank == src * 8:
                entries.append(f"{route} [send] via NET/IB/0/GDRDMA")
            if rank == dst * 8:
                entries.append(f"{route} [receive] via NET/IB/0/GDRDMA/flush=None")
        prefix = f"{host}:{pid}:{pid} [{dev}] "
        (root / f"nccl.{host}.{pid}").write_text(
            "".join(f"{prefix}NCCL INFO {e}\n" for e in entries)
            + (
                f"[2026-12-26 07:12:36] {prefix}misc/ibvwrap.cc:208 "
                "(wrap_ibv_query_port_speed) NCCL WARN Call to ibv_query_port_speed "
                "failed with error Protocol not supported errno 93\n"
            )
            * 8
        )
    lines.extend(
        [
            "# size count type redop root" + " time algbw busbw #wrong" * 2,
            "# (B) (elements)" + " (us) (GB/s) (GB/s)" * 2,
        ]
    )
    bandwidth = []
    for exponent in range(21, 32):
        size = 2**exponent
        row = f"{size} {size // 4} float sum -1"
        for elapsed in (40 + size / 160000, 37 + size / 175000):
            alg = size / elapsed / 1000
            bus = alg * (1.9375 if four_host else 1.875)
            bandwidth.append(bus)
            digits = 2 if elapsed < 100 else 1 if elapsed < 1000 else 0
            row += f" {elapsed:.{digits}f} {alg:.2f} {bus:.2f} 0"
        lines.append(row)
    lines.extend(
        [
            "# Out of bounds values : 0 OK",
            f"# Avg bus bandwidth : {fmean(bandwidth):.6g}",
            "# Collective test concluded: all_reduce_perf",
        ]
    )
    (root / "results.log").write_text("\n".join(lines) + "\n")


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fixture(self.root)

    def run_reader(self, job="9901", *, four_host=False):
        return subprocess.run(
            [sys.executable, "-BS", "-", *(["--four-host"] if four_host else []), job],
            cwd=self.root,
            input=Path(reader.__file__).read_text(),
            text=True,
            capture_output=True,
        )

    def test_private_stdin(self):
        result = self.run_reader()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["ranks"], 16)
        self.assertEqual(data["ib_ranks"], 16)
        self.assertEqual(data["ib_send"], 2)
        self.assertEqual(data["ib_receive"], 2)
        self.assertEqual(data["port_speed_warnings"], 128)
        self.assertEqual(data["validation_errors"], 0)
        self.assertEqual([r["bytes"] for r in data["sizes"]], list(reader.SIZES))
        self.assertEqual(data["sizes"][0]["out_of_place"]["us"], 53.11)
        self.assertEqual(data["sizes"][0]["in_place"]["us"], 48.98)
        for private in ("worker", "mlx5", "192.0.", "0xabc", "1500", str(self.root)):
            self.assertNotIn(private, result.stdout)

    def test_incomplete_or_invalid_private_files(self):
        for file in ("id", "job.log", "completed", "nccl.worker-21.1507"):
            path = self.root / file
            other = self.root / "moved"
            path.rename(other)
            with self.subTest(file=file), self.assertRaises(ValueError):
                reader.extract(self.root, 9901)
            path.symlink_to(other)
            with self.assertRaises(ValueError):
                reader.extract(self.root, 9901)
            path.unlink()
            other.rename(path)
        for job in ("9902", "bad"):
            self.assertNotEqual(self.run_reader(job).returncode, 0)
        (self.root / "job.log").write_text("WARNING worker-20 private transport\n")
        failed = self.run_reader()
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "")
        self.assertNotIn("private", failed.stderr)
        self.assertNotIn(str(self.root), failed.stderr)

    def reject(self, file, replacements, *, four_host=False):
        path = self.root / file
        text = path.read_text()
        for old, new in replacements:
            with self.subTest(file=file, old=old, new=new):
                self.assertIn(old, text)
                path.write_text(text.replace(old, new))
                with self.assertRaises(ValueError):
                    reader.extract(self.root, 9901, four_host=four_host)
        path.write_text(text)

    def test_schedule_and_size_evidence(self):
        self.reject("placement_collective.sbatch", [("-n 3", "-n 1")])
        self.reject("nodes", [("worker-21", "worker-20")])
        self.reject(
            "results.log",
            [
                ("iters: 3", "iters: 2"),
                ("Group 0", "Group 1"),
                ("Rank  1 ", "Rank  0 "),
                ("device 1", "device 2"),
                ("0000:12:00", "0000:13:00"),
                ("0000:12:00", "0001:12:00"),
                ("0000:12:00", "0000:12:01"),
                ("NVIDIA H100", "NVIDIA H200"),
                ("2147483648 536870912", "2147483648 536870913"),
                ("2097152 524288", "# missing"),
                ("float sum", "half sum"),
                ("53.11", "0"),
                ("48.98", "NaN"),
                ("53.11", "53.94"),
                (" 0 48.98", " 1 48.98"),
                ("values : 0 OK", "values : 1 OK"),
                ("Avg bus bandwidth :", "Avg bus bandwidth : 9"),
                ("Collective test concluded", "interrupted"),
            ],
        )

    def test_communicator_and_ib_evidence(self):
        self.reject(
            "nccl.worker-20.1500",
            [
                ("Init COMPLETE", "Init pending"),
                ("commId 0xabc112", "commId 0xabc113"),
                ("nranks 16", "nranks 8"),
                ("localRank 0", "localRank 1"),
                ("busId 12000", "busId 13000"),
                ("nvmlDev 0", "nvmlDev 1"),
                ("worker-20:", "worker-21:"),
                ("Using network IB", "Using network Socket"),
                (":1/IB", ":1/RoCE"),
                ("via NET/IB/", "via NET/Socket/"),
                ("Channel 01/0", "Channel 02/0"),
                ("NCCL INFO", "NCCL WARN"),
                ("Bootstrap", "no progress"),
                ("errno 93", "errno 94"),
                ("errno 93", "errno 93 extra"),
                ("ibv_query_port_speed", "ibv_query_port"),
            ],
        )
        for host in ("worker-20", "worker-21"):
            path = self.root / f"nccl.{host}.1500"
            path.write_text(
                "".join(
                    s for s in path.read_text().splitlines(True) if "Channel" not in s
                )
            )
        with self.assertRaises(ValueError):
            reader.extract(self.root, 9901)

    def combine(self):
        table = self.root / "results.log"
        paths = sorted(self.root.glob("nccl.*"))
        logs = "".join(p.read_text() for p in paths)
        table.write_text(table.read_text().replace("# size", logs + "# size"))
        return paths

    def test_stdout_only_and_combined_echoes(self):
        expected = reader.extract(self.root, 9901)
        paths = self.combine()
        self.assertEqual(reader.extract(self.root, 9901), expected)
        self.reject(
            "results.log",
            [
                ("commId 0xabc112", "commId 0xabc113"),
                ("worker-20:1500:", "worker-20:1600:"),
                ("Channel 01/0", "Channel 02/0"),
                ("errno 93", "errno 42"),
            ],
        )
        paths[0].unlink()
        self.assertEqual(reader.extract(self.root, 9901), expected)
        self.reject("nccl.worker-20.1501", [("commId 0xabc112", "commId 0xabc113")])
        for path in paths[1:]:
            path.unlink()
        self.assertEqual(reader.extract(self.root, 9901), expected)
        self.reject("results.log", [("Init COMPLETE", "Init pending")])

    def test_warning_provenance_and_zero_warnings(self):
        for path in self.root.glob("nccl.*"):
            info, warnings = [], []
            for line in path.read_text().splitlines(True):
                (warnings if "NCCL WARN" in line else info).append(line)
            path.write_text("".join(info))
        self.assertEqual(reader.extract(self.root, 9901)["port_speed_warnings"], 0)
        job = self.root / "job.log"
        job.write_text("".join(warnings))
        self.assertEqual(reader.extract(self.root, 9901)["port_speed_warnings"], 8)
        job.write_text(reader.CAPABILITY)
        with self.assertRaises(ValueError):
            reader.extract(self.root, 9901)

    def test_conflicting_or_split_evidence(self):
        paths = self.combine()
        results = self.root / "results.log"
        original = results.read_text()
        for token in ("NCCL WARN", "Channel 01/0", "Init COMPLETE"):
            line = next(s for s in original.splitlines(True) if token in s)
            results.write_text(original.replace(line, "", 1))
            with self.subTest(token=token), self.assertRaises(ValueError):
                reader.extract(self.root, 9901)
        # The union would cover all ranks. Neither individual source does.
        results.write_text(original.replace(paths[1].read_text(), ""))
        paths[0].unlink()
        with self.assertRaises(ValueError):
            reader.extract(self.root, 9901)

    def test_init_complete_without_timings_never_passes(self):
        self.combine()
        path = self.root / "results.log"
        before, after = path.read_text().split("2097152 524288", 1)
        for suffix in ("", "# Out of bounds" + after.split("# Out of bounds", 1)[1]):
            path.write_text(before + suffix)
            result = self.run_reader()
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

    def four(self, edges=None):
        self.root = self.root / "four"
        self.root.mkdir()
        fixture(self.root, four_host=True, edges=edges)

    def test_four_host_explicit_stdin_and_correct_ratio(self):
        self.assertNotEqual(self.run_reader(four_host=True).returncode, 0)
        self.four()
        self.assertNotEqual(self.run_reader().returncode, 0)
        result = self.run_reader(four_host=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data, reader.extract(self.root, 9901, four_host=True))
        self.assertEqual((data["nodes"], data["per_node"], data["ranks"]), (4, 8, 32))
        self.assertEqual(
            (data["ib_ranks"], data["ib_send"], data["ib_receive"]), (32, 4, 4)
        )
        self.assertEqual(data["port_speed_warnings"], 256)
        self.assertEqual(data["validation_errors"], 0)
        self.assertEqual([r["bytes"] for r in data["sizes"]], list(reader.SIZES))
        for row in data["sizes"]:
            for key in ("in_place", "out_of_place"):
                col = row[key]
                self.assertAlmostEqual(
                    col["algorithm_gbps"] * 2 * 31 / 32, col["bus_gbps"], delta=0.015
                )
        for private in ("worker", "mlx5", "192.0.", "0xabc", str(self.root)):
            self.assertNotIn(private, result.stdout)
        # A full, internally consistent two-host table still has the wrong rate.
        table = self.root / "results.log"
        heading = "# size count"
        old = (self.root.parent / "results.log").read_text()
        table.write_text(
            table.read_text().split(heading)[0] + heading + old.split(heading)[1]
        )
        with self.assertRaises(ValueError):
            reader.extract(self.root, 9901, four_host=True)

    def test_four_host_rejects_invalid_devices_and_logs(self):
        self.four()
        self.reject(
            "placement_collective_32.sbatch",
            [("--nodes=4", "--nodes=2"), ("00:02:00", "00:12:00")],
            four_host=True,
        )
        self.reject("nodes", [("worker-3", "worker-2")], four_host=True)
        self.reject(
            "results.log",
            [
                ("Rank 31 ", "Rank 32 "),
                ("Rank 31 ", "Rank 30 "),
                ("Rank 31 ", "Missing 31 "),
            ],
            four_host=True,
        )
        self.reject(
            "nccl.worker-3.1507",
            [
                ("nranks 32", "nranks 16"),
                ("nNodes 4", "nNodes 2"),
                ("commId 0xabc112", "commId 0xabc113"),
                ("localRank 7", "localRank 5"),
                ("Using network IB", "Using network Socket"),
            ],
            four_host=True,
        )
        self.reject(
            "nccl.worker-3.1500", [("Channel 01/0", "Channel 02/0")], four_host=True
        )
        (self.root / "nccl.worker-3.1507").unlink()
        failed = self.run_reader(four_host=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "")

    def test_four_host_rejects_two_islands_and_one_way_bridge(self):
        islands = [(0, 1), (1, 0), (2, 3), (3, 2)]
        for bridge in ([], [(1, 2)]):
            with self.subTest(bridge=bridge):
                root = self.root / str(len(bridge))
                root.mkdir()
                fixture(root, four_host=True, edges=islands + bridge)
                with self.assertRaises(ValueError):
                    reader.extract(root, 9901, four_host=True)

    def test_only_allocation_size_changes_in_job(self):
        self.assertEqual(
            reader.SBATCH,
            "ab907ab196c5465fc736838c8935ac41e8e67ce10b90961d14db664471b80b5b",
        )
        old = Path(reader.__file__).with_suffix(".sbatch")
        expected = (
            old.read_text()
            .replace("--nodes=2", "--nodes=4")
            .replace("--ntasks=16", "--ntasks=32")
            .replace("SLURM_NTASKS == 16", "SLURM_NTASKS == 32")
            .replace("SLURM_JOB_NUM_NODES == 2", "SLURM_JOB_NUM_NODES == 4")
            .replace("-N2 -n16", "-N4 -n32")
        )
        self.assertEqual(
            old.with_name("placement_collective_32.sbatch").read_text(), expected
        )

    def test_launcher_dry_and_selection_guards(self):
        script = Path(reader.__file__).with_suffix(".sh")
        hosts = ["worker-0", "worker-1", "worker-2", "worker-10"]

        def dry(*args):
            return subprocess.run(
                ["bash", script, "dry", *args], capture_output=True, text=True
            )

        for args, name, sha in (
            (hosts[:2], "placement_collective.sbatch", reader.SBATCH),
            (
                ["--four-host", *hosts],
                "placement_collective_32.sbatch",
                reader.SBATCH_32,
            ),
        ):
            result = dry(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, f"{sha}  {name}\n")
        for args in (
            hosts,
            ["--four-host", *hosts[:2]],
            ["--four-host", *hosts[:3], "worker-1"],
            ["--four-host", *hosts[:3], "worker-11"],
            ["--four-host", *hosts[:3], "worker-03"],
            ["--four-host", *hosts[:3], "worker-3,worker-4"],
        ):
            with self.subTest(args=args):
                self.assertEqual(dry(*args).returncode, 2)

    def test_readonly_preflight_local_inventory(self):
        shell = Path(reader.__file__).with_suffix(".sh").read_text()
        preflight = shell.split("<<'REMOTE'\n", 1)[1].split(
            "[[ $action == submit ]]", 1
        )[0]
        self.assertNotIn("mktemp", preflight)
        self.assertNotIn("sbatch", preflight)
        commands = """
all_reduce_perf_mpi() { exit 90; }
sinfo() { cat; }
"""
        staging = self.root / "profiling"
        staging.mkdir()
        workers = [f"worker-{i}" for i in range(4)]
        lines = [
            f"{host} gpu:nvidia_h100_80gb_hbm3:8(S:0-1) idle\n" for host in workers
        ]
        for final in (
            lines[-1],
            "",
            lines[-1].replace(":8", ":4"),
            lines[-1].replace(" idle", " alloc"),
        ):
            with self.subTest(final=final):
                result = subprocess.run(
                    [
                        "bash",
                        "-c",
                        commands + preflight + "exit 91",
                        "bash",
                        self.root,
                        "check",
                        "ignored",
                        "ignored",
                        *workers,
                    ],
                    input="".join(lines[:-1]) + final,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    result.returncode == 0, final == lines[-1], result.stderr
                )
                self.assertEqual(list(staging.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
