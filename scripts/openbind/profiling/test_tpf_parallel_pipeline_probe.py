"""Exercise the staged pipeline and both readers with CPU fixtures only."""

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from threading import Barrier, Event, get_ident
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_parallel_pipeline_probe as probe
from scripts.openbind.profiling.test_tpf_parallel_build import example


def receipt():
    row = example()
    row.update(
        version=4,
        cpu_count=16,
        checked_affinities=8,
        available_cores=8,
        children_cpu_s=row.pop("cpu_s"),
        inspections=[
            dict(start_s=t, end_s=t + 0.5)
            for t in (56.0, 57.0, 58.0, 59.0, 75.0, 76.0, 95.75, 96.4)
        ],
    )
    for c in row["commands"]:
        times = dict(input=52.0, output=54.0, forward=74.0, backward=95.5)
        c["end_s"] = times[c["role"]] + c["copy"] * 0.5
    return row


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.folder = probe.stage(root / "staged")
        cls.reader = probe.emit(cls.folder)
        cls.payload = cls.folder / probe.PROBE
        spec = importlib.util.spec_from_file_location("_pipeline_cpu", cls.payload)
        cls.pb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.pb)
        cls.snapshot = root / "copy"
        cls.snapshot.mkdir()
        # Reproduce the local tar step, stopping before the dry/submit branch.
        script = (cls.folder / "hopper_probe.sh").read_text()
        text = script.split("if [[ $action == dry ]];", 1)[0] + 'cp -a . "$5"\n'
        cmd = probe._runner._cmd(cls.folder, "worker-5", "dry")
        subprocess.run(
            ["bash", "-c", text, *cmd[1:], cls.snapshot],
            check=True,
            capture_output=True,
        )
        (cls.snapshot / "selection").write_text(f"{probe.NAME} 768 worker-5\n")
        (cls.snapshot / "id").write_text("10010\n")
        (cls.snapshot / "job.log").write_text(
            f"{probe._runner.checks.GPU}, 555.32.0, 700.00 W\n"
        )
        cls.result = cls.snapshot / "results-10010"
        cls.result.mkdir()
        (cls.result / "verified").touch()

    def read(self, row):
        (self.result / "check.log").write_text(json.dumps(row) + "\n")
        return subprocess.run(
            [sys.executable, "-BS", "-", self.result.name],
            cwd=self.snapshot,
            input=self.reader,
            capture_output=True,
            text=True,
        )

    def test_scope(self):
        self.assertEqual(probe.control()["job_id"], 10009)
        self.assertEqual(probe.manifest(self.folder), probe.SNAPSHOT)
        batch = (self.folder / "hopper.sbatch").read_text()
        for part in (
            "--cpus-per-task=16",
            "--time=00:10:00",
            "--cpu-bind=cores",
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--no-requeue",
        ):
            self.assertIn(part, batch)
        for part in (
            "os.sched_getaffinity(proc.pid)=={slot}",
            "Verified four fresh imports",
            "future.result()",
        ):
            self.assertIn(part, self.payload.read_text())
        with self.assertRaises(ValueError):
            probe.manifest(self.folder, "worker-6")
        with self.assertRaises(ValueError):
            probe.validate(self.folder, {}, 10009)
        content = self.payload.read_text()
        try:
            self.payload.write_text(content + "\n")
            with self.assertRaises(ValueError):
                probe.manifest(self.folder)
        finally:
            self.payload.write_text(content)

    def test_readers_and_report(self):
        row = receipt()
        self.assertEqual(probe.timeline(row), (4.0, 3.25))
        out = self.read(row)
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads(out.stdout)
        self.assertEqual(
            data,
            dict(
                row, job_id=10010, experiment=probe.NAME, manifest_sha256=probe.SNAPSHOT
            ),
        )
        text = probe.report(self.folder, data, 10010)
        for part in (
            "3.250 s ran before",
            "0.750 s after",
            "Projected cold training cost",
            "94.03 s",
            "116.12 s",
            "without overlap",
        ):
            self.assertIn(part, text)
        row["inspections"][2]["start_s"] = 56.0
        self.assertNotEqual(self.read(row).returncode, 0)
        with self.assertRaises(ValueError):
            probe.validate(self.folder, data | row, 10010)

    def test_tampering(self):
        for path, value in [
            (("version",), 3),
            (("checked_affinities",), 7),
            (("children_cpu_s",), 0.0),
            (("elapsed_s",), 99.99),
            (("commands", 5, "end_s"), 95.8),
            (("commands", 2, "end_s"), 57.0),
            (("inspections", 0, "start_s"), True),
            (("inspections", 2, "start_s"), 57.25),
            (("inspections", 7, "end_s"), 97.6),
            (("inspections",), receipt()["inspections"][:-1]),
            (("attention", "pinned"), 0),
            (("multiplication", "copies"), 1),
        ]:
            row = deepcopy(receipt())
            dest = row
            for k in path[:-1]:
                dest = dest[k]
            dest[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.pb.validate(row)

    def test_compilers_wait_for_earlier_scans(self):
        """A wave-wide wait would deadlock these dependencies and time out."""
        p = self.pb
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        barrier, inputs, forward = Barrier(8), Event(), Event()
        caller, calls = get_ident(), []
        original, multiply = p.attention, p.triangle

        def request(folder, torch, builder, role, source, index):
            work = folder / f"{role}-{index}"
            work.mkdir()
            (work / "x.cu").write_text(role)
            return p.Request(work, "x.cu", (p.SR.NVCC, role, "-o", "x.so"))

        def compile_one(spec, zero, slot):
            begin = perf_counter() - zero
            role = spec.command[1]
            barrier.wait(timeout=5)
            if role == "forward":
                self.assertTrue(inputs.wait(timeout=5))
            if role == "backward":
                self.assertTrue(forward.wait(timeout=5))
            spec.binary.write_bytes(bytes([slot]))
            (spec.folder / "build.log").write_text("ok")
            return dict(
                start_s=begin,
                end_s=perf_counter() - zero,
                sha256=p.SR.digest(spec.binary),
            )

        def scan(role):
            self.assertEqual(get_ident(), caller)
            calls.append(role)
            if role == "input":
                inputs.set()
            if role == "forward":
                forward.set()

        def build(builder, name):
            def run(*, folder, expected):
                hashes = {}
                for role in builder.KEYS:
                    for i in range(2):
                        work = folder / f"{role}-{i}"
                        work.mkdir()
                        (work / "x.cu").write_text(role)
                        stream = io.StringIO()
                        builder.subprocess.run(
                            [p.SR.NVCC, role, "-o", "x.so"],
                            check=True,
                            cwd=work,
                            stdout=stream,
                            stderr=stream,
                        )
                        self.assertEqual(stream.getvalue(), "ok")
                        if builder is original:
                            builder.joint.inspect_binary(role)
                        else:
                            builder._inspect(role)
                        if i == 0:
                            hashes[role] = p.SR.digest(work / "x.so")
                (folder / "build.json").write_text(
                    json.dumps(dict(binary_sha256=hashes))
                )
                row = receipt()[name]
                self.assertEqual(row["text_sha256"], expected)
                return row

            return run

        cuda = SimpleNamespace(device_count=lambda: 1, set_device=lambda _: None)
        torch = SimpleNamespace(cuda=cuda, empty=lambda n, device: None)
        with (
            patch.dict(sys.modules, torch=torch),
            patch.dict(p.os.environ, SLURM_CPUS_PER_TASK="16"),
            patch.object(p, "request", request),
            patch.object(p, "compile_one", compile_one),
            patch.object(p, "cpu", side_effect=(1.0, 5.0)),
            patch.object(p, "choose", return_value=(list(range(8)), 8)),
            patch.object(p, "bound", lambda fn, *args: fn(*args)),
            patch.object(p, "fresh_import") as load,
            patch.object(original, "_sources", return_value=original.KEYS),
            patch.object(original, "build", build(original, "attention")),
            patch.object(original.joint, "inspect_binary", scan),
            patch.object(multiply, "_inspect", scan),
            patch.object(multiply, "_device"),
            patch.object(multiply, "_version", side_effect=original.TOOLS.values()),
            patch.object(multiply, "_sources", return_value=multiply.KEYS),
            patch.object(multiply, "build", build(multiply, "multiplication")),
        ):
            row = p.build(root)
        self.assertGreater(probe.timeline(row)[1], 0)
        self.assertEqual(
            calls, [k for k in (*multiply.KEYS, *original.KEYS) for _ in range(2)]
        )
        load.assert_called_once_with(root)
