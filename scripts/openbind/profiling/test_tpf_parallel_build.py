"""Exercise compiler dispatch and private probe receipts without a GPU."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_joint_build as fixture
from scripts.openbind.profiling import test_tpf_trimul_probe as harness
from scripts.openbind.profiling import tpf_parallel_build as pb
from scripts.openbind.profiling import tpf_parallel_build_probe as probe


def example():
    return dict(
        version=2,
        crop=768,
        cpu_count=8,
        ready_s=2.0,
        wave_s=96.0,
        publish_s=1.5,
        load_s=0.5,
        elapsed_s=100.0,
        cpu_s=534.0,
        attention=probe.base.calibration() | dict(pinned=1),
        multiplication=pb.triangle._receipt(
            pb.combo.base.PINS, dict(input=0, output=0), True
        ),
        commands=[
            dict(role=k, copy=i, start_s=0.03, end_s=95.0 - i) for k, i in pb.ORDER
        ],
    )


class Build(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_timing_and_instruction_checks(self):
        row = example()
        self.assertIs(pb.validate(row), row)
        for path, v in [
            (("wave_s",), 97.0),
            (("elapsed_s",), 99.98),
            (("ready_s",), True),
            (("load_s",), 0.0),
            (("cpu_s",), float("inf")),
            (("commands", 0, "start_s"), 94.0),
            (("commands", 1, "end_s"), 96.1),
            (("commands", 3, "role"), "input"),
            (("commands", 7, "copy"), 0),
            (("commands", 2, "copy"), False),
            (("commands", 4, "private"), "no"),
            (("commands",), row["commands"][:-1]),
            (("cpu_count",), 7),
            (("attention", "pinned"), 0),
            (("attention", "replica_sha256", "forward"), "0" * 64),
            (("multiplication", "text_sha256", "input"), "0" * 64),
            (("multiplication", "copies"), 1),
        ]:
            obj = deepcopy(row)
            dest = obj
            for key in path[:-1]:
                dest = dest[key]
            dest[path[-1]] = v
            with self.subTest(path=path), self.assertRaises(ValueError):
                pb.validate(obj)

    def test_real_process_and_local_scratch(self):
        cmd = (
            sys.executable,
            "-BS",
            "-c",
            "import os, pathlib; assert os.environ['TMPDIR']==os.getcwd(); "
            "pathlib.Path('out').write_bytes(b'file')",
            "out",
        )
        spec = pb.Request(self.root, "test", cmd)
        row = pb.compile_one(spec, perf_counter())
        self.assertTrue(0 < row["start_s"] < row["end_s"])
        self.assertEqual(row["sha256"], pb.SR.digest(spec.binary))

    def test_requires_new_interpreter_and_verified_imports(self):
        with patch.object(pb.subprocess, "run") as launch:
            launch.return_value.stdout = b""
            with self.assertRaises(ValueError):
                pb.fresh_import(self.root)
            launch.return_value.stdout = b"Verified four fresh imports\n"
            pb.fresh_import(self.root)
            self.assertEqual(
                launch.call_args.args[0],
                [sys.executable, "-Bs", "-m", pb.__name__, "--load", str(self.root)],
            )
            self.assertIs(launch.call_args.kwargs["check"], True)
            self.assertEqual(launch.call_args.kwargs["timeout"], 90)
        with self.assertRaises(ValueError):
            pb.validate(dict(example(), version=1))

    def test_failed_process(self):
        spec = pb.Request(
            self.root, "test", (sys.executable, "-BS", "-c", "exit(1)", "out")
        )
        with self.assertRaises(ValueError):
            pb.compile_one(spec, perf_counter())

    def test_handoff_binds_source_command_and_file(self):
        dest = self.root / "consume"
        dest.mkdir()
        spec = pb.Request(self.root, "a.cu", (pb.SR.NVCC, "-o", "out"))
        spec.binary.write_bytes(b"result")
        clock = dict(sha256=pb.SR.digest(spec.binary))
        (self.root / spec.source).write_bytes(b"source")
        (dest / spec.source).write_bytes(b"changed")
        (self.root / "build.log").write_text("verified output")
        q = pb.Delivery([spec], [clock])
        stream = io.StringIO()
        kw = dict(stdout=stream, stderr=stream, cwd=dest, check=True)
        with self.assertRaises(ValueError):
            q.run(spec.command, **kw)
        (dest / spec.source).write_bytes(b"source")
        with self.assertRaises(ValueError):
            q.run([*spec.command, "--other"], **kw)
        spec.binary.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            q.run(spec.command, **kw)
        spec.binary.write_bytes(b"result")
        q.run(spec.command, **kw)
        self.assertEqual(stream.getvalue(), "verified output")
        self.assertEqual((dest / "out").read_bytes(), b"result")
        self.assertFalse(spec.binary.exists())
        with self.assertRaises(ValueError):
            q.run(spec.command, **kw)

    def test_frozen_builders_consume_each_replica_once(self):
        torch = SimpleNamespace(__file__=__file__, compiled_with_cxx11_abi=lambda: True)
        for builder, _ in pb.BUILDERS:
            for role in builder.KEYS:
                with self.subTest(role=role):
                    src = b"public fixture"
                    source = ("input.cu", src) if builder is pb.attention else src
                    self.enterContext(
                        patch.dict(
                            builder.SOURCE, {role: hashlib.sha256(src).hexdigest()}
                        )
                    )
                    requests = [
                        pb.request(self.root, torch, builder, role, source, i)
                        for i in range(2)
                    ]
                    for i, req in enumerate(requests):
                        req.binary.write_bytes(bytes([i]))
                        (req.folder / "build.log").write_text("build")
                    hashes = [dict(sha256=pb.SR.digest(req.binary)) for req in requests]
                    q = pb.Delivery(requests, hashes)

                    def module(spec, entry=builder.ENTRIES[role]):
                        return SimpleNamespace(
                            __file__=spec.name, **{entry: lambda: None}
                        )

                    util = SimpleNamespace(
                        spec_from_file_location=lambda n, p: SimpleNamespace(
                            name=str(p),
                            loader=SimpleNamespace(exec_module=lambda m: None),
                        ),
                        module_from_spec=module,
                    )

                    def inspect(driver, dest, binary, direction, arm, log):
                        self.assertIn(
                            log, ("build", f"Building {direction}_{arm}\nbuild")
                        )
                        (dest / "x.cubin").write_bytes(fixture.image(direction))
                        return {}

                    with (
                        patch.object(builder, "subprocess", q),
                        patch.object(pb.SR, "importlib", SimpleNamespace(util=util)),
                        patch.object(pb.attention.joint, "inspect_binary", inspect),
                        patch.object(pb.triangle, "_inspect", return_value="ab" * 32),
                    ):
                        if builder is pb.triangle:
                            builder._compile(torch, self.root, role, source)
                        else:
                            builder._compile(torch, None, self.root, role, source)
                    self.assertFalse(q.todo)
                    self.assertTrue(all(not s.binary.exists() for s in requests))


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(harness, "probe", probe._runner),
            patch.object(harness, "example", example),
        ):
            harness.Probe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text(f"{probe.NAME} 768 worker-2\n")

    read = harness.Probe.read

    def test_scope(self):
        self.assertNotEqual(self.pin, probe.PRIOR)
        self.assertEqual(self.script.count('available "$4"'), 2)
        self.assertEqual(self.script.count("sbatch --parsable --time=00:10:00"), 1)
        batch = (self.snapshot / "scripts/openbind/profiling/hopper.sbatch").read_text()
        for required in (
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--cpus-per-task=8",
            "--mem=64G",
            "--time=00:10:00",
            "--no-requeue",
            "umask 077",
            "tpf_parallel_build | tee check.log\ntouch verified",
        ):
            self.assertIn(required, batch)
        self.assertFalse(any(self.snapshot.rglob("*.pt")))
        self.assertFalse(any(self.snapshot.rglob("*.so")))

    def test_both_readers(self):
        read = self.read()
        self.assertEqual(read.returncode, 0, read.stderr)
        data = json.loads(read.stdout)
        self.assertEqual(
            data,
            dict(
                job_id=9991,
                experiment=probe.NAME,
                manifest_sha256=self.pin,
                **example(),
            ),
        )
        self.assertIs(probe.validate(self.folder, data, 9991), data)
        text = probe.report(self.folder, data, 9991)
        self.assertIn("116.12 s", text)
        self.assertIn("All eight process lifetimes overlapped for 93.97 s", text)
        with self.assertRaises(ValueError):
            probe.validate(self.folder, data, 9990)
        path = self.result / "check.log"
        altered = example()
        altered["commands"][2]["role"] = "changed"
        path.write_text(json.dumps(altered))
        try:
            self.assertNotEqual(self.read().returncode, 0)
        finally:
            path.write_text(json.dumps(example()))
