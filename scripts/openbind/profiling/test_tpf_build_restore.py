"""CPU fixtures for the private builder, staged copies and isolated ranks."""

import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_build_restore as probe
from scripts.openbind.profiling.test_tpf_joint_build import example as receipt

builder = probe.builder


def example():
    hashes = probe._digest({k: k.encode() for k in probe.FILES})
    return dict(
        version=1,
        crop=768,
        text_sha256=probe.PINS.copy(),
        file_sha256=hashes,
        file_bytes={k: 1024 for k in hashes},
        cold_build_s=301.0,
        cold_verify_s=0.07,
        restores=[
            dict(
                trial=i,
                stage_s=0.1,
                init_s=2.0,
                verify_s=0.02,
                load_s=0.05,
                process_s=3.0,
                file_sha256=hashes.copy(),
            )
            for i in range(1, 6)
        ],
    )


class Evidence(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(probe.PINS, rerun.TPF_JOINT_TEXT)
        self.assertEqual(probe.validate(example()), example())

    def test_reject(self):
        for group, key, x in (
            (None, "version", True),
            (None, "crop", 768.0),
            (None, "extra", "path"),
            (None, "cold_build_s", 721.0),
            (None, "cold_verify_s", 0.0),
            (None, "restores", example()["restores"][:-1]),
            ("text_sha256", "forward", "9" * 64),
            ("file_sha256", "forward", "x" * 64),
            ("file_bytes", "backward", False),
            ("file_bytes", "manifest", 0),
            ("row", "trial", True),
            ("row", "file_sha256", {}),
            ("row", "stage_s", float("nan")),
            ("row", "init_s", float("inf")),
            ("row", "process_s", 1.0),
            ("row", "process_s", 61.0),
            ("row", "load_s", -1.0),
            ("row", "verify_s", 0.0),
            ("row", "private", "path"),
        ):
            data = example()
            target = (
                data
                if group is None
                else data["restores"][0]
                if group == "row"
                else data[group]
            )
            target[key] = x
            with self.subTest(key=key, x=x), self.assertRaises(ValueError):
                probe.validate(data)

    def test_fresh_isolated_process(self):
        response = example()["restores"][0]
        with (
            patch.object(subprocess, "Popen") as popen,
            patch.object(os, "killpg") as kill,
        ):
            child = popen.return_value.__enter__.return_value
            child.returncode = 0
            child.communicate.return_value = (json.dumps(response).encode(), None)
            pins = response["file_sha256"]
            row, _ = probe._process(Path.cwd(), pins, perf_counter() + 90)
            self.assertEqual(row, response)
            self.assertEqual(
                popen.call_args.args[0][:4], [sys.executable, "-I", "-B", "-c"]
            )
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            self.assertEqual(json.loads(child.communicate.call_args.args[0]), pins)
            self.assertLessEqual(child.communicate.call_args.kwargs["timeout"], 60)
            child.returncode = 1
            child.communicate.return_value = (
                b"",
                b'File "/private/tpf_joint_build.py", line 252, in build\nprivate',
            )
            with self.assertRaisesRegex(
                probe._ChildFailure, r"^cold build exit 1, source tpf_joint_build 252$"
            ):
                probe._process(Path.cwd(), None, perf_counter() + 90)
            child.communicate.side_effect = subprocess.TimeoutExpired("worker", 60)
            with self.assertRaises(subprocess.TimeoutExpired):
                probe._process(Path.cwd(), pins, perf_counter() + 90)
            kill.assert_called_once_with(child.pid, signal.SIGKILL)
            child.wait.assert_called_once_with(timeout=10)


class Scratch(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp")))
        self.root = base / "restore"
        self.root.mkdir(mode=0o700)
        self.enterContext(
            patch.dict(os.environ, TMPDIR=str(base), OF3_TPF_RESTORE=str(self.root))
        )
        self.proof = receipt(True)
        self.proof.update(text_sha256=probe.PINS, replica_sha256=probe.PINS)
        self.files = {k: (b"test binary " + k.encode()) for k in probe.PINS}
        self.loads = []
        self.folders = []
        self.inspections = []
        self.tools = dict(builder.TOOLS)
        cuda = SimpleNamespace(
            device_count=lambda: 1,
            set_device=lambda d: self.assertEqual(d, 0),
            get_device_name=lambda: builder.joint.PROTOCOL["gpu"],
            get_device_capability=lambda: (9, 0),
            synchronize=lambda: None,
        )
        self.t = SimpleNamespace(
            cuda=cuda, __version__=builder.joint.PROTOCOL["torch"], empty=MagicMock()
        )
        self.enterContext(patch.dict(sys.modules, torch=self.t))
        self.enterContext(patch.object(probe, "_process", self.process))
        self.enterContext(patch.object(builder, "build", self.build))
        self.enterContext(patch.object(builder, "load", self.load))
        self.enterContext(patch.object(subprocess, "run", self.extract))
        self.enterContext(patch.object(subprocess, "check_output", self.version))
        self.enterContext(patch.object(builder, "text_digest", self.digest))

    def version(self, cmd, *, timeout, **kw):
        self.assertGreater(timeout, 0)
        self.assertLessEqual(timeout, 20)
        self.assertEqual(cmd[1], "--version")
        return "release V" + self.tools[Path(cmd[0]).name]

    def extract(self, cmd, *, cwd, timeout, check, **kw):
        self.assertTrue(check)
        self.assertEqual(cmd[:3], [builder.dkv.TOOL, "--extract-elf", "all"])
        self.assertLessEqual(timeout, 60)
        self.inspections.append(cmd[3].parent)
        (Path(cwd) / "sm90a.cubin").write_bytes(cmd[3].read_bytes())

    def digest(self, body, symbol):
        key = next(k for k in probe.PINS if builder.SYMBOLS[k] == symbol)
        self.assertEqual(body, self.files[key])
        return probe.PINS[key]

    def build(self, *, folder, expected):
        self.assertEqual(expected, rerun.TPF_JOINT_TEXT)
        self.assertEqual(list(folder.iterdir()), [])
        manifest = dict(receipt=self.proof, binary_sha256=probe._digest(self.files))
        for k, body in dict(self.files, manifest=json.dumps(manifest).encode()).items():
            path = folder / probe.FILES[k]
            path.write_bytes(body)
            path.chmod(0o400)
        return self.proof

    def load(self, *, folder, require_pinned):
        self.assertIs(require_pinned, True)
        self.loads.append(folder)
        return tuple(SimpleNamespace(__name__=n) for n in builder.NAMES.values())

    def process(self, folder, pins, end):
        self.assertGreater(end, perf_counter())
        self.folders.append(folder)
        buf = io.StringIO()
        with (
            chdir(folder),
            redirect_stdout(buf),
            patch.object(sys, "stdin", io.StringIO(json.dumps(pins))),
        ):
            probe._worker()
        result = json.loads(buf.getvalue())
        return result, 1.0

    def test_lifecycle(self):
        row = probe.run()
        self.assertEqual(len(set(self.folders)), 6)
        self.assertEqual(self.loads, self.folders[1:])
        self.assertEqual(self.inspections, [x for f in self.folders for x in (f, f)])
        self.assertEqual(self.t.empty.call_count, 5)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertNotIn(str(self.root), json.dumps(row))
        self.assertEqual(probe.validate(row), row)
        for k, body in self.files.items():
            self.assertEqual(row["file_bytes"][k], len(body))
            self.assertEqual(row["file_sha256"][k], probe._digest(self.files)[k])

    def test_deny_reuse(self):
        (self.root / "old.so").touch()
        with self.assertRaises(ValueError):
            probe.run()
        self.assertEqual(self.folders, [])
        self.root.chmod(0o750)
        with self.assertRaises(ValueError):
            probe._root()
        self.root.chmod(0o700)
        with patch.dict(os.environ, TMPDIR="/tmp"), self.assertRaises(ValueError):
            probe._root()

    def test_tool_source_and_text_failure(self):
        self.tools["nvcc"] = "13.1.0"
        with self.assertRaises(ValueError):
            probe.run()
        self.tools = dict(builder.TOOLS)
        with (
            patch.object(builder, "text_digest", return_value="0" * 64),
            self.assertRaises(ValueError),
        ):
            probe.run()
        self.proof = deepcopy(self.proof)
        self.proof["source_sha256"]["forward"] = "a" * 64
        with self.assertRaises(ValueError):
            probe.run()
        self.assertEqual(self.loads, [])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_tampered_target(self):
        original = probe._stage
        for fault in (
            "extra",
            "permissions",
            "hardlink",
            "symlink",
            "rewrite",
            "duplicate",
        ):

            def damaged(src, dst, *a, fault=fault):
                original(src, dst, *a)
                binary = dst / probe.FILES["forward"]
                manifest = dst / "build.json"
                if fault == "extra":
                    (dst / "extra").touch()
                elif fault == "permissions":
                    binary.chmod(0o600)
                elif fault == "hardlink":
                    (dst.parent / "other").hardlink_to(binary)
                elif fault == "symlink":
                    binary.unlink()
                    binary.symlink_to(src / binary.name)
                elif fault == "duplicate":
                    manifest.chmod(0o600)
                    manifest.write_bytes(b'{"receipt":{},' + manifest.read_bytes()[1:])
                    manifest.chmod(0o400)
                else:
                    binary.chmod(0o600)
                    binary.write_bytes(b"changed")
                    binary.chmod(0o400)
                    data = json.loads(manifest.read_bytes())
                    data["binary_sha256"]["forward"] = probe._digest({"x": b"changed"})[
                        "x"
                    ]
                    manifest.chmod(0o600)
                    manifest.write_text(json.dumps(data))
                    manifest.chmod(0o400)

            with (
                self.subTest(fault=fault),
                patch.object(probe, "_stage", damaged),
                self.assertRaises(ValueError),
            ):
                probe.run()
            self.assertEqual(self.loads, [])
            self.assertEqual(list(self.root.iterdir()), [])
