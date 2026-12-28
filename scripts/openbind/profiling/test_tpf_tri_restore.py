"""CPU checks for the disposable triangle startup adapter and isolated ranks."""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind import profiling
from scripts.openbind.profiling import rerun, tpf_tri_prefix
from scripts.openbind.profiling import tpf_tri_restore as adapter
from scripts.openbind.profiling.test_tpf_parallel_restore import DEVICES, ENV, Popen


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Run the staged worker and real builder.load in isolated interpreters.
# Substitute only CUDA, the installed package and native module execution.
CHILD = """
import importlib.machinery, os, time
from types import SimpleNamespace as NS
from scripts.openbind.profiling import tpf_parallel_restore as p
b = p.cold.builder
d = int(os.environ["CUDA_VISIBLE_DEVICES"])
props = NS(uuid=f"12345678-1234-1234-1234-{d:012x}", multi_processor_count=132)
cuda = NS(device_count=lambda:1, current_device=lambda:0, set_device=lambda n:None,
          synchronize=lambda:None, get_device_properties=lambda _:props,
          get_device_name=lambda:b.joint.PROTOCOL["gpu"],
          get_device_capability=lambda:(9,0))
sys.modules["torch"] = NS(cuda=cuda, __version__=b.joint.PROTOCOL["torch"],
                          empty=lambda *a,**kw:time.sleep(.35))
b._sources = lambda:None
b._version = lambda _:b.TOOLS["cuobjdump"]
b._inspect = lambda path,role:p.PINS[role]
def module(spec):
    key = next(k for k,v in b.NAMES.items() if v==spec.name)
    return NS(__file__=spec.origin,__name__=spec.name,**{b.ENTRIES[key]:lambda:None})
importlib.util.module_from_spec = module
importlib.machinery.ExtensionFileLoader.exec_module = lambda *a:None
original = b.load
def checked(*, folder, expected, require_pinned):
    assert expected==p.PINS and require_pinned is True and folder.name=="shared"
    time.sleep(.08)
    return original(folder, expected=expected, require_pinned=require_pinned)
b.load = checked
_worker()
"""


class Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = tpf_tri_prefix.pins()

    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp")))
        self.root = base / "restore"
        self.root.mkdir(mode=0o700)
        self.enterContext(
            patch.dict(
                os.environ, ENV, TMPDIR=str(base), OF3_TPF_RESTORE=str(self.root)
            )
        )
        self.folder = base / "scripts/openbind/profiling"
        self.folder.mkdir(parents=True)
        for name in (
            *tpf_tri_prefix.FILES,
            "tpf_build_restore.py",
            "tpf_parallel_restore.py",
        ):
            shutil.copyfile(rerun.HERE / name, self.folder / name)

    def prepare(self):
        adapter.adapt(self.folder, self.pins)
        cold = load(self.folder / "tpf_build_restore.py")
        with patch.object(profiling, "tpf_build_restore", cold, create=True):
            probe = load(self.folder / "tpf_parallel_restore.py")
        self.assertEqual(probe.FROZEN, rerun.sha(Path(cold.__file__)))
        self.assertEqual(probe.PINS, self.pins)
        self.assertEqual(set(cold.FILES), {"input", "output", "manifest"})
        return probe

    def test_preflight(self):
        with self.assertRaises(ValueError):
            adapter.adapt(rerun.HERE, self.pins)
        with self.assertRaises(ValueError):
            adapter.adapt(self.folder, dict(self.pins, input="a" * 64))
        path = self.folder / "tpf_parallel_restore.py"
        path.write_text(path.read_text() + "# stale\n")
        with self.assertRaises(ValueError):
            adapter.adapt(self.folder, self.pins)
        self.assertEqual(rerun.sha(self.folder / "tpf_build_restore.py"), adapter.COLD)
        path.unlink()
        path.symlink_to(rerun.HERE / path.name)
        with self.assertRaises(ValueError):
            adapter.adapt(self.folder, self.pins)

    def test_guards(self):
        p = self.prepare()
        self.assertEqual(p._devices(), DEVICES)
        self.assertEqual((p.cold.COLD, p.cold.WARM, p.cold.LIMIT), (720, 60, 1140))
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,0"),
            self.assertRaises(ValueError),
        ):
            p._devices()
        with self.assertRaises(TimeoutError):
            p.cold._inspect(self.root, perf_counter() - 1)
        with self.assertRaises(ValueError):
            adapter.adapt(self.folder, self.pins)

    def test_handshake(self):
        tags = tuple(f"{i:064x}".encode() for i in range(8))
        adapter._handshake(tags, tags, True)
        for broken, cause in (
            (tags[1:] + (b"",), "empty=1"),
            (tags[1:] + (b"E2-172",), "code=E2-172"),
            (tags[1:] + (tags[1],), "duplicate=1"),
            (tags[::-1], "changed=8"),
            (tags[1:] + (b"private details",), "invalid=1"),
        ):
            with self.subTest(cause), self.assertRaisesRegex(SystemExit, cause) as e:
                adapter._handshake(broken, tags, True)
            self.assertNotIn("private", str(e.exception))
            self.assertNotIn(tags[1].decode(), str(e.exception))

    def test_waves(self):
        p = self.prepare()
        c, b = p.cold, p.cold.builder
        seen = []

        def build(*, folder, expected):
            self.assertEqual(expected, self.pins)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], DEVICES[0])
            receipt = b._receipt(self.pins, dict(input=0, output=0), True)
            blobs = {k: k.encode() for k in p.PINS}
            manifest = dict(receipt=receipt, binary_sha256=c._digest(blobs))
            blobs["manifest"] = json.dumps(manifest).encode()
            for k, blob in blobs.items():
                path = folder / c.FILES[k]
                path.write_bytes(blob)
                path.chmod(0o400)
            return receipt

        def cold_worker(folder, expected, end):
            self.assertIsNone(expected)
            self.assertGreater(end, perf_counter())
            torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1))
            with (
                chdir(folder),
                patch.dict(sys.modules, torch=torch),
                patch.object(sys, "stdin", io.StringIO("null")),
                patch.object(b, "build", build),
                redirect_stdout(io.StringIO()) as output,
            ):
                c._worker()
            return json.loads(output.getvalue()), 1.0

        def extract(cmd, *, cwd, timeout, check, **kw):
            self.assertTrue(check and 0 < timeout <= 60)
            self.assertEqual(cmd[:3], [b.out.TOOL, "--extract-elf", "all"])
            (Path(cwd) / "test.sm_90a.cubin").write_bytes(cmd[3].read_bytes())

        def version(cmd, *, timeout, **kw):
            self.assertTrue(0 < timeout <= 20)
            return "release V" + b.TOOLS[Path(cmd[0]).name]

        def digest(blob, kernel):
            k = blob.decode()
            self.assertEqual(kernel, b.VARIANTS[k].KERNEL)
            return self.pins[k]

        def spawn(command, **kw):
            self.assertEqual(command[:4], [sys.executable, "-I", "-B", "-c"])
            self.assertTrue(command[-1].endswith("; _worker()"))
            seen.append(kw["env"]["CUDA_VISIBLE_DEVICES"])
            code = command[-1].removesuffix("; _worker()") + CHILD
            return Popen([*command[:-1], code], **kw)

        self.enterContext(patch.object(c, "_process", cold_worker))
        self.enterContext(patch.object(subprocess, "check_output", version))
        self.enterContext(patch.object(subprocess, "run", extract))
        self.enterContext(patch.object(subprocess, "Popen", spawn))
        self.enterContext(patch.object(b, "binary_text", digest))
        row = p.run()
        self.assertEqual(seen, list(DEVICES) * 7)
        self.assertNotIn(str(self.root), json.dumps(row))
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(p.validate(row)["text_sha256"], self.pins)
        with (
            patch.object(b, "binary_text", return_value="0" * 64),
            self.assertRaises(ValueError),
        ):
            p.run()
        self.assertEqual(seen, list(DEVICES) * 8)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reject_changed_file(self):
        p = self.prepare()
        for key, name in p.cold.FILES.items():
            path = self.root / name
            path.write_bytes(key.encode())
            path.chmod(0o400)
        hashes = p.cold._digest({k: k.encode() for k in p.cold.FILES})
        p._verify_shared(self.root, hashes)
        for key in hashes:
            with self.subTest(key=key), self.assertRaises(ValueError):
                p._verify_shared(self.root, hashes | {key: "f" * 64})
