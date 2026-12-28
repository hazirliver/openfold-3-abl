"""Test private trimul artifact publication and rank checks without CUDA."""

import hashlib
import json
import os
import struct
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_tri_build as builder

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "docs/research/profiling/hopper-20261225/tpf-trimul-joint-768.json"
SITE = Path(sysconfig.get_path("purelib"))
TOOL = SITE / "triton/backends/nvidia/bin/cuobjdump"
PINS = dict(input="a" * 64, output="b" * 64)


def sass(roles):
    return "arch = sm_90a\n" + "".join(
        f"  Function : {role}\n"
        "    /*0000*/ HMMA.16816.F32.BF16 R0, R1 ; /* 0x1111111111111111 */\n"
        "                                          /* 0x2222222222222222 */\n"
        for role in roles
    )


class Evidence(unittest.TestCase):
    def test_raw_instructions(self):
        names = ["input"] + [f"k{i}" for i in range(10)]
        labels = b"\0"
        table = 64
        count = len(names) + 2
        image = bytearray(table + count * 64)
        image[:6] = b"\x7fELF\x02\x01"
        image[18:20] = b"\xbe\x00"
        struct.pack_into("<Q10xHHH", image, 40, table, 64, count, 1)
        code = b"\x11" * 8 + b"\x22" * 8
        for i, name in enumerate(names, 2):
            struct.pack_into(
                "<IIQ8xQQ", image, table + i * 64, len(labels), 1, 4, len(image), 16
            )
            image.extend(code)
            labels += f".text.{name}\0".encode()
        struct.pack_into(
            "<IIQ8xQQ", image, table + 64, 0, 3, 0, len(image), len(labels)
        )
        image.extend(labels)
        read = builder.binary_text
        image = bytes(image)
        self.assertEqual(
            read(image, "input"), builder.text_digest(sass(names), "input")
        )
        for i in (0, 8, 15):
            changed = bytearray(image)
            changed[image.index(code) + i] ^= 1
            self.assertNotEqual(read(bytes(changed), "input"), read(image, "input"))
        for bad in (
            image[:-1],
            image.replace(b"k2", b"k1"),
            image.replace(b".text.", b".data.", 1),
            image.replace(b"input", b"other"),
            image.replace(b"ELF", b"bad"),
        ):
            with self.assertRaises(ValueError):
                read(bad, "input")

    def test_reference(self):
        data = json.loads(EVIDENCE.read_bytes())
        self.assertIs(builder.reference(data), data)
        data["samples_ms"]["input"][0][0] += 1e-9
        with self.assertRaises(ValueError):
            builder.reference(data)

    def test_receipt(self):
        row = builder._receipt(PINS.copy(), dict(input=0, output=1), False)
        self.assertIs(builder.validate(row), row)
        for path, new in (
            (("pinned",), False),
            (("copies",), 1),
            (("arch",), "sm_90"),
            (("tools", "nvcc"), "0.1"),
            (("reference_sha256",), "0" * 64),
            (("source_sha256", "input"), "0" * 64),
            (("machine", "input", "HMMA"), 159),
            (("machine", "output", "stack"), 1),
            (("machine", "output", "local"), False),
            (("matching_9708_elf", "input"), 3),
            (("replica_sha256", "output"), PINS["input"]),
            (("private",), "forbidden"),
        ):
            bad = deepcopy(row)
            target = bad
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] = new
            with self.subTest(path=path), self.assertRaises(ValueError):
                builder.validate(bad)
        row["pinned"] = 1
        self.assertIs(builder.validate(row, PINS), row)
        for bad in (None, {}, dict(PINS, input=PINS["output"]), dict(PINS, input="x")):
            with self.assertRaises(ValueError):
                builder.validate(row, bad)

    def test_instruction_identity(self):
        names = ["input"] + [f"k{i}" for i in range(10)]
        dump = sass(names)
        check = builder.text_digest
        digest = check(dump, "input")
        self.assertEqual(check(sass(reversed(names)), "input"), digest)
        self.assertEqual(check(dump.replace("R1", "R2"), "input"), digest)
        for half in ("0x11", "0x22"):
            self.assertNotEqual(check(dump.replace(half, "0x33", 1), "input"), digest)
        for bad in (
            dump.replace("sm_90a", "sm_90"),
            dump.replace("k3", "k1"),
            dump.replace("k3", "input2"),
            dump.replace("input", "foreign"),
            dump.replace("/*0000*/", "/*0010*/", 1),
            dump.replace("0x2222222222222222", "0x12", 1),
            sass(names[:-1]),
        ):
            with self.assertRaises(ValueError):
                check(bad, "input")

    @unittest.skipUnless(
        TOOL.is_file() and (SITE / "turbopairformer").is_dir(),
        "Local TPF wheel and cuobjdump needed",
    )
    def test_wheel(self):
        sources = builder._sources()
        self.assertEqual(
            {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
            builder.SOURCE,
        )
        (binary,) = (SITE / "turbopairformer/_ext").glob("*trimul*so")
        dump = subprocess.check_output([TOOL, "--dump-sass", binary], text=True)
        with patch.object(builder.out, "TOOL", str(TOOL)):
            self.assertEqual(
                builder._extract(binary, "trimul_in_fwd_kernel"),
                builder.text_digest(dump, "trimul_in_fwd_kernel"),
            )
        self.assertEqual(
            builder.text_digest(dump, "trimul_in_fwd_kernel"),
            "fe5a3cd40d09e5e5a8f551e58b24a008d666d2714a2b101c3d475fa116093521",
        )


class Scratch(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.commands, self.imports = [], []
        self.pins = PINS.copy()
        self.corrupt = False
        self.arch = (9, 0)
        self.enterContext(patch.dict(os.environ, OF3_TPF_TRI=str(self.root)))
        torch = SimpleNamespace(
            __version__=builder.joint.PROTOCOL["torch"],
            __file__=__file__,
            compiled_with_cxx11_abi=lambda: True,
            cuda=SimpleNamespace(
                set_device=lambda index: self.assertEqual(index, 0),
                current_device=lambda: 0,
                get_device_capability=lambda: self.arch,
                get_device_name=lambda: builder.joint.PROTOCOL["gpu"],
                get_device_properties=lambda _: SimpleNamespace(
                    multi_processor_count=132
                ),
            ),
        )
        self.enterContext(patch.dict(sys.modules, torch=torch))
        sources = {k: k.encode() for k in builder.KEYS}
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}
        self.enterContext(patch.object(builder, "SOURCE", hashes))
        self.enterContext(patch.object(builder, "_sources", return_value=sources))

        def compile_once(command, *, cwd, stderr, timeout, **kwargs):
            self.commands.append(command)
            self.assertLessEqual(timeout, 180)
            self.assertIn("-gencode=arch=compute_90a,code=sm_90a", command)
            self.assertIn(builder.out.CUDA, command)
            (cwd / command[-1]).write_text(cwd.name)
            stderr.write("private diagnostic")

        def inspect(path, role):
            if self.corrupt and path.parent.name.endswith("_1"):
                return "c" * 64
            return self.pins[role]

        def module(spec):
            self.imports.append(spec.name)
            kind = next(k for k, name in builder.NAMES.items() if name == spec.name)
            return SimpleNamespace(
                __file__=spec.origin, **{builder.ENTRIES[kind]: lambda: None}
            )

        self.enterContext(patch.object(builder.subprocess, "run", compile_once))
        self.enterContext(
            patch.object(builder, "_version", lambda p: builder.TOOLS[Path(p).name])
        )
        self.enterContext(patch.object(builder, "_inspect", inspect))
        self.enterContext(
            patch.object(builder.importlib.util, "module_from_spec", module)
        )
        self.enterContext(patch("importlib.machinery.ExtensionFileLoader.exec_module"))

    def test_first_build(self):
        row = builder.build()
        self.assertIs(builder.validate(row), row)
        self.assertEqual(row["matching_9708_elf"], dict(input=0, output=0))
        self.assertNotIn(str(self.root), json.dumps(row))
        self.assertNotIn("private", json.dumps(row))
        with self.assertRaises(ValueError):
            builder.load()
        self.assertEqual(len(builder.load(require_pinned=False)), 2)
        with self.assertRaises(ValueError):
            builder.build()

    def test_pinned_and_read_only(self):
        row = builder.build(expected=PINS)
        self.assertIs(builder.validate(row, PINS), row)
        self.assertEqual(len(self.commands), 4)
        for n in (0, 2):
            self.assertEqual(self.commands[n], self.commands[n + 1])
        before = {p: p.stat().st_mtime_ns for p in self.root.iterdir()}
        self.assertEqual(len(before), 3)
        for _ in range(8):
            modules = builder.load(expected=PINS)
            self.assertTrue(callable(modules[0].trimul_in_fwd))
            self.assertTrue(callable(modules[1].trimul_out_fwd))
        self.assertEqual(len(self.commands), 4)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in before})

    def test_fail_before_publish(self):
        with self.assertRaises(ValueError):
            builder.build(expected=dict(PINS, input="c" * 64))
        self.assertFalse(list(self.root.iterdir()))
        self.corrupt = True
        with self.assertRaises(ValueError):
            builder.build()
        self.assertFalse(list(self.root.iterdir()))

    def test_fail_before_import(self):
        builder.build(expected=PINS)
        self.imports.clear()
        self.arch = (8, 0)
        with self.assertRaises(ValueError):
            builder.load()
        self.arch = (9, 0)
        with self.assertRaises(ValueError):
            builder.load(expected=dict(PINS, output="c" * 64))
        self.pins["output"] = "c" * 64
        with self.assertRaises(ValueError):
            builder.load()
        self.pins = PINS.copy()
        path = self.root / (builder.NAMES["output"] + builder.SUFFIX)
        path.chmod(0o600)
        with self.assertRaises(ValueError):
            builder.load()
        path.write_bytes(b"wrong")
        path.chmod(0o400)
        with self.assertRaises(ValueError):
            builder.load()
        self.assertFalse(self.imports)

    def test_owner_and_manifest(self):
        builder.build(expected=PINS)
        self.imports.clear()
        manifest = self.root / "build.json"
        manifest.chmod(0o600)
        text = manifest.read_text()
        manifest.write_text('{"receipt":{},' + text[1:])
        manifest.chmod(0o400)
        with self.assertRaises(ValueError):
            builder.load()
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            builder._private(None)
        self.assertFalse(self.imports)
