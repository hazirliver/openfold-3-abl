"""Exercise scratch creation and rank imports with no CUDA launches."""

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

from scripts.openbind.profiling import tpf_joint_build as builder

ROOT = Path(__file__).resolve().parents[3]
SITE = Path(sysconfig.get_path("purelib"))
TOOL = SITE / "triton/backends/nvidia/bin/cuobjdump"


def image(direction, body=b"X" * 16):
    """Tiny synthetic ELF64 containing two executable sections."""
    data = bytearray(576)
    data[:6], data[18:20] = b"\x7fELF\x02\x01", b"\xbe\0"
    struct.pack_into("<Q10xHHH", data, 40, 64, 64, 4, 1)
    names = b"\0.text.next\0.text." + builder.SYMBOLS[direction].encode() + b"\0"
    data[320 : 320 + len(names)] = names
    struct.pack_into("<IIQ8xQQ", data, 128, 0, 3, 0, 320, len(names))
    struct.pack_into("<IIQ8xQQ", data, 192, 1, 1, 6, 544, 16)
    struct.pack_into("<IIQ8xQQ", data, 256, 12, 1, 6, 560, 16)
    data[-16:] = body
    return bytes(data)


def example(pinned=False):
    folder = ROOT / "docs/research/profiling/hopper-20261225"
    data = json.loads((folder / "tpf-joint-768.json").read_bytes())
    pins = {k: builder.text_digest(image(k), builder.SYMBOLS[k]) for k in builder.KEYS}
    return dict(
        version=1,
        job=data["job_id"],
        arch=data["arch"],
        copies=2,
        tools=data["tools"],
        source_sha256={k: data["source_sha256"][k][v] for k, v in builder.KEYS.items()},
        machine={k: data["machine"][k][v] for k, v in builder.KEYS.items()},
        matching_9553_elf=dict(forward=0, backward=0),
        text_sha256=pins,
        replica_sha256=pins.copy(),
        pinned=int(pinned),
    )


class Checks(unittest.TestCase):
    def test_pins(self):
        doc = ROOT / "docs/research/profiling/hopper-20261225/tpf-joint-768.json"
        receipt = json.loads(doc.read_bytes())
        self.assertEqual(
            builder.HISTORICAL,
            {k: receipt["binary_sha256"][k][v] for k, v in builder.KEYS.items()},
        )
        row = example()
        self.assertEqual(builder.validate(row), row)
        for path, value in (
            (("copies",), 1),
            (("pinned",), False),
            (("tools", "nvcc"), "13.0.89"),
            (("source_sha256", "forward"), "f" * 64),
            (("replica_sha256", "backward"), "b" * 64),
            (("machine", "forward", "registers"), 92),
            (("machine", "backward", "spill_load_bytes"), 8),
            (("machine", "backward", "hgmma"), 12),
            (("matching_9553_elf", "forward"), 3),
            (("private",), "forbidden"),
        ):
            changed = deepcopy(row)
            dest = changed
            for key in path[:-1]:
                dest = dest[key]
            dest[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                builder.validate(changed)

    def test_instruction_bytes(self):
        binary = image("forward")
        symbol = builder.SYMBOLS["forward"]
        digest = builder.text_digest(binary, symbol)
        self.assertEqual(
            digest, builder.text_digest(binary + b"other metadata", symbol)
        )
        for i in (544, 575):
            changed = bytearray(binary)
            changed[i] ^= 1
            self.assertNotEqual(digest, builder.text_digest(bytes(changed), symbol))
        for corrupt in (binary[:-1], b"", image("backward")):
            with self.assertRaises(ValueError):
                builder.text_digest(corrupt, symbol)

    def test_anonymous_namespace(self):
        a = (
            b".text._ZN68_GLOBAL__N__55ffb650_35_turbopairformer_triangle_"
            b"forward_cu_d5dd553231turbopairformer_pack_qkv_kernelItEE"
        )
        b = a.replace(b"55ffb650", b"ab2b1111").replace(b"d5dd5532", b"789b01ba")
        self.assertNotEqual(a, b)
        self.assertEqual(builder._label(a), builder._label(b))
        for part in (b"forward", b"31", b"qkv", b"ItEE"):
            self.assertNotEqual(
                builder._label(a), builder._label(b.replace(part, b"x"))
            )
        other = a.replace(b"triangle", b"different")
        self.assertEqual(builder._label(other), other)

    @unittest.skipUnless(
        TOOL.is_file() and (SITE / "turbopairformer").exists(),
        "Local TPF wheel and cuobjdump needed",
    )
    def test_offline_wheel(self):
        self.assertEqual(set(builder._sources()), set(builder.KEYS))
        for stem, symbol in (
            ("forward", builder.pv.SYMBOL),
            ("dq_dbias", builder.dkv.SYMBOL),
        ):
            path = (
                SITE
                / "turbopairformer/_ext"
                / (f"_turbopairformer_{stem}_sm90a{builder.SUFFIX}")
            )
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run(
                    [TOOL, "--extract-elf", "all", path],
                    cwd=tmp,
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
                (cubin,) = Path(tmp).glob("*.cubin")
                self.assertEqual(
                    len(builder.text_digest(cubin.read_bytes(), symbol)), 64
                )


class Scratch(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.expected = example(True)
        self.pins = self.expected["text_sha256"]
        self.commands = []
        self.corrupt = False
        self.imported = []
        self.enterContext(patch.dict(os.environ, OF3_TPF_JOINT=str(self.root)))
        torch = SimpleNamespace(
            __version__=builder.joint.PROTOCOL["torch"],
            __file__=__file__,
            compiled_with_cxx11_abi=lambda: True,
            cuda=SimpleNamespace(
                set_device=lambda d: None,
                get_device_capability=lambda: (9, 0),
                get_device_name=lambda: builder.joint.PROTOCOL["gpu"],
            ),
            empty=lambda *args, **kwargs: None,
        )
        self.enterContext(patch.dict(sys.modules, torch=torch))
        self.enterContext(patch.object(builder.ctypes, "CDLL", return_value=None))
        self.enterContext(
            patch.object(
                builder,
                "_sources",
                return_value={k: (k + ".cu", k.encode()) for k in builder.KEYS},
            )
        )

        def compiler(command, *, cwd, stderr, **kwargs):
            self.commands.append(command)
            (cwd / command[-1]).write_text(cwd.name)
            stderr.write("details")

        def inspect(driver, folder, binary, direction, key, log):
            self.assertTrue(log.endswith("details"))
            body = b"B" if self.corrupt and folder.name.endswith("_1") else b"X"
            (folder / "one.cubin").write_bytes(image(direction, body * 16))
            return self.expected["machine"][direction]

        def load(spec):
            self.imported.append(spec.name)
            key = next(k for k, name in builder.NAMES.items() if name == spec.name)
            return SimpleNamespace(
                __file__=spec.origin, **{builder.ENTRIES[key]: lambda: None}
            )

        commands = SimpleNamespace(
            run=compiler,
            check_output=lambda cmd, **kwargs: "V" + builder.TOOLS[Path(cmd[0]).name],
        )
        self.enterContext(patch.object(builder, "subprocess", commands))
        self.enterContext(patch.object(builder.joint, "inspect_binary", inspect))
        self.enterContext(
            patch.object(builder.importlib.util, "module_from_spec", load)
        )
        self.enterContext(patch("importlib.machinery.ExtensionFileLoader.exec_module"))

    def test_handoff(self):
        result = builder.build(expected=self.pins)
        self.assertEqual(result, self.expected)
        self.assertEqual(len(self.commands), 4)
        for i in (0, 2):
            self.assertEqual(self.commands[i], self.commands[i + 1])
        self.assertNotIn(str(self.root), json.dumps(result))
        before = [f.stat().st_mtime_ns for f in sorted(self.root.iterdir())]
        for _ in range(8):
            self.assertEqual(len(builder.load()), 2)
        self.assertEqual(
            before, [f.stat().st_mtime_ns for f in sorted(self.root.iterdir())]
        )
        with self.assertRaises(ValueError):
            builder.build(expected=self.pins)
        self.imported.clear()
        target = self.root / (builder.NAMES["backward"] + builder.SUFFIX)
        target.chmod(0o600)
        target.write_bytes(b"wrong")
        target.chmod(0o400)
        with self.assertRaises(ValueError):
            builder.load()
        self.assertFalse(self.imported)

    def test_private(self):
        self.assertEqual(builder.build(), example())
        with self.assertRaises(ValueError):
            builder.load()
        self.assertEqual(len(builder.load(require_pinned=False)), 2)
        extra = self.root / "extra"
        extra.symlink_to(self.root / "build.json")
        with self.assertRaises(ValueError):
            builder.load(require_pinned=False)
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            builder._private(None)

    def test_changed_executable(self):
        with self.assertRaises(ValueError):
            builder.build(expected=dict(self.pins, backward="d" * 64))
        self.assertFalse(list(self.root.iterdir()))
        self.corrupt = True
        with self.assertRaises(ValueError):
            builder.build()
        self.assertFalse(list(self.root.iterdir()))


if __name__ == "__main__":
    unittest.main()
