"""Check the launch role, width, and independent archived coverage."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_attention_width as width


class Verify(unittest.TestCase):
    def test_roles(self):
        for size in (16, 32):
            for key, name in (("leaf", "sr_leaf"), ("forward", "triangle_forward_tma")):
                raw = f"_Z123turbopairformer_{name}_kernelILi{size}ELb1E".encode()
                self.assertEqual(width.role(raw), (size, key))
        for bad in ("sr_leaf_kernelILi160E", "triangle_forward_kernelILi16E", "gemm"):
            with self.assertRaises(ValueError):
                width.role(("turbopairformer_" + bad).encode())

    def test_archive(self):
        data = width.report()
        self.assertAlmostEqual(data["backward_combined_ms"], 107.6465092)
        self.assertAlmostEqual(data["final_250_ms"], 83.8850008)
        self.assertAlmostEqual(data["backward_attention_with_narrow_ms"], 1402.606216)

    def test_wheel_and_capture(self):
        class DB:
            def execute(self, sql):
                return rows

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = []
            libs = {}
            ids = {}
            for part, op in (("leaf", "sr_leaf"), ("forward", "triangle_forward_tma")):
                payload = b""
                for size in (16, 32):
                    name = f"anonymous_{size}_{part}"
                    raw = f"_ZN7turbopairformer_{op}_kernelILi{size}E"
                    payload += raw.encode() + b"\x00"
                    ids[size, part] = (
                        width.digest(name.encode())[:16],
                        width.digest(raw.encode()),
                        size,
                    )
                    rows.append((name, raw, size))
                file = root / f"_turbopairformer_{part}_sm90a.test.so"
                file.write_bytes(payload)
                libs[part] = (part, width.digest(payload))
            with patch.object(width, "LIBS", libs), patch.object(width, "IDS", ids):
                self.assertEqual(width.wheel(root), width.trace(DB()))
                row = rows.pop()
                with self.assertRaises(ValueError):
                    width.trace(DB())
                rows.append((*row[:2], 1))
                with self.assertRaises(ValueError):
                    width.trace(DB())
                file.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    width.wheel(root)
