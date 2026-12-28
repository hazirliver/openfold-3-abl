"""Synthetic full-tile path and receipt checks, with no CUDA dependencies."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import stack_trimul_sass as audit


def sample():
    # The generic branch contains extra local operations that must not be counted.
    ops = ["NOP"] * (0xCA60 // 16)
    ops[0x7E00 // 16] = "@!P0 BRA P1, 0x86a0"
    ops[0x7F70 // 16] = "LDL.128 R16, [R99]"
    for i in range(16):
        slot = f"[R1+0x{16 + i * 16:x}]"
        ops[0x7CC0 // 16 + i] = f"STL.128 {slot}, RZ"
        ops[0x9100 // 16 + i] = f"STL.128 {slot}, R60"
    for i in range(128):
        ops[0x86A0 // 16 + i] = "HMMA.16816.F32.BF16 R0, R1"
    for i in range(32):
        ops[0x92C0 // 16 + i] = f"LDL.64 R14, [R1+0x{16 + i * 8:x}]"
    return ops


def read(ops):
    with patch.object(audit, "OUTPUT", audit.digest("\n".join(ops).encode())):
        return audit._output_128(ops)


class TestTrimulSass(unittest.TestCase):
    def test_traffic(self):
        row = read(sample())
        self.assertEqual(row["HMMA"], 128)
        self.assertEqual(row["local_bytes_per_thread"], 3 * 64 * 4)
        self.assertEqual(row["logical_local_bytes_768"], 864 * 1024**2)

    def test_bad_offsets_branch_or_width(self):
        for pc, bad in (
            (0x7CC0, "STL.128 [R1+0x20], RZ"),
            (0x7E00, "@P1 BRA 0x86a0"),
            (0x9100, "STL.128 [R1+0x10], RZ"),
            (0x92C0, "LDL.128 R14, [R1+0x10]"),
        ):
            ops = sample()
            ops[pc // 16] = bad
            with self.subTest(pc=pc), self.assertRaises(ValueError):
                read(ops)
        with self.assertRaises(ValueError):
            audit._output_128(sample())

    def test_manifest_and_binary_before_tool(self):
        with (
            patch.object(audit.Path, "read_bytes", return_value=b"changed"),
            patch.object(audit.subprocess, "check_output") as tool,
        ):
            with self.assertRaises(ValueError):
                audit.inspect("package", "tool")
            pin = audit.digest(b"changed")
            wheel = pin, {"trimul": audit.Path("library")}
            with (
                patch.object(audit.tpf_sass, "REVIEWED", pin),
                patch.object(audit.tpf_sass, "verify_package", return_value=wheel),
                self.assertRaises(ValueError),
            ):
                audit.inspect("package", "tool")
            tool.assert_not_called()

    def test_json(self):
        data = dict(
            binary_sha256=audit.BINARY,
            manifest_sha256=audit.tpf_sass.REVIEWED,
            output_128=read(sample()),
            symbols={},
        )
        fields = ("stack", "registers", "LDL", "STL", "LDGSTS", "HMMA")
        for role, values in (
            ("gate", (64, 128, 15, 10, 12, 240)),
            ("fold", (0, 14, 0, 0, 0, 0)),
            ("input", (40, 128, 3, 5, 0, 460)),
            ("output", (272, 128, 62, 61, 2, 156)),
        ):
            data["symbols"][role] = dict(
                zip(fields, values, strict=True),
                symbol_sha256=audit.SYMBOLS[role],
                UTMALDG=0,
                HGMMA=0,
                QGMMA=0,
            )
        self.assertEqual(audit.validate(data), data)
        for target, change in (
            (data, dict(path="private")),
            (data["symbols"]["input"], dict(symbol_sha256=audit.SYMBOLS["gate"])),
            (data["symbols"]["output"], dict(HGMMA=False)),
            (data["output_128"], dict(HMMA=156)),
            (data["output_128"], dict(logical_local_bytes_768=0)),
        ):
            with patch.dict(target, change), self.assertRaises(ValueError):
                audit.validate(data)
