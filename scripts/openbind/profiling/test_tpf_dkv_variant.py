"""Stage G source contracts and optional CPU-only SM90a assembly checks."""

import ctypes as ct
import hashlib
import itertools
import re
import subprocess
import sysconfig
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_dkv_variant as dkv

_SITE = Path(sysconfig.get_path("purelib"))
_FILE = _SITE / "turbopairformer/turbopairformer_triangle_dq_dbias.cu"
_RTC = _SITE / "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
_INC = _SITE / "nvidia/cuda_runtime/include"
_BIN = _SITE / "triton/backends/nvidia/bin"
_TARGET = "32,true,true"


class Contracts(unittest.TestCase):
    def test_reject(self):
        for value in (None, [], "code", b"", b"stock", bytearray(b"code")):
            with self.assertRaisesRegex(ValueError, "pinned"):
                dkv.transform(value)
        with (
            patch.object(dkv, "_generate", return_value=b"foreign"),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            dkv.transform(b"")

    def test_registers(self):
        helper = dkv._helper().decode()
        # Per instruction, 16 D values in ascending channel order, four
        # packed A registers, and one transposed B descriptor.
        self.assertEqual(
            re.findall(r'"\+f"\((d[vk])\[(\d)\]\.values\[(\d)\]\)', helper),
            [
                (d, str(i), str(j))
                for d in ("dv", "dk")
                for i in range(4)
                for j in range(4)
            ],
        )
        self.assertEqual(
            re.findall(r'"r"\((p|ds)\[(\d)\]\[(\d)\]\)', helper),
            [
                (a, str(i), str(j))
                for a in ("p", "ds")
                for i in range(4)
                for j in range(2)
            ],
        )
        self.assertEqual(
            re.findall(r'"l"\((\w+) \+ (\d+)ULL\)', helper),
            [("do_base", "0"), ("q_base", "0"), ("do_base", "64"), ("q_base", "64")],
        )
        lines = [s for s in helper.splitlines() if "wgmma." in s]
        self.assertEqual(len(lines), 7)
        self.assertIn("wgmma.fence", lines[0])
        self.assertIn("wgmma.commit_group", lines[-2])
        self.assertIn("wgmma.wait_group.sync.aligned 0", lines[-1])
        for line, (d, a, b) in zip(
            lines[1:-2],
            ((0, 32, 48), (16, 40, 49), (0, 36, 50), (16, 44, 51)),
            strict=True,
        ):
            self.assertIn("m64n32k16.f32.bf16.bf16", line)
            self.assertIn("keep, 1, 1, 1;", line)
            self.assertEqual(
                list(map(int, re.findall(r"%(\d+)", line))),
                [*range(d, d + 16), *range(a, a + 4), b],
            )

    def test_swizzle(self):
        self.assertIn(b"(2ULL << 62) | (32ULL << 32)", dkv._helper())
        # Q and dO come after four 64-row planes each of resident K and V.
        # Check all 16-byte atoms, including both slots of both warpgroups
        # and both ping-pong buffers, against the original ldmatrix formula.
        addresses = set()
        for operand, parity, slot in itertools.product(range(2), range(2), range(4)):
            start = 32768 + operand * 16384 + parity * 8192 + slot * 2048
            self.assertEqual(start % 1024, 0)
            for row, atom in itertools.product(range(32), range(4)):
                offset = start + (row // 16 * 64 * 16) + row % 16 * 64 + 16 * atom
                actual = offset ^ ((offset >> 3) & 0x30)
                expected = start + 64 * row + 16 * (atom ^ ((row >> 1) & 3))
                self.assertEqual(actual, expected)
                addresses.add(actual)
        self.assertEqual(addresses, set(range(32768, 65536, 16)))


def _compile(nv, source, targets):
    # Compile the device templates as-is. No PyTorch headers, host wrapper,
    # driver context or GPU needed. Provide only missing host header types.
    program = (
        source[: source.index(b"#include")]
        + b"""
#include <cuda_bf16.h>
using uint64_t = unsigned long long;
using int64_t = long long;
using uint32_t = unsigned int;
namespace std {template<class T> struct numeric_limits {
    __device__ static T infinity() { return __int_as_float(0x7f800000); }
};}
"""
        + source[
            source.index(b"constexpr int kWarpSize") : source.index(
                b"// Fixed-order reductions:"
            )
        ]
    )
    handle = ct.c_void_p()

    def check(rc):
        if rc:
            raise RuntimeError(f"NVRTC error {rc}")

    def data(size, read):
        n = ct.c_size_t()
        check(size(handle, ct.byref(n)))
        result = ct.create_string_buffer(n.value)
        check(read(handle, result))
        return result.value

    names = [f"turbopairformer_sr_leaf_kernel<{t}>".encode() for t in targets]
    opts = (b"--gpu-architecture=compute_90a", b"--std=c++17", b"-I" + bytes(_INC))
    check(nv.nvrtcCreateProgram(ct.byref(handle), program, b"dkv.cu", 0, None, None))
    try:
        for name in names:
            check(nv.nvrtcAddNameExpression(handle, name))
        rc = nv.nvrtcCompileProgram(handle, len(opts), (ct.c_char_p * len(opts))(*opts))
        if rc:
            raise RuntimeError(
                data(nv.nvrtcGetProgramLogSize, nv.nvrtcGetProgramLog).decode()
            )
        return data(nv.nvrtcGetPTXSize, nv.nvrtcGetPTX)
    finally:
        check(nv.nvrtcDestroyProgram(ct.byref(handle)))


@unittest.skipUnless(_FILE.is_file(), "Pinned TPF wheel unavailable")
class Pinned(unittest.TestCase):
    def test_scope(self):
        stock = _FILE.read_bytes()
        trial = dkv.transform(stock)
        self.assertEqual(hashlib.sha256(trial).hexdigest(), dkv.VARIANT)
        self.assertEqual(trial.splitlines()[0], stock.splitlines()[0])
        self.assertIn(b"Modified", trial.splitlines()[1])
        for value in (stock[:-1], stock + b"\n", trial):
            with self.assertRaisesRegex(ValueError, "pinned"):
                dkv.transform(value)
        # Only insertions. Remove them in memory and recover the entire
        # source including launchers, shared allocation and reductions.
        shrunk = trial
        for insert in (dkv._NOTICE, dkv._helper(), dkv._START):
            self.assertEqual(shrunk.count(insert), 1)
            shrunk = shrunk.replace(insert, b"")
        end = shrunk.index(b"    }\n\n    // Publish the completed dBias")
        self.assertEqual(shrunk[end - len(dkv._END) : end], dkv._END)
        self.assertTrue(shrunk[: end - len(dkv._END)] + shrunk[end:] == stock)
        cursor = trial.index(b"void turbopairformer_sr_leaf_kernel(")
        for token in (
            b"sr_cp_async_wait_all()",
            b"wg_proxy_fence()",
            b"__syncthreads()",
            b"wg_wgmma_wait_zero()",
            b"packed_score_gradients[column][half]",
            b"// G. dV",
            b"of3_dkv_rs(dv_accumulators",
            b"__syncthreads()",
            b"// H. Combine",
        ):
            cursor = trial.index(token, cursor) + len(token)

    @unittest.skipUnless(
        all(
            p.is_file()
            for p in (
                _RTC,
                _INC / "cuda_bf16.h",
                _BIN / "ptxas",
                _BIN / "cuobjdump",
            )
        ),
        "Requires local SM90a toolkit",
    )
    def test_offline_sm90a(self):
        nv = ct.CDLL(str(_RTC))
        stock = _FILE.read_bytes()
        trial = dkv.transform(stock)
        flags = ("true", "false")
        others = {
            ",".join(t) for t in itertools.product(("16", "32", "64"), flags, flags)
        }
        others.remove(_TARGET)
        original, fallback = (_compile(nv, s, sorted(others)) for s in (stock, trial))
        self.assertEqual(original.count(b".entry "), 11)
        self.assertTrue(original == fallback, "Non-target PTX changed")
        for changed, source in enumerate((stock, trial)):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                ptx = Path(tmp) / "dkv.ptx"
                cubin = ptx.with_suffix(".cubin")
                ptx.write_bytes(_compile(nv, source, [_TARGET]))
                asm = subprocess.run(
                    [_BIN / "ptxas", "-arch=sm_90a", "-v", ptx, "-o", cubin],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
                self.assertNotIn("warning", asm.stderr.lower())
                regs = re.search(r"Used (\d+) registers", asm.stderr)
                self.assertLessEqual(int(regs[1]), 128)
                sass = subprocess.check_output(
                    [_BIN / "cuobjdump", "--dump-sass", cubin],
                    text=True,
                    timeout=30,
                )
                self.assertEqual(sass.count("HGMMA.64x32x16.F32.BF16"), 8 + 8 * changed)
                self.assertEqual(sass.count(".tnspB"), 8 * changed)
                self.assertEqual(sass.count("HMMA.16816.F32.BF16"), 48 - 32 * changed)
                self.assertEqual(sass.count("LDSM.16.MT88.2"), 48 - 32 * changed)
                self.assertEqual(sass.count("LDSM.16.M88.4"), 4)
                groups = re.findall(
                    r"WARPGROUP.ARRIVE(.*?)WARPGROUP.DEPBAR.LE \w+, 0x0",
                    sass,
                    re.S,
                )
                self.assertEqual(len(groups), 2 + 2 * changed)
                self.assertEqual([g.count("HGMMA") for g in groups], [4] * len(groups))
                if changed:
                    self.assertEqual([g.count(".tnspB") for g in groups], [0, 4, 0, 4])
                    for group in groups[1::2]:
                        # dV and dK each accumulate both chunks with history.
                        acc = re.findall(
                            r"HGMMA\.64x32x16\.F32\.BF16 (R\d+), R\d+, "
                            r"gdesc\[\w+\]\.tnspB, \1\b",
                            group,
                        )
                        self.assertEqual((len(acc), len(set(acc))), (4, 2))
                        self.assertEqual(acc[:2], acc[2:])
