"""Source contracts and optional offline CUDA checks for the PV experiment."""

import ctypes as ct
import hashlib
import re
import subprocess
import sysconfig
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_pv_variant as pv

_SITE = Path(sysconfig.get_path("purelib"))
_FILE = _SITE / "turbopairformer/turbopairformer_triangle_forward.cu"
_RTC = _SITE / "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
_INCLUDE = _SITE / "nvidia/cuda_runtime/include"
_BIN = _SITE / "triton/backends/nvidia/bin"
_TARGET = "32,true,true,true,true"


class Contracts(unittest.TestCase):
    def test_closed(self):
        for invalid in (None, "code", b"", b"abc", bytearray(b"abc")):
            with self.assertRaisesRegex(ValueError, "pinned"):
                pv.transform(invalid)
        with (
            patch.object(pv, "_generate", return_value=b"drift"),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            pv.transform(b"")

    def test_registers_and_descriptor(self):
        helper = pv._helper().decode("ascii")
        chunks = [s for s in helper.splitlines() if "mma_async" in s]
        self.assertEqual(len(chunks), 4)
        for k, op in enumerate(chunks):
            inputs = [int(r) for r in re.findall(r"%(\d+)", op)]
            self.assertEqual(
                inputs, [*range(16), *range(16 + 4 * k, 20 + 4 * k), 32 + k]
            )
            self.assertIn("keep, 1, 1, 1;", op)
        for array in ("d", "p"):
            coords = re.findall(rf"{array}\[(\d)\](?:\.values)?\[(\d)\]", helper)
            self.assertEqual(coords, [(str(i // 4), str(i % 4)) for i in range(16)])
        # Independent upper descriptor bits for MN-major 64-byte swizzle,
        # with the start of each [16,32] BF16 tile in 16-byte units.
        self.assertIn("(2ULL << 62) | (32ULL << 32) | (shared_u32(v) >> 4)", helper)
        steps = re.findall(r"base \+ (\d+)ULL", helper)
        self.assertEqual(steps, ["0", "64", "128", "192"])
        for slot in range(2):
            start = (64 * 40 + (2 + slot) * 64 * 32) * 2
            self.assertEqual(start % 1024, 0)
            addresses = set()
            for chunk, step in enumerate(steps):
                base = start + 16 * int(step)
                for row in range(16):
                    for atom in range(4):
                        offset = base + row * 64 + atom * 16
                        actual = offset ^ ((offset >> 3) & 0x30)
                        key = chunk * 16 + row
                        expected = start + key * 64 + 16 * (atom ^ ((key >> 1) & 3))
                        self.assertEqual(actual, expected)
                        addresses.add(actual)
            self.assertEqual(addresses, set(range(start, start + 4096, 16)))


def _ptx(nv, source, target):
    # NVRTC can instantiate the pinned device template without the host
    # launchers or Torch headers. Supply the 128-byte CUDA tensor-map ABI
    # and FP32 infinity normally provided by the driver and C++ headers.
    path2 = source.index(b"// Forward path 2:")
    program = (
        source[: source.index(b"#include")]
        + b"""
#include <cuda_bf16.h>
using uint64_t = unsigned long long;
using int64_t = long long;
using uint32_t = unsigned int;
struct alignas(64) CUtensorMap { uint64_t opaque[16]; };
namespace std {template<class T> struct numeric_limits {
    __device__ static T infinity() { return __int_as_float(0x7f800000); }
};}
"""
        + source[
            source.index(b"constexpr int kWarpSize") : source.index(
                b"// Forward path 1:"
            )
        ]
        + source[
            source.rindex(b"// -----", 0, path2) : source.index(
                b"// Shared-memory sizes"
            )
        ]
    )
    handle = ct.c_void_p()

    def check(rc):
        if rc:
            raise RuntimeError(f"NVRTC error {rc}")

    def get_bytes(size, read):
        n = ct.c_size_t()
        check(size(handle, ct.byref(n)))
        result = ct.create_string_buffer(n.value)
        check(read(handle, result))
        return result.value

    name = f"turbopairformer_triangle_forward_tma_kernel<{target}>".encode()
    opts = (b"--gpu-architecture=compute_90a", b"--std=c++17", b"-I" + bytes(_INCLUDE))
    check(
        nv.nvrtcCreateProgram(ct.byref(handle), program, b"offline.cu", 0, None, None)
    )
    try:
        check(nv.nvrtcAddNameExpression(handle, name))
        rc = nv.nvrtcCompileProgram(handle, len(opts), (ct.c_char_p * len(opts))(*opts))
        if rc:
            log = get_bytes(nv.nvrtcGetProgramLogSize, nv.nvrtcGetProgramLog)
            raise RuntimeError(log.decode())
        return get_bytes(nv.nvrtcGetPTXSize, nv.nvrtcGetPTX)
    finally:
        check(nv.nvrtcDestroyProgram(ct.byref(handle)))


@unittest.skipUnless(_FILE.is_file(), "Pinned TPF wheel unavailable")
class Pinned(unittest.TestCase):
    def test_scope(self):
        stock = _FILE.read_bytes()
        candidate = pv.transform(stock)
        self.assertEqual(hashlib.sha256(candidate).hexdigest(), pv.VARIANT)
        self.assertEqual(stock.splitlines()[0], candidate.splitlines()[0])
        self.assertIn(b"Modified", candidate.splitlines()[1])
        for value in (stock[:-1], stock + b"\n", candidate):
            with self.assertRaisesRegex(ValueError, "pinned"):
                pv.transform(value)
        # No change to original instructions, other than enclosing the
        # original PV for-loop in an if-constexpr fallback.
        restored = candidate
        for edit in (pv._NOTICE, pv._helper(), pv._SETUP, pv._SAVE, pv._WAIT):
            self.assertEqual(restored.count(edit), 1)
            restored = restored.replace(edit, b"")
        restored = restored.replace(pv._SUBMIT, b"        }\n", 1)
        self.assertTrue(restored == stock)
        start = candidate.index(b"// Stage 5:", candidate.index(b"// Forward path 2:"))
        cursor = start
        for token in (
            b"mbarrier_wait_parity",
            b"proxy_fence",
            b"weight_fragment[3]",
            b"of3_pv_rs(",
            b"quad_sum(",
            b"wgmma_wait_zero()",
            b"__syncthreads()",
            b"// Stage 6:",
        ):
            cursor = candidate.index(token, cursor) + len(token)

    @unittest.skipUnless(
        all(
            p.is_file()
            for p in (
                _RTC,
                _INCLUDE / "cuda_bf16.h",
                _BIN / "ptxas",
                _BIN / "cuobjdump",
            )
        ),
        "Requires local SM90a toolkit",
    )
    def test_offline_sm90a(self):
        stock = _FILE.read_bytes()
        candidate = pv.transform(stock)
        nv = ct.CDLL(str(_RTC))
        for target in (
            "16,true,true,true,true",
            "64,true,true,true,true",
            "32,false,true,true,true",
            "32,true,false,true,true",
            "32,true,true,false,true",
            "32,true,true,true,false",
        ):
            with self.subTest(target=target):
                fallback = _ptx(nv, candidate, target)
                self.assertNotIn(b"m64n32k16.f32.bf16.bf16", fallback)
                self.assertIn(b"mma.sync.aligned.m16n8k16", fallback)

        for variant, source in enumerate((stock, candidate)):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                ptx = Path(tmp) / "offline.ptx"
                cubin = ptx.with_suffix(".cubin")
                ptx.write_bytes(_ptx(nv, source, _TARGET))
                asm = subprocess.run(
                    [_BIN / "ptxas", "-arch=sm_90a", "-v", ptx, "-o", cubin],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertNotIn("warning", asm.stderr.lower())
                self.assertIn("0 bytes spill stores, 0 bytes spill loads", asm.stderr)
                sass = subprocess.check_output(
                    [_BIN / "cuobjdump", "--dump-sass", cubin],
                    text=True,
                    timeout=30,
                )
                self.assertEqual(sass.count("HGMMA.64x64x16.F32.BF16"), 2)
                self.assertEqual(sass.count("HGMMA.64x32x16.F32.BF16"), 4 * variant)
                self.assertEqual(sass.count(".tnspB"), 4 * variant)
                self.assertEqual(sass.count("HMMA.16816.F32.BF16"), 16 * (1 - variant))
                self.assertEqual(sass.count("LDSM.16.MT88.2"), 16 * (1 - variant))
                self.assertEqual(sass.count("WARPGROUP.ARRIVE"), 1 + variant)
                self.assertEqual(sass.count("WARPGROUP.DEPBAR.LE"), 1 + variant)
                self.assertNotRegex(sass, r"\b(LDL|STL)\b")
                if variant:
                    acc = re.findall(
                        r"HGMMA\.64x32x16\.F32\.BF16 (R\d+), R\d+, "
                        r"gdesc\[\w+\]\.tnspB, \1\b",
                        sass,
                    )
                    self.assertEqual((len(acc), len(set(acc))), (4, 1))
                    self.assertLess(
                        sass.rindex("HGMMA"), sass.rindex("WARPGROUP.DEPBAR.LE")
                    )
                    self.assertLess(
                        sass.rindex("WARPGROUP.DEPBAR.LE"), sass.rindex("BAR.SYNC")
                    )
