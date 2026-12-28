"""Validate the forward product replay, without a GPU or the original capture."""

import subprocess
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

from scripts.openbind.profiling import tpf_pv as pv


def example():
    machine = {
        arm: dict(
            registers=96,
            stack_bytes=0,
            static_shared=2048,
            local=0,
            qk=2,
            pv_warpgroup=0,
            pv_warp=16,
            tma=6,
            ldsm_t=16,
            local_ops=0,
        )
        for arm in pv.ARMS
    }
    machine["pv"].update(pv_warpgroup=4, pv_warp=0, ldsm_t=0)
    times = dict(
        wheel=[2.5, 8.0, 10.5], stock=[2.75, 8.0, 10.75], pv=[2.25, 8.0, 10.25]
    )
    samples = {k: [v.copy() for _ in range(24)] for k, v in times.items()}
    return dict(
        **deepcopy(pv.PROTOCOL),
        binary_sha256=dict(wheel=pv.cache.PINS["forward"], stock="a" * 64, pv="b" * 64),
        tools=dict(nvcc="13.0.88", cuobjdump="13.0.88"),
        machine=machine,
        samples_ms=samples,
        paired=pv.summarize(samples),
        median_ms=times,
        launches=dict.fromkeys(pv.ARMS, 29),
    )


class TestProduct(unittest.TestCase):
    def test_results(self):
        q = pv.validate(example())
        self.assertEqual(q["paired"]["wheel"]["wins"], [24, 0, 24])
        self.assertEqual(q["paired"]["stock"]["median_saved_ms"], [0.5, 0.0, 0.5])
        self.assertEqual(len(set(map(tuple, q["orders"]))), 6)
        for path, value in (
            (["machine", "pv", "qk"], 6),
            (["machine", "pv", "pv_warpgroup"], 0),
            (["machine", "stock", "stack_bytes"], 1),
            (["grid", 1], True),
            (["orders", 1], q["orders"][0]),
            (["samples_ms", "pv", 2, 1], 0),
            (["samples_ms", "stock", 1, 0], float("nan")),
            (["paired", "wheel", "wins", 0], 1),
            (["binary_sha256", "pv"], "a" * 64),
            (["launches", "stock"], 28),
            (["exact", 0], "foo"),
            (["source_sha256", "stock"], "c" * 64),
            (["samples_ms", "wheel", 13, 2], 100),
            (["samples_ms", "wheel", 0, 0], 0.01),
            (["private"], 1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                row = example()
                sub = row
                for key in path[:-1]:
                    sub = sub[key]
                sub[path[-1]] = value
                pv.validate(row)

    def test_specialization(self):
        torch = SimpleNamespace(
            device=lambda *_: 0, is_grad_enabled=lambda: False, float32=32, bfloat16=16
        )
        q = (1, 768, 4, 768, 32)
        y = (1, 768, 768, 4, 32)
        shapes = (q, q, q, (1, 768, 1, 1, 768), (1, 1, 4, 768, 768), y, q[:-1], y)
        args = [
            SimpleNamespace(
                shape=s,
                device=0,
                is_contiguous=lambda: True,
                data_ptr=lambda: 16,
                dtype=32 if i in (3, 6) else 16,
            )
            for i, s in enumerate(shapes)
        ]
        pv.inputs_ok(torch, args)
        for i, a in enumerate(args):
            with self.subTest(i=i), self.assertRaises(ValueError):
                a.data_ptr = lambda: 18
                pv.inputs_ok(torch, args)
            a.data_ptr = lambda: 16

    def test_sass_scope(self):
        dump = (
            f"arch = sm_90a\nFunction : {pv.SYMBOL}\nHGMMA.64x32x16.F32.BF16\n"
            "Function : other\nHMMA.16816.F32.BF16\n"
        )
        usage = f"Function {pv.SYMBOL}:\n  REG:96 STACK:0 SHARED:2048 LOCAL:0"
        record = pv.disassembly(dump, usage)
        self.assertEqual(record["pv_warpgroup"], 1)
        self.assertEqual(record["pv_warp"], 0)
        for invalid in (
            dump + dump,
            dump.replace("sm_90a", "sm_90"),
            dump.replace("Lb1", "Lb0"),
        ):
            with self.assertRaises(ValueError):
                pv.disassembly(invalid, usage)

    @unittest.skipUnless(
        find_spec("turbopairformer") and find_spec("triton"), "offline TPF toolkit"
    )
    def test_installed_wheel(self):
        root = Path(find_spec("turbopairformer").origin).parent
        tool = Path(find_spec("triton").origin).parent / "backends/nvidia/bin/cuobjdump"
        if not tool.is_file():
            self.skipTest("missing cuobjdump")
        (binary,) = (root / "_ext").glob("*forward*.so")
        if pv.sr.digest(binary) != pv.cache.PINS["forward"]:
            self.skipTest("different TPF wheel")
        row = pv.disassembly(
            *(
                subprocess.check_output([tool, flag, binary], text=True, timeout=180)
                for flag in ("--dump-sass", "--dump-resource-usage")
            )
        )
        pv.verify_machine("wheel", row)
        self.assertEqual(row["registers"], 96)
