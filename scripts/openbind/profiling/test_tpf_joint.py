"""Portable evidence checks plus optional CPU SM90a and replay rehearsals."""

import ctypes as ct
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_dkv, test_tpf_pv
from scripts.openbind.profiling import tpf_joint as joint


def example():
    forward = test_tpf_pv.example()
    backward = test_tpf_dkv.example()
    machine = forward["machine"]
    for key, row in machine.items():
        row.update(driver_static_shared=1024, max_blocks_per_sm=5)
        if key != "wheel":
            row.update(spill_load_bytes=0, spill_store_bytes=0)
    backward["machine"]["joint"] = dict(
        backward["machine"]["dkv"],
        static_shared=3072,
        driver_static_shared=2048,
    )
    backward["binary_sha256"].update(stock="c" * 64, dkv="d" * 64, joint="e" * 64)
    times = dict(
        wheel=[2.5, 8.0, 10.5],
        stock=[2.5, 8.25, 10.75],
        pv_dkv=[2.25, 7.5, 9.75],
        joint=[2.25, 7.25, 9.5],
    )
    samples = {k: [v.copy() for _ in range(24)] for k, v in times.items()}
    return dict(
        **deepcopy(joint.PROTOCOL),
        binary_sha256=dict(
            forward=forward["binary_sha256"], backward=backward["binary_sha256"]
        ),
        machine=dict(forward=machine, backward=backward["machine"]),
        tools=backward["tools"],
        forward_launches=dict.fromkeys(joint.ARMS, 29),
        launches=dict.fromkeys(joint.ARMS, 29),
        samples_ms=samples,
        median_ms=times,
        paired=joint.summarize(samples),
    )


class Evidence(unittest.TestCase):
    def test_reconciliation(self):
        row = joint.validate(json.loads(json.dumps(example())))
        self.assertEqual(row["paired"]["wheel"]["wins"], [24, 24, 24])
        self.assertEqual(row["paired"]["pv_dkv"]["median_saved_ms"], [0, 0.25, 0.25])
        self.assertEqual(
            set(map(tuple, row["orders"])), set(itertools.permutations(joint.ARMS))
        )
        for i in range(0, 24, 4):
            for column in zip(*row["orders"][i : i + 4], strict=True):
                self.assertCountEqual(column, joint.ARMS)
        for path, value in (
            (["grid", "forward", 0], 11),
            (["grid", "backward", 3, 2], 56),
            (["machine", "forward", "pv", "spill_load_bytes"], 1),
            (["machine", "forward", "stock", "pv_warpgroup"], 4),
            (["machine", "forward", "wheel", "max_blocks_per_sm"], 4),
            (["machine", "backward", "joint", "static_shared"], 1024),
            (["machine", "backward", "joint", "driver_static_shared"], 2048.0),
            (["machine", "backward", "joint", "max_blocks_per_sm"], 1),
            (["machine", "backward", "joint", "transposed_per_group"], [0, 0]),
            (["machine", "backward", "dkv", "hgmma"], 8),
            (["binary_sha256", "backward", "joint"], "b" * 64),
            (["source_sha256", "backward", "joint"], joint.stats.DKV),
            (["forward_launches", "joint"], 28),
            (["launches", "pv_dkv"], 28),
            (["modules", "pv_dkv", 0], "stock"),
            (["orders", 2], row["orders"][3]),
            (["rng_equal"], 1),
            (["exact", 6], "unknown"),
            (["samples_ms", "joint", 9, 2], 3.5),
            (["samples_ms", "stock", 21, 0], float("nan")),
            (["median_ms", "wheel", 0], 0.5),
            (["paired", "pv_dkv", "wins", 0], 1),
            (["extra"], 1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                changed = example()
                obj = changed
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] = value
                joint.validate(changed)

    @unittest.skipUnless(find_spec("torch"), "CPU torch")
    def test_real_timer_fake_extensions(self):
        import torch

        from scripts.openbind.profiling import hopper_attention

        dkv = joint.dkv
        values = tuple(torch.ones(1, 768) for _ in range(5))
        changed = False
        path = []

        def module(key, name, kind):
            def run(*args):
                path.append((kind, key))
                heads = args[5:8] if kind == "f" else args[8:12]
                for i, t in enumerate(heads):
                    t.fill_(i + 1)
                if key == "joint" and changed:
                    heads[-1][0, 0] = -5

            return SimpleNamespace(__file__=kind, **{name: run})

        fwd, bwd = joint.pv.cache.ENTRY, joint.sr.ENTRY
        f = {k: module(k, fwd, "f") for k in joint.DIRECTIONS["forward"]}
        b = {k: module(k, bwd, "b") for k in joint.DIRECTIONS["backward"]}
        original = getattr(f["wheel"], fwd)
        backward = SimpleNamespace(__file__="sr", _EXTENSION=b["wheel"])
        backward.load_extension = lambda: backward._EXTENSION
        attention = SimpleNamespace(
            __file__="adapter",
            _forward_extension=lambda: f["wheel"],
            _delta_extension=lambda: SimpleNamespace(__file__="delta"),
            distributed_execution_flag=lambda _: True,
        )

        def op(q, k, v, res_mask, pair_bias):
            out = torch.empty_like(q)
            getattr(f["wheel"], fwd)(
                q,
                k,
                v,
                res_mask,
                pair_bias,
                out,
                torch.empty_like(q),
                torch.empty_like(q),
            )
            return out

        def grads(y, inputs, dy):
            dst = tuple(torch.empty_like(y) for _ in inputs)
            getattr(backward.load_extension(), bwd)(
                *[None] * 8, *dst, *[None] * 4, *dkv.PLAN
            )
            return dst

        api = SimpleNamespace(
            __version__=joint.PROTOCOL["tpf"],
            _triangle_attention=attention,
            triangle_dq_dbias=backward,
            is_triangle_attention_supported=lambda *_: (True, None),
            turbo_attention=op,
        )

        def event(**kw):
            t = next(times)
            return SimpleNamespace(
                time=t,
                record=lambda: None,
                synchronize=lambda: None,
                elapsed_time=lambda other: other.time - t,
            )

        fake = SimpleNamespace(
            get_rng_state=torch.get_rng_state,
            equal=torch.equal,
            isfinite=torch.isfinite,
            bfloat16=torch.bfloat16,
            cuda=SimpleNamespace(get_rng_state=torch.get_rng_state, Event=event),
            autocast=lambda *a, **kw: nullcontext(),
            autograd=SimpleNamespace(grad=grads),
        )

        def bound(*_):
            return dkv.run(fake, dict(amp=False, grad=values[0]), None)

        fixture = example()
        build = {k: fixture[k] for k in ("machine", "binary_sha256", "tools")}
        modules = dict(forward=f, backward=b)
        pins = dkv.cache.PINS
        digests = pins | dict(sr=dkv.ADAPTER, f=pins["forward"], b=pins["backward"])
        saved = (dkv.ARMS, dkv.PROTOCOL, dkv.validate, dkv.compile_arms)
        with (
            patch.dict(sys.modules, {"turbopairformer": api}),
            patch.object(hopper_attention, "tensors", return_value=values),
            patch.object(joint.sr, "digest", digests.__getitem__),
            patch.object(joint, "build", return_value=(modules, build)),
            patch.object(dkv, "inputs_ok") as sr,
            patch.object(joint.pv, "inputs_ok") as pv,
            patch.object(dkv, "main", bound),
        ):
            times = iter([0, 2.5, 10.5])
            record = joint.main(None)
            self.assertEqual(record["forward_launches"], record["launches"])
            self.assertEqual((pv.call_count, sr.call_count), (116, 4))
            order = list(joint.ARMS) + sum(joint.ORDERS[:4] + joint.ORDERS, [])
            self.assertEqual(
                path,
                [
                    (k, s)
                    for arm in order
                    for k, s in zip("fb", joint.ROUTES[arm], strict=True)
                ],
            )
            changed = True
            path.clear()
            times = iter([0, 2.5, 10.5])
            with self.assertRaises(ValueError):
                joint.main(None)
            self.assertEqual(len(path), 8)
            self.assertIs(getattr(f["wheel"], fwd), original)
            self.assertIs(backward._EXTENSION, b["wheel"])
            self.assertEqual(
                (dkv.ARMS, dkv.PROTOCOL, dkv.validate, dkv.compile_arms), saved
            )

    @unittest.skipUnless(
        find_spec("turbopairformer") and find_spec("triton"), "SM90a toolkit"
    )
    def test_active_wheels(self):
        from scripts.openbind.profiling import test_tpf_dkv_variant as offline

        tool = offline._BIN / "cuobjdump"
        if not (tool.is_file() and offline._FILE.is_file()):
            self.skipTest("missing cuobjdump")
        for direction, kind in (("forward", "forward"), ("backward", "dq_dbias")):
            (binary,) = (offline._FILE.parent / "_ext").glob(f"*{kind}*.so")
            if joint.sr.digest(binary) != joint.dkv.cache.PINS[direction]:
                self.skipTest("unexpected wheel")

            def inspect(_, cubin, symbol, row, direction=direction):
                self.assertTrue(cubin.is_file())
                if direction == "forward":
                    self.assertIn(joint.pv.SYMBOL, symbol)
                    self.assertEqual(
                        (joint.dkv.SHARED, joint.dkv.THREADS), (38400, 128)
                    )
                    return dict(driver_static_shared=1024, max_blocks_per_sm=5)
                self.assertIn(joint.dkv.SYMBOL, symbol)
                self.assertEqual((joint.dkv.SHARED, joint.dkv.THREADS), (110848, 256))
                return dict(driver_static_shared=0, max_blocks_per_sm=2)

            with (
                tempfile.TemporaryDirectory() as temp,
                patch.object(joint.dkv, "TOOL", str(tool)),
                patch.object(joint.dkv, "occupancy", inspect),
            ):
                joint.inspect_binary(None, Path(temp), binary, direction, "wheel", None)

    @unittest.skipUnless(
        find_spec("turbopairformer") and find_spec("triton"), "SM90a toolkit"
    )
    def test_joint_cubin(self):
        from scripts.openbind.profiling import test_tpf_dkv_variant as offline

        tool = offline._BIN / "cuobjdump"
        assembler = offline._BIN / "ptxas"
        if not all(p.is_file() for p in (tool, assembler, offline._RTC, offline._FILE)):
            self.skipTest("missing NVRTC or SM90a toolkit")
        variant = joint.stats.transform(offline._FILE.read_bytes())
        nv = ct.CDLL(str(offline._RTC))
        register = nv.nvrtcAddNameExpression

        def select(handle, name):
            return register(
                handle, name.replace(b"leaf_kernel<", b"leaf_kernel_stats<")
            )

        with (
            patch.object(nv, "nvrtcAddNameExpression", select),
            tempfile.TemporaryDirectory() as scratch,
        ):
            ptx = Path(scratch) / "active.ptx"
            binary = ptx.with_suffix(".cubin")
            ptx.write_bytes(offline._compile(nv, variant, [offline._TARGET]))
            asm = subprocess.run(
                [assembler, "-arch=sm_90a", "-v", ptx, "-o", binary],
                capture_output=True,
                text=True,
                check=True,
                timeout=45,
            )
            sass, usage = (
                subprocess.check_output([tool, flag, binary], text=True, timeout=45)
                for flag in ("--dump-sass", "--dump-resource-usage")
            )
            # Bare NVRTC cubins omit the host namespace and fatbin arch header.
            self.assertIn("code for sm_90a", sass)
            with patch.object(joint.dkv, "SYMBOL", joint.STATS_SYMBOL[:-1]):
                symbol, row = joint.dkv.disassembly("arch = sm_90a\n" + sass, usage)
            row.update(joint.dkv.spills(asm.stderr, symbol, row))
            joint.verify_machine(
                "backward",
                "joint",
                dict(row, max_blocks_per_sm=2, driver_static_shared=2048),
            )
