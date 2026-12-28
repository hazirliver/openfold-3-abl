"""Synthetic SR backward evidence and optional CPU-only SM90a rehearsals."""

import ctypes as ct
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
from unittest.mock import Mock, patch

from scripts.openbind.profiling import tpf_dkv as dkv


def example():
    old = dict(
        registers=128,
        stack_bytes=32,
        static_shared=1024,
        driver_static_shared=0,
        max_blocks_per_sm=2,
        local=0,
        hgmma=8,
        hmma=48,
        ldsm_t=48,
        ldsm=4,
        transposed_per_group=[0, 0],
        local_loads=5,
        local_stores=5,
    )
    machine = dict(
        wheel=old,
        stock=dict(old, spill_load_bytes=28, spill_store_bytes=28),
        dkv=dict(
            old,
            stack_bytes=64,
            local_loads=14,
            local_stores=14,
            hgmma=16,
            hmma=16,
            ldsm_t=16,
            transposed_per_group=[0, 4, 0, 4],
            spill_load_bytes=60,
            spill_store_bytes=60,
        ),
    )
    times = dict(wheel=[2.5, 8.0, 10.5], stock=[2.5, 8.5, 11.0], dkv=[2.5, 7.5, 10.0])
    samples = {k: [v.copy() for _ in range(24)] for k, v in times.items()}
    return dict(
        **deepcopy(dkv.PROTOCOL),
        binary_sha256=dict(wheel=dkv.sr.WHEEL, stock="a" * 64, dkv="b" * 64),
        tools=dict(nvcc="13.0.88", cuobjdump="13.0.85"),
        machine=machine,
        samples_ms=samples,
        paired=dkv.summarize(samples),
        median_ms=times,
        launches=dict.fromkeys(dkv.ARMS, 29),
    )


class Evidence(unittest.TestCase):
    def test_validate(self):
        record = dkv.validate(json.loads(json.dumps(example())))
        self.assertEqual(record["paired"]["wheel"]["wins"], [0, 24, 24])
        self.assertEqual(record["paired"]["stock"]["median_saved_ms"], [0, 1, 1])
        self.assertEqual(len(set(map(tuple, record["orders"]))), 6)
        for path, value in (
            (["machine", "dkv", "hgmma"], 8),
            (["machine", "dkv", "ldsm_t"], 48),
            (["machine", "dkv", "max_blocks_per_sm"], 1),
            (["machine", "dkv", "transposed_per_group"], [4, 0, 4, 0]),
            (["machine", "stock", "spill_load_bytes"], -1),
            (["machine", "stock", "registers"], 129),
            (["machine", "wheel", "local_stores"], 0),
            (["machine", "wheel", "driver_static_shared"], False),
            (["source_sha256", "dkv"], "a" * 64),
            (["binary_sha256", "dkv"], "a" * 64),
            (["launches", "stock"], 28),
            (["dynamic_shared_bytes"], 111616),
            (["grid", 3, 2], 56),
            (["orders", 0], record["orders"][2]),
            (["exact", 4], "unknown"),
            (["rng_equal"], 1),
            (["samples_ms", "stock", 23, 0], float("nan")),
            (["samples_ms", "wheel", 22, 1], 0.1),
            (["samples_ms", "dkv", 5, 2], 0),
            (["paired", "wheel", "wins", 0], False),
            (["median_ms", "stock", 1], 8.0),
            (["extra"], 1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                row = example()
                item = row
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = value
                dkv.validate(row)

    def test_plan(self):
        torch = SimpleNamespace(
            device=lambda *_: 0,
            is_grad_enabled=lambda: False,
            float32=32,
            bfloat16=16,
        )
        q = (1, 768, 4, 768, 32)
        stats, bias = (2359296,), (1, 1, 4, 768, 768)
        shapes = (
            q,
            q,
            q,
            (1, 768, 768, 4, 32),
            stats,
            stats,
            (1, 768, 1, 1, 768),
            bias,
            q,
            q,
            q,
            bias,
            (132120576,),
            (12, 768, 4, 768, 32),
            (0,),
            (0,),
        )
        args = tuple(
            SimpleNamespace(
                shape=s,
                device=0,
                is_contiguous=lambda: True,
                data_ptr=lambda: 16,
                dtype=32 if i in (4, 5, 6, 11, 14, 15) else 16,
            )
            for i, s in enumerate(shapes)
        )
        dkv.inputs_ok(torch, args + (768, 56, 1))
        for plan in ((768, 55, 1), (768, 56, True), (384, 56, 1)):
            with self.assertRaises(ValueError):
                dkv.inputs_ok(torch, args + plan)
        for i, t in enumerate(args):
            with (
                self.subTest(index=i),
                patch.object(t, "data_ptr", lambda: 18),
                self.assertRaises(ValueError),
            ):
                dkv.inputs_ok(torch, args + dkv.PLAN)

    def test_driver_query(self):
        unloaded = Mock(return_value=0)

        def attribute(out, key, fn):
            out._obj.value = {1: 0, 4: 128}[key]
            return 0

        def occupancy(out, fn, threads, dynamic):
            self.assertEqual((threads, dynamic.value), (256, 110848))
            out._obj.value = 2
            return 0

        driver = SimpleNamespace(
            cuModuleLoad=lambda *_: 0,
            cuModuleGetFunction=lambda *_: 0,
            cuFuncSetAttribute=lambda fn, k, v: int((k, v) != (8, 110848)),
            cuFuncGetAttribute=attribute,
            cuOccupancyMaxActiveBlocksPerMultiprocessor=occupancy,
            cuModuleUnload=unloaded,
        )
        args = (driver, Path("module.cubin"), dkv.SYMBOL)
        result = dkv.occupancy(*args, dict(registers=128))
        self.assertEqual(result, dict(max_blocks_per_sm=2, driver_static_shared=0))
        with self.assertRaises(ValueError):
            dkv.occupancy(*args, dict(registers=127))
        self.assertEqual(unloaded.call_count, 2)

    def test_specialization(self):
        warp = "HGMMA.64x32x16.F32.BF16 R0, gdesc[UR0], RZ ;\n"
        group = "WARPGROUP.ARRIVE ;\n" + warp * 4 + "WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n"
        dump = (
            f"arch = sm_90a\n Function : {dkv.SYMBOL}\n"
            + group * 2
            + ("Function : other\nHMMA.16816.F32.BF16\n")
        )
        usage = f"Function {dkv.SYMBOL}: REG:128 STACK:32 SHARED:1024 LOCAL:0\n"
        name, row = dkv.disassembly(dump, usage)
        self.assertEqual((row["hgmma"], row["hmma"]), (8, 0))
        for invalid in (
            dump * 2,
            dump.replace("Lb1", "Lb0"),
            dump.replace("sm_90a", "sm_90"),
            dump.replace("HGMMA", "HMMA", 1),
        ):
            with self.assertRaises(ValueError):
                dkv.disassembly(invalid, usage)
        log = f"""ptxas info    : Function properties for {name}
    32 bytes stack frame, 28 bytes spill stores, 24 bytes spill loads"""
        self.assertEqual(
            dkv.spills(log, name, row), dict(spill_store_bytes=28, spill_load_bytes=24)
        )
        for invalid in (
            log * 2,
            log.replace(name, "other"),
            log.replace("32 bytes", "36 bytes"),
        ):
            with self.assertRaises(ValueError):
                dkv.spills(invalid, name, row)

    @unittest.skipUnless(
        find_spec("turbopairformer") and find_spec("triton"), "offline TPF toolkit"
    )
    def test_installed_wheel_and_rebuilds(self):
        from scripts.openbind.profiling import test_tpf_dkv_variant as fixture

        path = fixture._FILE
        tool = fixture._BIN / "cuobjdump"
        if not all(
            p.is_file() for p in (path, tool, fixture._RTC, fixture._BIN / "ptxas")
        ):
            self.skipTest("missing SM90a toolkit")
        (binary,) = (path.parent / "_ext").glob("*dq_dbias*.so")
        if dkv.sr.digest(binary) != dkv.sr.WHEEL:
            self.skipTest("different wheel")
        self.assertEqual(
            dkv.sr.digest(path.with_name("triangle_dq_dbias.py")), dkv.ADAPTER
        )

        def dump(binary):
            return [
                subprocess.check_output([tool, flag, binary], text=True, timeout=90)
                for flag in ("--dump-sass", "--dump-resource-usage")
            ]

        _, row = dkv.disassembly(*dump(binary))
        dkv.verify_machine(
            "wheel", dict(row, max_blocks_per_sm=2, driver_static_shared=0)
        )
        stock = path.read_bytes()
        nv = ct.CDLL(str(fixture._RTC))
        for arm, data in (("stock", stock), ("dkv", dkv.variant.transform(stock))):
            with tempfile.TemporaryDirectory() as tmp:
                ptx = Path(tmp) / "leaf.ptx"
                cubin = ptx.with_suffix(".cubin")
                ptx.write_bytes(fixture._compile(nv, data, [fixture._TARGET]))
                asm = subprocess.run(
                    [fixture._BIN / "ptxas", "-arch=sm_90a", "-v", ptx, "-o", cubin],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=45,
                )
                sass, usage = dump(cubin)
                # The isolated PTX fixture lacks the anonymous namespace and
                # the fatbin's arch line. The production parser requires both.
                self.assertIn("code for sm_90a", sass)
                with patch.object(dkv, "SYMBOL", dkv.SYMBOL[:-1]):
                    name, row = dkv.disassembly("arch = sm_90a\n" + sass, usage)
                row.update(dkv.spills(asm.stderr, name, row))
                dkv.verify_machine(
                    arm, dict(row, max_blocks_per_sm=2, driver_static_shared=0)
                )

    @unittest.skipUnless(find_spec("torch"), "CPU torch")
    def test_replay_and_restore(self):
        import torch

        from scripts.openbind.profiling import hopper_attention

        # CPU tensors exercise poisoning, exact bytes including signed zero,
        # entry dispatch and restoration. Timer and CUDA metadata are stubs.
        events = iter([0.0, 2.5, 10.0])

        def event(**kw):
            n = next(events)
            return SimpleNamespace(
                t=n,
                record=lambda: None,
                synchronize=lambda: None,
                elapsed_time=lambda other: other.t - n,
            )

        inputs = tuple(torch.ones(1, 768) for _ in range(5))
        grad = torch.ones_like(inputs[0])
        case = dict(grad=grad, amp=False)
        draws = []
        state = torch.zeros(1)
        changed = None

        def kernel(arm):
            def launch(*args):
                draws.append(arm)
                for i, t in enumerate(args[8:12]):
                    t.fill_(i + 1)
                args[11][0, 0] = -0.0 if changed == "dbias" and arm == "dkv" else 0.0
                if changed == "rng" and arm == "dkv":
                    state.add_(1)

            return SimpleNamespace(__file__="backward", **{dkv.sr.ENTRY: launch})

        modules = {arm: kernel(arm) for arm in dkv.ARMS}
        backward = SimpleNamespace(__file__="sr", _EXTENSION=modules["wheel"])
        backward.load_extension = lambda: backward._EXTENSION

        def forward(*args):
            for i, t in enumerate(args[5:]):
                t.fill_(i + 1)
            if changed == "lse" and backward._EXTENSION is modules["stock"]:
                args[6].zero_()

        wheel = SimpleNamespace(__file__="forward", **{dkv.cache.ENTRY: forward})
        attention = SimpleNamespace(
            __file__="adapter",
            _forward_extension=lambda: wheel,
            _delta_extension=lambda: SimpleNamespace(__file__="delta"),
            distributed_execution_flag=lambda _: True,
        )

        def op(q, k, v, res_mask, pair_bias):
            y = torch.empty_like(q)
            getattr(wheel, dkv.cache.ENTRY)(
                q,
                k,
                v,
                res_mask,
                pair_bias,
                y,
                torch.empty_like(q),
                torch.empty_like(q),
            )
            return y

        def gradients(y, x, dy):
            validate = [torch.empty_like(y) for _ in x]
            getattr(backward.load_extension(), dkv.sr.ENTRY)(
                *[None] * 8, *validate, *[None] * 4, *dkv.PLAN
            )
            return tuple(validate)

        api = SimpleNamespace(
            __version__=dkv.PROTOCOL["tpf"],
            _triangle_attention=attention,
            triangle_dq_dbias=backward,
            is_triangle_attention_supported=lambda *_: (True, None),
            turbo_attention=op,
        )
        fake = SimpleNamespace(
            bfloat16=torch.bfloat16,
            get_rng_state=torch.get_rng_state,
            equal=torch.equal,
            isfinite=torch.isfinite,
            cuda=SimpleNamespace(get_rng_state=state.clone, Event=event),
            autocast=lambda *a, **kw: nullcontext(),
            autograd=SimpleNamespace(grad=gradients),
        )
        fixture = example()
        build = {k: fixture[k] for k in ("tools", "binary_sha256", "machine")}
        digests = dkv.cache.PINS | dict(sr=dkv.ADAPTER)
        with (
            patch.dict(sys.modules, {"turbopairformer": api}),
            patch.object(hopper_attention, "tensors", return_value=inputs),
            patch.object(dkv.sr, "digest", digests.__getitem__),
            patch.object(dkv, "compile_arms", return_value=(modules, build)),
            patch.object(dkv, "inputs_ok") as observed,
        ):
            record = dkv.run(fake, case, None)
            self.assertEqual(observed.call_count, 3)
            self.assertEqual(record["launches"], dict.fromkeys(dkv.ARMS, 29))
            self.assertEqual(
                draws, list(dkv.ARMS) + sum(dkv.ORDERS[:4] + dkv.ORDERS, [])
            )
            for changed in ("lse", "dbias", "rng"):
                events = iter([0.0, 2.5, 10.0])
                draws.clear()
                with self.subTest(change=changed), self.assertRaises(ValueError):
                    dkv.run(fake, case, None)
                self.assertLessEqual(len(draws), 3)
                self.assertIs(backward._EXTENSION, modules["wheel"])
                self.assertIs(getattr(wheel, dkv.cache.ENTRY), forward)
