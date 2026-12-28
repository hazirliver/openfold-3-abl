"""Synthetic five-update checks for stacked and single-change smoke runs."""

import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import pair_layout, rerun, verify_pair_grad
from scripts.openbind.profiling.test_compile_chunk import receipts as chunk_rows
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_verify_pair_grad import receipts as grad_rows


def layout():
    blocks = {"msa": 4, "trunk": 48, "confidence": 4}
    records = [
        dict(
            family=family,
            site=site,
            edge=edge,
            dtype="float32" if family == "confidence" else "bfloat16",
            shape=[1, 768, 768, 128],
            stride=[75497472, 98304, 128, 1],
            grad_enabled=1,
            count=n * (2 if family == "confidence" else 3),
        )
        for family, n in blocks.items()
        for site, edge in pair_layout._ORDER
    ]
    return dict(blocks=blocks, records=records)


def metrics(rank, audit, reference, run, turbo, crop=768):
    def lines(path, rows):
        path.write_text("".join(json.dumps(dict(r, rank=rank)) + "\n" for r in rows))

    name = f"rank-{rank:05d}.jsonl"
    draw = dict(
        tokens=crop,
        valid_tokens=crop - 68,
        preferred_chain_or_interface=["A"],
        pdb_id=["example"],
        crop_sha256=f"{rank:064x}",
        recycles=1,
    )
    lines(
        audit / name,
        (
            dict(draw, epoch=i // 200, batch_idx=i % 200, datapoint_index=rank)
            for i in range(400)
        ),
    )
    start = dict(
        event="start",
        step=200,
        epoch=1,
        world_size=8,
        device="H100",
        device_assignment=f"{rank:064x}",
        precision="bf16-mixed",
        matmul_precision="high",
        diffusion_samples=32,
        torch_version="2.10.0+cu128",
        requested_backends=dict(
            use_cueq_triangle_kernels=True,
            use_deepspeed_evo_attention=False,
            use_triton_triangle_kernels=False,
        ),
    )
    rows = [
        dict(
            event="update",
            epoch=1,
            step=i + 201,
            local_step=i + 1,
            lr=0.01,
            finite=True,
            loss=2.0,
            grad_norm=1.0,
            microbatches=[dict(draw, batch_idx=i)],
        )
        for i in range(200)
    ]
    lines(
        reference / "metrics" / name,
        [
            start,
            *rows,
            dict(event="epoch_end", step=400, epoch=1),
            dict(event="end", step=400),
        ],
    )
    if turbo:
        start["turbo_backend"] = "turbo"
        start["requested_backends"]["use_cueq_triangle_kernels"] = False
    start["device_assignment"] = f"{rank + 8:064x}"
    lines(run / "metrics" / (name + ".partial"), [start, *rows[:5]])


class StackPrefix(unittest.TestCase):
    def fixture(self, experiment):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        turbo = experiment != "loss-compile"
        chunks = experiment != "pair-grad"
        backend = "turbo" if turbo else "cueq"
        plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            experiment=experiment,
            candidate_name=experiment,
            candidate=backend,
            shared_prefetch=8,
            turbo_runtime=8399,
            crop=768,
        )
        plan.update(
            case="candidate-smoke",
            backend=backend,
            nodes=1,
            per_node=8,
            train_seed=42,
            jobs=[["candidate", "candidate-smoke", "markers"]],
            stop=205,
        )
        write(root / "plan.json", plan)
        run = root / "trial"
        reference = root / "runs/compare-cueq-768-8058"
        audit = root / "audit-8050"
        attempt = root / "attempt"
        for path in (run / "metrics", reference / "metrics", audit, attempt):
            path.mkdir(parents=True)
        (attempt / "job.log").write_text(
            "".join(
                f"OF3_PREFETCH rank={rank} workers=1 depth=8 persistent=False\n"
                for rank in range(8)
            )
        )
        calls = dict(
            _attention=818,
            _cueq_triangle_attn=376,
            _cueq_triangle_mult=328,
            _combine_projections=48,
        )
        if turbo:
            calls = {
                "_attention": 818,
                "turbo_attention": 360,
                "turbo_trimul": 360,
                "turbo_trimul_fallback": 16,
                "_cueq_triangle_attn": 16,
                "_combine_projections": 16,
                rerun.NORM_CALL: 492,
                rerun.GRAD_CALL: 468,
            }
        if chunks:
            calls.update({rerun.PREP_CALL: 1, rerun.CHUNK_CALL: 32})
        write(run / "dispatch.json", calls)
        for rank in range(8):
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("205")
            metrics(rank, audit, reference, run, turbo)
            if turbo:
                write(
                    out / "update-checks.json",
                    [dict(r, rank=rank, crop=768) for r in grad_rows()],
                )
                if rank == 0:
                    write(out / "pair-layout.json", layout())
            if chunks:
                write(
                    run / f"chunk-{rank:05d}.json",
                    [dict(r, rank=rank) for r in chunk_rows(True)],
                )
        env = dict(
            PAIR_ROOT=str(root),
            STAGE=str(root),
            ATTEMPT=str(attempt),
            RUN_KEY="candidate-smoke",
            MODE="markers",
            ARM=backend,
            OF3_TRIANGLE_BACKEND=backend,
            OF3_TRAIN_SEED="42",
            RUNTIME="8399",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            PARENT="parent-cueq-384-8051",
            STOP="205",
        )

        def check(**extra):
            output = io.StringIO()
            with (
                patch.dict(os.environ, env | extra, clear=True),
                patch.object(sys, "argv", ["prefix.py", run, audit, reference]),
                redirect_stdout(output),
            ):
                runpy.run_path(str(rerun.HERE / "prefix.py"))
            self.assertEqual(
                json.loads(output.getvalue()),
                dict(first=201, last=205, ranks=8, matched=40),
            )

        check()
        return check, attempt, run, reference

    def test_both_checks_required(self):
        check, attempt, run, reference = self.fixture("stack-compile")
        metric = run / "metrics/rank-00007.jsonl.partial"
        norm_input = '"site": "tri_att_start.layer_norm", "edge": "in", "dtype": '
        for path, before, after in (
            (attempt / "rank-7/update-checks.json", '"calls": 156', '"calls": 155'),
            (
                attempt / "rank-0/pair-layout.json",
                norm_input + '"bfloat16"',
                norm_input + '"float32"',
            ),
            (run / "chunk-00007.json", '"graphs": 1', '"graphs": 2'),
            (run / "dispatch.json", "468", "467"),
            (run / "dispatch.json", "360", "359"),
            (run / "dispatch.json", "32", "31"),
            (metric, '"turbo_backend": "turbo"', '"turbo_backend": null'),
            (metric, f'"{15:064x}"', f'"{14:064x}"'),
            (metric, '"world_size": 8', '"world_size": 7'),
            (metric, '"lr": 0.01', '"lr": 0.02'),
            (
                metric,
                '"use_cueq_triangle_kernels": false',
                '"use_cueq_triangle_kernels": true',
            ),
            (metric, '"recycles": 1', '"recycles": 2'),
            (metric, '"example"', '"other"'),
            (metric, '"finite": true', '"finite": false'),
            (metric, '"bf16-mixed"', '"32-true"'),
            (
                reference / "metrics/rank-00007.jsonl",
                '"use_cueq_triangle_kernels": true',
                '"use_cueq_triangle_kernels": false',
            ),
        ):
            with (
                self.subTest(path=path.name, before=before),
                replaced(path, before, after),
                self.assertRaises(ValueError),
            ):
                check()
        for change in (
            dict(ARM="cueq"),
            dict(PARENT="other"),
            dict(OF3_TRAIN_SEED="43"),
            dict(OF3_REPLAY="candidate-1"),
            dict(TORCHINDUCTOR_COMPILE_THREADS="4"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(**change)

    def test_separate_experiments(self):
        for name in ("loss-compile", "pair-grad"):
            with self.subTest(name=name):
                check, attempt, run, _ = self.fixture(name)
                if name == "loss-compile":
                    bad = (run / "dispatch.json", "376", "16")
                else:
                    bad = (attempt / "rank-7/update-checks.json", "156", "155")
                with replaced(*bad), self.assertRaises(ValueError):
                    check()

    def test_smoke_instrumentation(self):
        for rank in (0, 7):
            with (
                self.subTest(rank=rank),
                patch.dict(os.environ, OUT=".", MODE="markers", SLURM_PROCID=str(rank)),
                patch.dict(sys.modules, torch=SimpleNamespace()),
                patch.object(pair_layout, "install") as observe,
                patch.object(verify_pair_grad, "install") as verify,
            ):
                trace = runpy.run_path(str(rerun.HERE / "trace_rank.py"))
                state = SimpleNamespace(update_checks=None)
                model = object()
                trace["pair_smoke"](
                    state, model, dict(experiment="stack-compile", crop=768)
                )
                verify.assert_called_once_with(rank)
                self.assertEqual(state.update_checks, [])
                self.assertIs(state.grad_probe, verify.return_value)
                if rank == 0:
                    observe.assert_called_once_with(model)
                    self.assertEqual(state.layout_crop, 768)
                else:
                    observe.assert_not_called()
                observe.reset_mock()
                verify.reset_mock()
                trace["pair_smoke"](
                    SimpleNamespace(), model, dict(experiment="loss-compile")
                )
                observe.assert_not_called()
                verify.assert_not_called()
