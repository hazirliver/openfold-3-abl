"""CPU-only instrumentation and receipt tests for the 384 normalization probe."""

import json
import os
import runpy
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import norm384_probe as probe
from scripts.openbind.profiling import pair_layout, rerun, verify_pair_grad


def example():
    blocks = dict(msa=4, trunk=48, confidence=4)
    records = []
    for family, n in blocks.items():
        for grad in (1,) if family == "confidence" else (0, 1):
            for site, edge in pair_layout._ORDER:
                count = n * (2 if grad else 1)
                # Nonreentrant checkpointing can finish before the last return.
                if (
                    family != "confidence"
                    and grad
                    and edge == "out"
                    and site in ("pair_transition", "pair_block")
                ):
                    count = n
                stride = [18874368, 49152, 128, 1]
                if edge == "in" and site.startswith("tri_att_end"):
                    stride[1:3] = [128, 49152]
                records.append(
                    dict(
                        family=family,
                        site=site,
                        edge=edge,
                        grad_enabled=grad,
                        shape=[1, 384, 384, 128],
                        stride=stride,
                        count=count,
                        dtype="float32" if family == "confidence" else "bfloat16",
                    )
                )
    checks = []
    for rank in range(8):
        group = []
        for step in range(201, 206):
            layouts = {
                "dense/dense": 104,
                "dense/transposed": 0,
                "transposed/dense": 52,
                "transposed/transposed": 0,
            }
            checked = dict(input=156, weight=156, bias=156)
            group.append(
                dict(
                    rank=rank,
                    step=step,
                    crop=384,
                    first_only=False,
                    calls=156,
                    compared=156,
                    layouts=layouts,
                    compared_layouts=layouts.copy(),
                    checked=checked,
                    requested=checked.copy(),
                    finite=True,
                    within_tolerance=True,
                    relative_l2=dict(
                        input=0.0, weight=rank * 1e-6, bias=(step - 200) * 1e-6
                    ),
                    max_abs=dict(input=0.0, weight=step / 1e9, bias=(rank + 1) / 1e10),
                )
            )
        checks.append(group)
    calls = {
        rerun.NORM_CALL: 492,
        rerun.GRAD_CALL: 468,
        rerun.CLIP_CALL: 1,
        "openfold3.core.model.structure.diffusion_module:_TokenReplay.run": 20,
        "_attention": 434,
        "_combine_projections": 48,
        "_cueq_triangle_attn": 376,
        "_cueq_triangle_mult": 328,
    }
    return dict(blocks=blocks, records=records), checks, calls


def trace(rank):
    env = dict(
        SLURM_PROCID=str(rank),
        MODE="markers",
        OUT=".",
        RUN_KEY="candidate-smoke",
        STOP="205",
    )
    with (
        patch.dict(os.environ, env, clear=True),
        patch.dict(sys.modules, torch=SimpleNamespace()),
    ):
        return runpy.run_path(str(rerun.HERE / "trace_rank.py"))["pair_smoke"]


class NormProbeTest(unittest.TestCase):
    def test_install_reuses_existing_hooks(self):
        for rank in (0, 7):
            state = SimpleNamespace(update_checks=None)
            model = object()
            callback = trace(rank)
            observer = Mock(rank=rank, first_only=False)
            with (
                patch.object(pair_layout, "install") as layout,
                patch.object(
                    verify_pair_grad, "install", return_value=observer
                ) as grad,
            ):
                probe.install(state, model, callback)
                self.assertIs(state.grad_probe, observer)
                self.assertEqual(state.update_checks, [])
                if rank == 0:
                    layout.assert_called_once_with(model)
                    self.assertEqual(state.layout_crop, 384)
                else:
                    layout.assert_not_called()
                with self.assertRaises(ValueError):
                    probe.install(state, model, callback)
                grad.assert_called_once_with(rank)
                observer.remove.assert_not_called()

    def test_cleanup_after_partial_install(self):
        callback = trace(0)
        with (
            patch.object(pair_layout, "install") as layout,
            patch.object(verify_pair_grad, "install", side_effect=RuntimeError()),
        ):
            with self.assertRaises(RuntimeError):
                probe.install(SimpleNamespace(), object(), callback)
            layout.return_value.remove.assert_called_once_with()
            with self.assertRaises(ValueError):
                probe.install(SimpleNamespace(loop_checks=()), object(), callback)

    def test_aggregate(self):
        args = example()
        original = deepcopy(args)
        result = probe.validate(*args)
        self.assertEqual(args, original)
        self.assertEqual(result["compared"], 6240)
        self.assertEqual(result["rank_updates"], 40)
        self.assertEqual(result["checked"], dict(input=6240, weight=6240, bias=6240))
        self.assertEqual(result["layouts"]["dense/dense"], 4160)
        self.assertEqual(result["layouts"]["transposed/dense"], 2080)
        first = result["first_batch"]
        for k, n in dict(
            norm_calls=492,
            ordered_bf16=468,
            fp32=24,
            bf16_dense=312,
            bf16_transposed=156,
        ).items():
            self.assertEqual(first[k], n)
        self.assertAlmostEqual(result["relative_l2"]["weight"], 7e-6)
        self.assertAlmostEqual(result["relative_l2"]["bias"], 5e-6)
        self.assertEqual(
            result["max_abs"], dict(input=0.0, weight=205 / 1e9, bias=8e-10)
        )

        def numeric(row):
            for value in row.values():
                if isinstance(value, dict):
                    numeric(value)
                else:
                    self.assertIn(type(value), (float, int))

        numeric(result)

    def test_require_complete_and_exact_input_gradients(self):
        for key, value in (
            ("first_only", True),
            ("rank", 4),
            ("step", 204),
            ("crop", 768),
            ("calls", 155),
            ("finite", False),
            ("optimizer", {}),
            ("relative_l2", dict(input=1e-12, weight=0, bias=0)),
            ("max_abs", dict(input=1e-12, weight=0, bias=0)),
            ("relative_l2", dict(input=0, weight=1.01e-5, bias=0)),
            ("relative_l2", dict(input=0, weight=0, bias=float("nan"))),
        ):
            args = example()
            args[1][-1][-1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.validate(*args)
        args = example()
        args[1][2][3]["requested"]["input"] = args[1][2][3]["checked"]["input"] = 155
        verify_pair_grad.validate(args[1][2], 2)
        with self.assertRaises(ValueError):
            probe.validate(*args)
        layout, checks, calls = example()
        for field in ("layouts", "compared_layouts"):
            counts = checks[3][3][field]
            counts["dense/dense"] -= 1
            counts["dense/transposed"] += 1
        verify_pair_grad.validate(checks[3], 3)
        with self.assertRaises(ValueError):
            probe.validate(layout, checks, calls)
        with self.assertRaises(ValueError):
            probe.validate(layout, checks[:3], calls)

    def test_layout_dispatch(self):
        layout, checks, calls = example()
        for k in (*probe.DISPATCH, "turbo_attention", rerun.DIRECT_CALL):
            with self.subTest(k=k), self.assertRaises(ValueError):
                probe.validate(layout, checks, calls | {k: calls.get(k, 0) + 1})
        for site, edge, field, bad in (
            ("tri_att_end", "in", "stride", [18874368, 49152, 128, 1]),
            ("tri_att_end", "out", "stride", [18874368, 128, 49152, 1]),
            ("pair_transition", "in", "dtype", "float32"),
            ("tri_att_start", "in", "count", 3),
        ):
            changed = deepcopy(layout)
            r = next(
                r
                for r in changed["records"]
                if r["site"] == site + ".layer_norm" and r["edge"] == edge
            )
            r[field] = bad
            with self.subTest(site=site, edge=edge), self.assertRaises(ValueError):
                probe.validate(changed, checks, calls)
        for r in layout["records"]:
            r["stride"][0] = 1
        self.assertEqual(probe.validate(layout, checks, calls)["compared"], 6240)

    def test_finish_rejects_incomplete_or_linked_receipts(self):
        layout, checks, calls = example()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for rank, group in enumerate(checks):
                out = root / f"rank-{rank}"
                out.mkdir()
                (out / "update-checks.json").write_text(json.dumps(group))
            with self.assertRaises(ValueError):
                probe.finish(root, calls)
            path = root / "rank-0/pair-layout.json"
            path.write_text(json.dumps(layout))
            self.assertEqual(
                probe.finish(root, calls), probe.validate(layout, checks, calls)
            )
            alias = root / "rank-1/pair-layout.json"
            alias.symlink_to(path)
            with self.assertRaises(ValueError):
                probe.finish(root, calls)
            alias.unlink()
            path.rename(root / "PRIVATE")
            path.symlink_to(root / "PRIVATE")
            with self.assertRaises(ValueError):
                probe.finish(root, calls)


if __name__ == "__main__":
    unittest.main()
