"""Count OF3 backend calls on the first rank during the first training batch."""

import json
import os
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytorch_lightning as pl


class DispatchCounts(pl.Callback):
    """Observe the OF3 wrapper selected after fallback, before timed steps."""

    def __init__(self, output_dir):
        self.path = Path(output_dir) / "dispatch.json"
        self.counts = Counter()
        self.stack = None

    def record(self, name):
        if self.stack is not None:
            self.counts[name] += 1

    def _instrument(self, obj, name, key=None):
        original = getattr(obj, name)

        @wraps(original)
        def counted(*args, **kwargs):
            self.counts[key or name] += 1
            return original(*args, **kwargs)

        self.stack.enter_context(patch.object(obj, name, counted))

    def on_train_start(self, trainer, pl_module):
        from openfold3.core.model.layers.triangular_attention import TriangleAttention
        from openfold3.core.model.layers.triangular_multiplicative_update import (
            TriangleMultiplicativeUpdate,
        )

        layers = (TriangleAttention, TriangleMultiplicativeUpdate)
        self.compiled = all(
            hasattr(layer.forward, "_torchdynamo_orig_callable") for layer in layers
        )
        if self.compiled:
            self.snapshots = {}
            self.start_step = trainer.global_step
        if trainer.is_global_zero:
            self.stack = ExitStack()
            self.expected = []
            key = os.environ.get("RUN_KEY", "")
            if key.startswith("candidate-") or (
                key.startswith("clean-") and os.getenv("OF3_SHARED_GRAPH_LOOP") == "1"
            ):
                plan = json.loads(
                    (Path(os.environ["PAIR_ROOT"]) / "plan.json").read_text()
                )
                if key.startswith("candidate-") or plan.get("shared_graph_loop"):
                    self.expected = plan.get("expected_calls", [])
                if plan.get("compile_triangles") and not self.compiled:
                    raise RuntimeError("Expected two torch.compile triangle forwards")
                for call in self.expected:
                    module, target = call.split(":")
                    obj = import_module(module)
                    if "." in target:
                        cls, target = target.split(".")
                        obj = getattr(obj, cls)
                    self._instrument(obj, target, call)
            if self.compiled:
                # Count outside the compiled regions to avoid tracing the counter.
                for layer in layers:
                    self._instrument(layer, "forward", layer.__name__)
                return
            attention = import_module("openfold3.core.model.primitives.attention")
            mult = import_module(
                "openfold3.core.model.layers.triangular_multiplicative_update"
            )
            for func in ("_cueq_triangle_attn", "_triton_evo_attn", "_attention"):
                self._instrument(attention, func)
            self._instrument(mult, "_cueq_triangle_mult")
            self._instrument(
                mult.BaseTriangleMultiplicativeUpdate, "_combine_projections"
            )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.compiled and (step := trainer.global_step - self.start_step) in (
            1,
            20,
            200,
        ):
            from torch._dynamo.utils import counters
            from torch._inductor.metrics import generated_kernel_count

            self.snapshots[step] = dict(
                graphs=counters["stats"]["unique_graphs"],
                kernels=generated_kernel_count,
                breaks=sum(counters["graph_break"].values()),
            )
            if step == 200:
                path = self.path.with_name(f"compiler-{trainer.global_rank:05d}.json")
                path.write_text(json.dumps(self.snapshots) + "\n")
            print("Compiler counters", step, self.snapshots[step])
        if self.stack is not None:
            self.stack.close()
            self.stack = None
            missing = [key for key in self.expected if not self.counts[key]]
            if missing:
                raise RuntimeError(f"Missing candidate calls on first batch: {missing}")
            self.path.write_text(json.dumps(self.counts, sort_keys=True) + "\n")
            print("First training batch backend calls", dict(self.counts))

    def on_exception(self, trainer, pl_module, exception):
        if self.stack is not None:
            self.stack.close()
