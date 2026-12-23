"""Count OF3 backend calls on the first rank during the first training batch."""

import json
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

    def _instrument(self, obj, name):
        original = getattr(obj, name)

        @wraps(original)
        def counted(*args, **kwargs):
            self.counts[name] += 1
            return original(*args, **kwargs)

        self.stack.enter_context(patch.object(obj, name, counted))

    def on_train_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            self.stack = ExitStack()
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
        if self.stack is not None:
            self.stack.close()
            self.stack = None
            self.path.write_text(json.dumps(self.counts, sort_keys=True) + "\n")
            print("First training batch backend calls", dict(self.counts))

    def on_exception(self, trainer, pl_module, exception):
        if self.stack is not None:
            self.stack.close()
