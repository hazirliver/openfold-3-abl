"""Rank-local observer for five pair normalization smoke updates only.

Install before the first training forward, call finish_step after each backward
and remove in a finally block. Never use the observed run for timing. Only the
worker needs PyTorch. The receipt validator uses the standard library.
"""

import math
import os
from collections import defaultdict
from functools import wraps
from types import SimpleNamespace

_LIMITS = {"input": 1e-4, "weight": 1e-5, "bias": 1e-5}
_LAYOUTS = tuple(
    f"{x}/{dy}" for x in ("dense", "transposed") for dy in ("dense", "transposed")
)
# Three direct BF16 normalizations per block, one transposed input. Only
# the final recycle backpropagates, and the confidence stack stays FP32.
_BLOCKS = 4 + 48


def _counts(values, keys, limit):
    return (
        type(values) is dict
        and values.keys() == set(keys)
        and all(type(n) is int and 0 <= n <= limit for n in values.values())
    )


def validate(rows, rank, first_only=False):
    """Check all five receipts and return the number of compared backward calls."""
    if (
        type(rank) is not int
        or rank < 0
        or type(first_only) is not bool
        or type(rows) is not list
        or len(rows) != 5
    ):
        raise ValueError("Expected five rank-local backward receipts")
    calls = _BLOCKS * 3
    total = 0
    for step, row in enumerate(rows, 201):
        if (
            type(row) is not dict
            or type(row.get("rank")) is not int
            or row["rank"] != rank
            or type(row.get("step")) is not int
            or row["step"] != step
            or type(row.get("crop")) is not int
            or row["crop"] not in (384, 640, 768)
            or row["crop"] != rows[0]["crop"]
            or row.get("first_only") is not first_only
            or row.get("finite") is not True
            or row.get("within_tolerance") is not True
            or type(row.get("calls")) is not int
            or row["calls"] != calls
            or not _counts(row.get("layouts"), _LAYOUTS, calls)
        ):
            raise ValueError(f"Invalid pair backward receipt at update {step}")
        layouts = row["layouts"]
        compared = {k: min(n, 1) if first_only else n for k, n in layouts.items()}
        n = sum(compared.values())
        if (
            sum(layouts.values()) != calls
            or layouts["transposed/dense"] + layouts["transposed/transposed"] != _BLOCKS
            or not _counts(row.get("compared_layouts"), _LAYOUTS, calls)
            or row["compared_layouts"] != compared
            or type(row.get("compared")) is not int
            or row["compared"] != n
            or not _counts(row.get("requested"), _LIMITS, calls)
            or not _counts(row.get("checked"), _LIMITS, n)
            or sum(row["requested"].values()) < calls
            or sum(row["checked"].values()) < n
            or any(
                not 0 < row["checked"][key] <= row["requested"][key]
                or row["requested"][key] - row["checked"][key] > calls - n
                for key in _LIMITS
            )
        ):
            raise ValueError(f"Missing pair backward coverage at update {step}")
        for field in ("relative_l2", "max_abs"):
            errors = row.get(field)
            if (
                type(errors) is not dict
                or errors.keys() != _LIMITS.keys()
                or any(
                    type(v) not in (float, int)
                    or not math.isfinite(v)
                    or v < 0
                    or (field == "relative_l2" and v > _LIMITS[key])
                    for key, v in errors.items()
                )
            ):
                raise ValueError(f"Invalid {field} at update {step}")
        total += n
    return total


def _layout(tensor):
    import torch

    if tensor.dtype == torch.bfloat16 and tensor.layout == torch.strided:
        if tensor.is_contiguous():
            return "dense"
        if tensor.transpose(1, 2).is_contiguous():
            return "transposed"
    raise ValueError("Unexpected BF16 pair backward layout")


def _check_outputs(grads, saved, needs):
    if not isinstance(grads, tuple) or len(grads) != 4 or grads[3] is not None:
        raise ValueError("Unexpected pair backward result")
    for grad, source, required in zip(grads[:3], saved[:3], needs[:3], strict=True):
        if (grad is not None) != required or (
            required
            and (
                grad.shape != source.shape
                or grad.device != source.device
                or grad.dtype != source.dtype
                or not grad.is_contiguous()
            )
        ):
            raise ValueError("Missing, extra or incompatible pair gradient")


class _Observer:
    def __init__(self, target, reference, rank, first_only):
        self.rank = rank
        self.first_only = first_only
        self.target = target
        self.reference = reference
        self.original = vars(target)["backward"]
        self.next_step = 201
        self.crop = None
        self._reset()
        backward = target.backward
        if getattr(backward, "_pair_grad_observer", False):
            raise RuntimeError("Pair gradient observer already installed")

        @wraps(backward)
        def observed(ctx, dy):
            # Non-reentrant checkpointing may only unpack each holder once.
            # Neither backward needs any other attribute of the autograd ctx.
            proxy = SimpleNamespace(
                saved_tensors=ctx.saved_tensors, needs_input_grad=ctx.needs_input_grad
            )
            return self._observe(backward, proxy, dy)

        observed._pair_grad_observer = True
        self.wrapper = staticmethod(observed)
        target.backward = self.wrapper

    def _reset(self):
        self.layouts = dict.fromkeys(_LAYOUTS, 0)
        self.compared_layouts = dict.fromkeys(_LAYOUTS, 0)
        self.requested = dict.fromkeys(_LIMITS, 0)
        self.checked = dict.fromkeys(_LIMITS, 0)
        self.scalars = defaultdict(list)

    def _observe(self, backward, ctx, dy):
        import torch

        saved, needs = ctx.saved_tensors, ctx.needs_input_grad
        x, weight, bias, mean, rstd = saved
        if (
            len(needs) != 4
            or needs[-1]
            or not any(needs[:3])
            or x.ndim != 4
            or x.shape != (1, x.shape[1], x.shape[1], 128)
            or dy.shape != x.shape
            or dy.device != x.device
            or self.crop not in (None, x.shape[1])
        ):
            raise ValueError("Unexpected pair backward context")
        self.crop = x.shape[1]
        key = f"{_layout(x)}/{_layout(dy)}"
        compare = not self.first_only or not self.compared_layouts[key]
        # Use exactly the same saved statistics and incoming gradient. Return
        # only the original candidate result, even on a tolerance miss.
        ref = self.reference(ctx, dy) if compare else None
        result = backward(ctx, dy)
        _check_outputs(result, saved, needs)
        if compare:
            _check_outputs(ref, saved, needs)

        def norm(value):
            return torch.linalg.vector_norm(value, dtype=torch.float32)

        with torch.no_grad():
            # Keep scalar reductions only. Any NaN/Inf propagates to the step
            # maximum. Unsampled calls still check inputs and all returned grads.
            guard = self.scalars["finite"]
            guard.extend(norm(t) for t in (x, dy, weight, bias, mean, rstd))
            for i, name in enumerate(_LIMITS):
                if not needs[i]:
                    continue
                self.requested[name] += 1
                if not compare:
                    guard.append(norm(result[i]))
                    continue
                self.checked[name] += 1
                scale = norm(ref[i])
                guard.append(scale)
                delta = result[i].float() - ref[i]
                self.scalars["relative_l2", name].append(
                    norm(delta) / scale.clamp_min(1e-12)
                )
                self.scalars["max_abs", name].append(delta.abs_().amax())
            self.layouts[key] += 1
            self.compared_layouts[key] += int(compare)
        return result

    def finish_step(self, step):
        """Return one JSON-safe receipt with a single host read per update."""
        import torch

        if (
            self.target is None
            or type(step) is not int
            or step != self.next_step
            or step > 205
            or not self.scalars
        ):
            raise ValueError("Missing or out-of-order pair backward update")
        peaks = torch.stack([torch.stack(v).amax() for v in self.scalars.values()])
        values = dict(zip(self.scalars, peaks.tolist(), strict=True))
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f"Nonfinite pair backward at update {step}")
        relative = {k: values.get(("relative_l2", k)) for k in _LIMITS}
        row = dict(
            rank=self.rank,
            step=step,
            crop=self.crop,
            first_only=self.first_only,
            calls=sum(self.layouts.values()),
            compared=sum(self.compared_layouts.values()),
            layouts=self.layouts,
            compared_layouts=self.compared_layouts,
            requested=self.requested,
            checked=self.checked,
            finite=True,
            relative_l2=relative,
            max_abs={k: values.get(("max_abs", k)) for k in _LIMITS},
            within_tolerance=all(
                v is not None and v <= _LIMITS[k] for k, v in relative.items()
            ),
        )
        self._reset()
        self.next_step += 1
        return row

    def remove(self):
        """Restore the exact staticmethod, also after an interrupted step."""
        if self.target is not None:
            if vars(self.target)["backward"] is not self.wrapper:
                raise RuntimeError("Pair backward changed during observation")
            self.target.backward = self.original
            self.target = None
            self._reset()


def install(rank=None, *, first_only=False):
    """Temporarily instrument the process-local candidate in an isolated smoke."""
    from scripts.openbind.profiling.pair_norm_bf16 import _PairNormBF16
    from scripts.openbind.profiling.pair_norm_grad import _PairNormGrad

    if rank is None:
        rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))
    if type(rank) is not int or rank < 0 or type(first_only) is not bool:
        raise ValueError("Invalid observer rank or sampling mode")
    return _Observer(_PairNormGrad, _PairNormBF16.backward, rank, first_only)
