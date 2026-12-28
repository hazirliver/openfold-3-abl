"""Verify the shared FP32 bias copy during the five-update smoke only.

Compare FP32 storage bits, including signed zero. Synchronization overhead
excludes this prefix from timings. No arrays leave the process.
"""

from functools import wraps
from importlib import import_module
from unittest.mock import patch


def validate(rows, rank):
    if (
        type(rank) is not int
        or rank not in range(8)
        or not isinstance(rows, list)
        or len(rows) != 5
    ):
        raise ValueError("Expected five bias copy receipts per rank")
    for step, row in enumerate(rows, 201):
        if (
            not isinstance(row, dict)
            or not all(type(v) is int for v in row.values())
            or row != dict(rank=rank, step=step, forward=24, recompute=24, exact=48)
        ):
            raise ValueError("Unexpected bias copy coverage")


def check_copy(src, dst):
    import torch

    if (
        src.dtype != torch.float32
        or dst.dtype != torch.float32
        or src.device != dst.device
        or src.shape != (1, 1, 16, 768, 768)
        or src.stride()[-3:] != (1, 768 * 16, 16)
        or dst.shape != src.shape
        or not dst.is_contiguous()
        or not src.requires_grad
        or not dst.requires_grad
        or src.data_ptr() == dst.data_ptr()
    ):
        raise ValueError("Unexpected shared bias layout")
    with torch.no_grad():
        if not torch.equal(src.view(torch.int32), dst.view(torch.int32)):
            raise ValueError("Bias values changed")


class Observer:
    def __init__(self, module, rank):
        import torch

        self.rank = rank
        self.forward = self.recompute = self.exact = 0
        copy = module._copy_bias

        @wraps(copy)
        def checked(bias):
            if not torch.is_grad_enabled() or not bias.is_cuda:
                raise ValueError("Expected differentiable GPU scores")
            if torch._C._current_graph_task_id() < 0:
                self.forward += 1
            else:
                self.recompute += 1
            result = copy(bias)
            check_copy(bias, result)
            self.exact += 1
            return result

        self.hook = patch.object(module, "_copy_bias", checked)
        self.hook.start()

    def finish_step(self, step):
        row = dict(
            rank=self.rank,
            step=step,
            forward=self.forward,
            recompute=self.recompute,
            exact=self.exact,
        )
        self.forward = self.recompute = self.exact = 0
        return row

    def remove(self):
        if self.hook is not None:
            self.hook.stop()
            self.hook = None


def install(rank):
    return Observer(import_module("openfold3.core.model.primitives.attention"), rank)
