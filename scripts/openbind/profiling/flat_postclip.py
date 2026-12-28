"""Private experiment for dense FP32 post-clip synchronization.

Call once per optimizer update in place of sync_and_average_grads. The
caller owns the group and must use the same parameter set and order on all
ranks. The original manager owns clipping, accumulation and reset. Grad
views live until buffer reuse on the next sync. This requires an optimizer
which does not detach views in place or retain gradients between updates.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Bucket:
    start: int
    end: int
    flat: torch.Tensor
    views: tuple


def buckets(tensors, max_bytes):
    """Pack whole parameters in sorted order. Never split a parameter."""
    if type(max_bytes) is not int or max_bytes <= 0 or not tensors:
        raise ValueError("Expected a positive bucket size and nonempty inputs")
    first = 0
    device = tensors[0].device
    for index, tensor in enumerate(tensors):
        if (
            tensor.device != device
            or tensor.dtype != torch.float32
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.numel() == 0
        ):
            raise ValueError(f"Unsupported accumulator at {index}")
    while first < len(tensors):
        end, count = first, 0
        while end < len(tensors):
            size = tensors[end].numel()
            if end > first and (count + size) * 4 > max_bytes:
                break
            count += size
            end += 1
        flat = tensors[0].new_empty(count)
        parts = tensors[first:end]
        views = tuple(
            x.view_as(t)
            for x, t in zip(flat.split([t.numel() for t in parts]), parts, strict=True)
        )
        yield Bucket(first, end, flat, views)
        first = end


def normalize(bucket, counts, host):
    """Use the same integer tensor divisor as the grouped incumbent."""
    first = bucket.start
    offset = 0
    while first < bucket.end:
        end = first + 1
        while end < bucket.end and host[first] == host[end]:
            end += 1
        size = sum(
            v.numel() for v in bucket.views[first - bucket.start : end - bucket.start]
        )
        chunk = bucket.flat.narrow(0, offset, size)
        if host[first] == 0:
            chunk.zero_()
        else:
            chunk.div_(counts[first])
        offset += size
        first = end


class FlatPostclip:
    """Issue one count reduction before staging the independent gradient buckets."""

    def __init__(self, manager, group, *, max_bytes=2**31):
        self.manager = manager
        self.group = group
        self.names = tuple(sorted(manager._params_to_update))
        self.params = tuple(manager._params_to_update[k] for k in self.names)
        self.source = tuple(manager.grad_accumulator[k] for k in self.names)
        self.buckets = tuple(buckets(self.source, max_bytes))
        self.views = tuple(v for b in self.buckets for v in b.views)
        for p, a in zip(self.params, self.source, strict=True):
            if (p.dtype, p.device, p.shape) != (a.dtype, a.device, a.shape):
                raise ValueError("Parameter and accumulator layouts differ")
        self.counts = self.source[0].new_empty(len(self.names) + 1, dtype=torch.long)

    def _sum(self, tensor):
        return dist.all_reduce(
            tensor, op=dist.ReduceOp.SUM, group=self.group, async_op=True
        )

    @torch.no_grad()
    def sync(self):
        mgr = self.manager
        if len(mgr._params_to_update) != len(self.names) or any(
            mgr.grad_accumulator[k] is not t or mgr._params_to_update[k] is not p
            for k, t, p in zip(self.names, self.source, self.params, strict=True)
        ):
            raise RuntimeError("Rebuild gradient buffers after model or device changes")
        participants = mgr.parameter_participation_counts
        local = [mgr.accum_count, *(participants.get(n, 0) for n in self.names)]
        self.counts.copy_(torch.tensor(local, dtype=torch.long))
        count_work = self._sum(self.counts)
        pending = []
        for b in self.buckets:
            torch._foreach_copy_(b.views, self.source[b.start : b.end])
            pending.append(self._sum(b.flat))
        count_work.wait()
        total, *active = self.counts.tolist()
        mgr.log_unclipped_grad_metrics(global_count=total)
        for b, work in zip(self.buckets, pending, strict=True):
            work.wait()
            normalize(b, self.counts[1:], active)
        for p, view in zip(self.params, self.views, strict=True):
            p.grad = view
