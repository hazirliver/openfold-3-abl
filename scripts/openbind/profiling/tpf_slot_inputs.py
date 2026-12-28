"""Check the packed inputs of every retained TPF slot during a single update.

Install afresh at batch start and close at batch end. Call remove on abort.
Copies are synchronous, private, unpinned CPU bytes. They are never exported.
The normal forward and recompute still run, even on unequal operand bytes.
This diagnostic deliberately distorts timing.
"""

from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_slot_observer as slots

OBSERVER = "d8f9b89a5466c576d2cf0398696bb56516be342a9569f10ce8507a18fbfcf78b"
HOST_HEADROOM = 32 * slots.GIB
OPERANDS = ("q", "k", "v", "mask", "bias")
LIMIT = slots.LIMIT
require = slots.require


def input_bytes(n):
    # Three BF16 [1,N,4,N,32], FP32 [1,N,1,1,N] and BF16 [1,1,4,N,N].
    return n * n * (3 * 4 * 32 * 2 + 4 + 4 * 2)


def _validate(row, crop):
    require(type(row) is dict and all(type(v) is int for v in row.values()), "types")
    checks = LIMIT * len(OPERANDS)
    extra = dict(
        input_content_checks=checks,
        input_copies=2 * checks,
        input_retained_bytes=LIMIT * input_bytes(crop),
        input_released=LIMIT,
        host_memory_samples=4 * checks,
        **{"verified_" + label: LIMIT for label in OPERANDS},
    )
    require(all(row.get(k) == v for k, v in extra.items()), "input coverage")
    original = {k: v for k, v in row.items() if k not in extra}
    require(
        HOST_HEADROOM <= original.pop("min_host_headroom_bytes", -1) < 2**63,
        "host headroom",
    )
    slots._validate(dict(original, input_content_checks=0), crop)
    return row


def validate(proof, crop=768):
    """Validate one anonymous update using only the standard library."""
    require(type(crop) is int and crop == 768, "crop")
    return _validate(proof, crop)


def _groups(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    entries = [
        s[4:] for s in membership.read_text().splitlines() if s.startswith("0::/")
    ]
    require(len(entries) == 1 and (root / "cgroup.controllers").is_file(), "cgroup v2")
    relative = Path(entries[0])
    require(not relative.is_absolute() and ".." not in relative.parts, "cgroup path")
    group = root / relative
    require(group.is_dir(), "cgroup")
    return (group, *group.parents[: len(relative.parts)])


def _headroom(groups):
    """Conservatively honor high and hard limits at every visible ancestor."""
    free = []
    for group in groups:
        limits = []
        for name in ("memory.high", "memory.max"):
            try:
                value = (group / name).read_text().strip()
            except FileNotFoundError:
                continue
            if value != "max":
                limits.append(int(value))
        if limits:
            used = int((group / "memory.current").read_text())
            require(used >= 0, "cgroup usage")
            free.append(min(limits) - used)
    require(free, "no finite cgroup limit")
    return min(free)


class _Tracker(slots._Tracker):
    def __init__(self, crop, device, extension, memory):
        super().__init__(crop, device, extension, memory)
        self.groups = _groups()
        self.inputs = {}
        self.pending = None
        self.min_host = 2**63
        self.input_peak = 0

    def _guard(self, additional=0):
        free = _headroom(self.groups)
        require(
            type(free) is int and free >= HOST_HEADROOM + additional, "host pressure"
        )
        self.min_host = min(self.min_host, free)
        self.counts["host_memory_samples"] += 1

    def _copy(self, tensor):
        import torch

        source = tensor.detach().view(torch.uint8).view(-1)
        self._guard(source.numel())
        private = torch.empty(
            source.numel(), device="cpu", dtype=torch.uint8, pin_memory=False
        )
        try:
            private.copy_(source, non_blocking=False)
            self._guard()
            self.counts["input_copies"] += 1
            return private
        finally:
            # A failed post-copy guard must not retain the tensor via a traceback.
            del private

    def _capture(self, key, phase, operands):
        import torch

        require(
            self.pending is None
            and not torch.is_grad_enabled()
            and sum(t.numel() * t.element_size() for t in operands)
            == input_bytes(self.n),
            "packed inputs",
        )
        forward = phase == "forward"
        if forward:
            require(
                key not in self.inputs and len(self.inputs) < LIMIT, "input ownership"
            )
            self.inputs[key] = {}
        else:
            require(phase == "recompute" and key in self.inputs, "input replay")
        same = True
        for label, tensor in zip(OPERANDS, operands, strict=True):
            if forward:
                self.inputs[key][label] = self._copy(tensor)
            else:
                # Drop each stored tensor immediately. At most one replay
                # operand needs scratch beyond the 32 retained input sets.
                equal = torch.equal(self._copy(tensor), self.inputs[key].pop(label))
                self.counts["verified_" + label] += int(equal)
                self.counts["input_content_checks"] += 1
                same &= equal
        if forward:
            self.input_peak = max(
                self.input_peak, len(self.inputs) * input_bytes(self.n)
            )
        else:
            require(not self.inputs.pop(key), "input release")
            self.counts["input_released"] += 1
        self.pending = key, phase, same

    def _record(self, key, phase, args, strides, rng):
        # Cross-check against the original observer's independent role and key.
        require(self.pending == (key, phase, True), "packed input replay")
        self.pending = None
        super()._record(key, phase, args, strides, rng)

    def _visit(self, site, layer, original, x, kw):
        import torch
        from torch.utils.checkpoint import _StopRecomputationError

        previous = self.counts["early_stops"]
        try:
            if not torch.is_grad_enabled():
                return super()._visit(site, layer, original, x, kw)
            phase = "forward" if torch._C._current_graph_task_id() < 0 else "recompute"
            key = (site, id(layer), id(layer.mha), self.counts["no_grad"] // LIMIT)
            launch = self.launch
            require(
                getattr(self.ext, slots.ENTRY) is launch, "nested extension override"
            )

            def capture(*args):
                # The original observer has already checked layout and ownership.
                self._capture(key, phase, args[:5])
                return launch(*args)

            with (
                patch.object(self.ext, slots.ENTRY, capture),
                patch.object(self, "launch", capture),
            ):
                return super()._visit(site, layer, original, x, kw)
        except _StopRecomputationError:
            if self.counts["early_stops"] != previous + 1 or self.pending is not None:
                self.remove()
            raise
        except BaseException:
            self.remove()
            raise

    def remove(self):
        self.inputs.clear()
        self.pending = None
        super().remove()

    def close(self):
        consumed = not self.inputs and self.pending is None
        row = super().close()  # also removes all hooks, including on failure
        require(consumed, "incomplete input coverage")
        row.update(
            input_retained_bytes=self.input_peak,
            min_host_headroom_bytes=self.min_host,
            **{
                k: self.counts[k]
                for k in (
                    "input_copies",
                    "input_released",
                    "input_content_checks",
                    "host_memory_samples",
                    *("verified_" + label for label in OPERANDS),
                )
            },
        )
        return _validate(row, self.n)


def install(model, crop=768):
    """Use the pinned observer's runtime, module, extension and layout checks."""
    slots._pin(slots, OBSERVER)
    require(slots._Tracker is _Tracker.__base__, "observer class")
    with patch.object(slots, "_Tracker", _Tracker):
        return slots.install(model, crop)
