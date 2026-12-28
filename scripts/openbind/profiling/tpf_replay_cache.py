"""Replay capture 8138 with one checkpoint-local, single-use HBM slot.

On the H100 run as a module with the pinned attention.pt. For a local
stdlib export, pass results-JOB instead, with the staged root on PYTHONPATH.
Both arms clone the public output to leave the internal forward buffers
eligible for release. Only the replay of the low-level forward differs.
Timings include checkpointing, the clone, replay copies and actual backward.
Memory measures one live slot. Neither result is a training speedup.
"""

import gc
import hashlib
import json
import math
import re
import signal
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import tpf_tune_sr as sr

CAPTURE = checks.CAPTURES[8138][1]
PINS = dict(
    adapter="203a8485e0ba928a8640673a00013de0be09d25b471cacfa572a520942561448",
    forward="f17ba655a956f94468e70ddfa0b1bb8fad514386f2e43681d9d8e3b338b5b712",
    delta="1faa67d430203ddcdcfa81e7159b9bc604333c2adca0779a76d3a0d3ef84abe2",
    backward=sr.WHEEL,
)
ENTRY = "turbopairformer_triangle_forward_shadow_out"
KEPT = 297 * 2**20
WARMUPS = 4
ARMS = ("stock", "cache")
ORDERS = [list(ARMS[::direction]) for direction in (1, -1) * 12]
COLUMNS = ["forward", "recompute_backward", "total", "wall"]
PROOF = {
    "stock": dict(forwards=2, restores=0, backwards=1, retained_bytes=0),
    "cache": dict(forwards=1, restores=1, backwards=1, retained_bytes=KEPT),
}
require = checks.require


def signature(tensors):
    return tuple(
        (t.device, t.dtype, t.shape, t.stride(), t.data_ptr(), t._version)
        for t in tensors
    )


def identical(left, right):
    import torch

    for a, b in zip(left, right, strict=True):
        require(a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride())
        require(
            torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        )


class Slot:
    """Private to one forward/backward call with immutable checkpoint arguments."""

    def __init__(self, cache, launch, backward, inputs, verify):
        self.cache, self.verify = cache, verify
        self.launch, self.backward = launch, backward
        self.source = signature(inputs)
        self.device, self.n = inputs[0].device, inputs[0].shape[1]
        self.forward_calls = self.restores = self.backward_calls = self.kept = 0
        self.replay = False
        self.saved = self.frozen = None

    def forward(self, *args):
        import torch

        n = self.n
        q = (1, n, 4, n, 32)
        out = (1, n, n, 4, 32)
        shapes = (q, q, q, (1, n, 1, 1, n), (1, 1, 4, n, n), out, q[:-1], out)
        require(not torch.is_grad_enabled() and len(args) == 8)
        for i, (t, shape) in enumerate(zip(args, shapes, strict=True)):
            require(
                t.shape == shape
                and t.device == self.device
                and t.is_contiguous()
                and t.dtype == (torch.float32 if i in (3, 6) else torch.bfloat16)
            )
        buffers = args[5:]
        require(self.forward_calls == int(self.replay) and not self.restores)
        if not self.replay:
            if self.verify:
                self.frozen = tuple(t.detach().clone() for t in args[:5])
            self.launch(*args)
            self.forward_calls += 1
            if self.cache:
                self.saved = tuple(t.detach() for t in buffers)
                self.metadata = signature(self.saved)
                storage = [t.untyped_storage() for t in self.saved]
                require(len({s.data_ptr() for s in storage}) == 3)
                self.kept = sum(s.nbytes() for s in storage)
                require(self.kept == sum(t.numel() * t.element_size() for t in buffers))
            return
        if self.verify:
            identical(self.frozen, args[:5])
            self.frozen = None
        if self.cache:
            require(self.saved is not None and signature(self.saved) == self.metadata)
            for dst, src in zip(buffers, self.saved, strict=True):
                require(
                    dst.stride() == src.stride() and dst.data_ptr() != src.data_ptr()
                )
                dst.copy_(src)
            if self.verify:
                identical(buffers, self.saved)
            self.restores += 1
            self.saved = None
        else:
            self.launch(*args)
            self.forward_calls += 1

    def gradients(self, *args):
        require(self.replay and self.forward_calls + self.restores == 2)
        require(not self.backward_calls and self.saved is self.frozen is None)
        self.backward_calls += 1
        return self.backward(*args)

    def proof(self):
        require(self.saved is self.frozen is None and self.backward_calls == 1)
        require(
            self.restores == int(self.cache) and self.forward_calls == 2 - self.restores
        )
        return dict(
            forwards=self.forward_calls,
            restores=self.restores,
            backwards=self.backward_calls,
            retained_bytes=self.kept,
        )


@contextmanager
def hooks(modules, inputs, cache, verify):
    fwd, bwd = modules
    slot = Slot(cache, getattr(fwd, ENTRY), getattr(bwd, sr.ENTRY), inputs, verify)
    try:
        with (
            patch.object(fwd, ENTRY, slot.forward),
            patch.object(bwd, sr.ENTRY, slot.gradients),
        ):
            yield slot
    finally:
        slot.saved = slot.frozen = None


def trial(modules, op, inputs, dy, arm, *, verify=False, events=None, memory=None):
    import torch
    from torch.utils.checkpoint import checkpoint

    require(arm in ARMS)
    with hooks(modules, inputs, arm == "cache", verify) as slot:

        def body(*args):
            require(signature(args) == slot.source)
            return op(*args).clone()

        if events:
            begin = perf_counter_ns()
            events[0].record()
        y = checkpoint(body, *inputs, use_reentrant=False, preserve_rng_state=True)
        if events:
            events[1].record()
        if memory is not None:
            memory["forward_bytes"] = (
                torch.cuda.memory_allocated() - memory["base_bytes"]
            )
        require(slot.forward_calls == 1 and not slot.replay)
        slot.replay = True
        grads = torch.autograd.grad(y, (*inputs[:3], inputs[4]), dy)
        if memory is not None:
            memory["peak_bytes"] = (
                torch.cuda.max_memory_allocated() - memory["base_bytes"]
            )
        elapsed = None
        if events:
            a, b, c = events
            c.record()
            c.synchronize()
            wall = (perf_counter_ns() - begin) / 1e6
            elapsed = [a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c), wall]
        return (y.detach(), *grads), slot.proof(), elapsed


def summary(samples):
    differences = [
        a[2] - b[2] for a, b in zip(*[samples[k] for k in ARMS], strict=True)
    ]
    wins = sum(x > 0 for x in differences)
    saving = median(differences)
    return dict(
        median_ms={k: [median(c) for c in zip(*samples[k], strict=True)] for k in ARMS},
        paired_total_saved_ms=saving,
        total_wins=wins,
        screen_passed=wins >= 20 and saving >= 1.6,
    )


def run(torch, case):
    import turbopairformer as api
    from turbopairformer import _triangle_attention as attention
    from turbopairformer import triangle_dq_dbias as backward

    from scripts.openbind.profiling.hopper_attention import tensors

    inputs = tensors(case)
    require(inputs[0].shape[1] == 768 and api.__version__ == "0.1.3.post1")
    require(attention.distributed_execution_flag("TURBOPAIRFORMER_SR_SHADOW"))
    require(api.is_triangle_attention_supported(*inputs)[0])
    modules = attention._forward_extension(), backward.load_extension()
    hashes = dict(
        adapter=sr.digest(attention.__file__),
        forward=sr.digest(modules[0].__file__),
        delta=sr.digest(attention._delta_extension().__file__),
        backward=sr.digest(modules[1].__file__),
    )
    require(hashes == PINS)
    dy = case["grad"]
    initial = signature((*inputs, dy))
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()

    def op(q, k, v, mask, bias):
        with torch.autocast("cuda", torch.bfloat16, enabled=case["amp"]):
            return api.turbo_attention(q, k, v, res_mask=mask, pair_bias=bias)

    reference = sr.evaluate(
        backward,
        modules[1],
        lambda: op(*inputs),
        lambda y: torch.autograd.grad(y, (*inputs[:3], inputs[4]), dy),
        768,
    )
    dispatch, allocations = {}, {}

    def checked(arm, **kw):
        actual, proof, elapsed = trial(modules, op, inputs, dy, arm, **kw)
        require(proof == PROOF[arm] and signature((*inputs, dy)) == initial)
        require(torch.equal(rng[0], torch.get_rng_state()))
        require(torch.equal(rng[1], torch.cuda.get_rng_state()))
        identical(reference, actual)
        dispatch[arm] = proof
        return elapsed

    sr.exact(reference, reference)
    for arm in ARMS:
        checked(arm, verify=True)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for order in ORDERS[:WARMUPS]:
        for arm in order:
            checked(arm, events=events)
    for arm in ARMS:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        row = allocations[arm] = dict(base_bytes=torch.cuda.memory_allocated())
        checked(arm, memory=row)
        gc.collect()
        torch.cuda.synchronize()
        row["release_bytes"] = torch.cuda.memory_allocated() - row["base_bytes"]
    samples = {arm: [] for arm in ARMS}
    for order in ORDERS:
        for arm in order:
            samples[arm].append(checked(arm, events=events))
    return dict(
        crop=768,
        step=case["step"],
        tpf=api.__version__,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        input_sha256=CAPTURE,
        sha256=hashes,
        exact_bitwise_parity=list(sr.LABELS),
        rng_unchanged=True,
        retained_bytes=dispatch["cache"]["retained_bytes"],
        dispatch=dispatch,
        allocations=allocations,
        timings=dict(
            warmup_pairs=WARMUPS,
            orders=ORDERS,
            columns_ms=COLUMNS,
            samples_ms=samples,
            **summary(samples),
        ),
    )


def validate(data):
    """Validate the complete export and recompute the screening gate offline."""
    times = data["timings"]
    samples = times["samples_ms"]
    checks.expect(samples, dict.fromkeys(ARMS, [[checks.positive] * 4] * 24))
    checks.expect(
        data,
        dict(
            crop=768,
            step=236,
            tpf="0.1.3.post1",
            torch=checks.TORCH,
            gpu=checks.GPU,
            input_sha256=CAPTURE,
            sha256=PINS,
            exact_bitwise_parity=list(sr.LABELS),
            rng_unchanged=True,
            retained_bytes=KEPT,
            dispatch=PROOF,
            allocations=dict.fromkeys(
                ARMS,
                dict(
                    base_bytes=checks.count,
                    forward_bytes=checks.count,
                    peak_bytes=checks.count,
                    release_bytes=0,
                ),
            ),
            timings=dict(
                warmup_pairs=WARMUPS,
                orders=ORDERS,
                columns_ms=COLUMNS,
                samples_ms=samples,
                **summary(samples),
            ),
        ),
    )
    memory = data["allocations"]
    for arm in ARMS:
        row = memory[arm]
        require(
            row["forward_bytes"] <= row["peak_bytes"] < 80 * 2**30 - row["base_bytes"]
        )
        for fwd, back, total, wall in samples[arm]:
            require(
                math.isclose(fwd + back, total, abs_tol=0.01) and total <= wall + 0.1
            )
    delta = memory["cache"]["forward_bytes"] - memory["stock"]["forward_bytes"]
    require(abs(delta - KEPT) <= 2**20)
    return data


def extract(folder):
    """Read only a completed local result with a verified staging manifest."""
    require(not folder.is_symlink())
    folder = folder.resolve()
    root = folder.parent
    job = (root / "id").read_text().strip()
    require(re.fullmatch("[1-9][0-9]*", job) and folder.name == "results-" + job)
    exp, target, worker = (root / "selection").read_text().split()
    require(
        exp == "tpf-replay-cache"
        and target == "8138"
        and re.fullmatch("worker-[0-9]+", worker)
    )
    for name in ("verified", "check.log", "input.sha256"):
        require((folder / name).is_file() and not (folder / name).is_symlink())
    require((folder / "input.sha256").read_text().strip() == CAPTURE)
    info = re.findall(
        r"(?m)^(NVIDIA [^,\n]*),\s*[0-9.]+,\s*([0-9.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(info) == 1 and info[0][0] == checks.GPU and float(info[0][1]) == 700)
    data = json.loads(
        (folder / "check.log").read_text(), object_pairs_hook=checks.unique
    )
    return dict(
        experiment=exp,
        job_id=int(job),
        manifest_sha256=checks.manifest(root, exp),
        capture_job=8138,
        **validate(data),
    )


def measure(path):
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    torch.cuda.set_device(0)
    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == checks.GPU
        and torch.__version__ == checks.TORCH
    )
    torch.set_float32_matmul_precision("high")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == CAPTURE)
        stream.seek(0)
        case = torch.load(stream, weights_only=True, map_location="cuda:0")
    return validate(run(torch, case))


if __name__ == "__main__":
    require(len(sys.argv) == 2)
    path = Path(sys.argv[1])
    if path.is_dir():
        try:
            result = extract(path)
        except Exception:
            sys.exit("TPF replay cache verification failed")
    else:
        signal.alarm(540)
        try:
            result = measure(path)
        finally:
            signal.alarm(0)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
