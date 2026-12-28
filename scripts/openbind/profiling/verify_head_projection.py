"""Detached Q/K/V direct-store verification during a five-update 768 smoke.

The real training path always receives the original outputs and gradients.
Compare each eligible forward, recycle and checkpoint replay before returning
the untouched stock views. Sample three sites per rank-update, copying their
BF16 inputs, FP32 weights before the optimizer, and actual incoming gradients.
After the step replay two detached VJPs with the observed autocast policies.
The shared-input VJP covers just these three linears, excluding the gate and
bias branches. These synchronous checks are unsuitable for timing.
"""

import math
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

CONFIG = "m64n128k128"
FAMILIES = ("msa",) * 8 + ("trunk",) * 96 + ("confidence",) * 8
ELIGIBLE = 104
RECYCLES = (1, 3, 1, 2, 1)
GIB = 2**30


def require(ok, reason):
    if not ok:
        raise ValueError(f"Invalid head projection diagnostic ({reason})")


def positions(rank, step):
    require(
        type(rank) is int
        and rank in range(8)
        and type(step) is int
        and step in range(201, 206),
        "rank or step",
    )
    i = 8 * (step - 201) + rank
    # 40 consecutive visits in each of three staggered groups cover 0..103.
    return tuple((i + 35 * j) % ELIGIBLE for j in range(3))


def _retained(n):
    # Three sites, each with one activation, three upstreams and three weights.
    return 3 * (4 * n * n * 128 * 2 + 3 * 128 * 128 * 4)


def _check(row, crop, rank, step):
    first, second, third = positions(rank, step)
    require(type(row) is dict and all(type(v) is int for v in row.values()), "types")
    cycles = RECYCLES[step - 201]
    passes = cycles + 2
    calls = passes * ELIGIBLE
    expected = dict(
        version=1,
        crop=crop,
        rank=rank,
        step=step,
        first=first,
        second=second,
        third=third,
        sites=ELIGIBLE,
        recycles=cycles,
        msa=8 * passes,
        trunk=96 * passes,
        confidence_fp32=16,
        no_grad=ELIGIBLE * cycles,
        forward=ELIGIBLE,
        recompute=ELIGIBLE,
        mask_checks=calls + 16,
        activation_bf16=calls,
        weight_fp32=3 * calls,
        verified_outputs=3 * calls,
        dense_upstream=3 * ELIGIBLE,
        sampled=3,
        sampled_upstream=9,
        detached_outputs=9,
        verified_dx=3,
        verified_dw=9,
        rng_checks=calls + 3,
        retained_bytes=_retained(crop),
    )
    for key, maximum in (
        ("forward_autocast", calls),
        ("backward_autocast", 3 * ELIGIBLE),
        ("sampled_backward_autocast", 3),
    ):
        expected[key] = row.get(key)
        require(expected[key] is not None and 0 <= expected[key] <= maximum, key)
    require(
        expected["backward_autocast"] % 3 == 0
        and 0
        <= expected["backward_autocast"] - 3 * expected["sampled_backward_autocast"]
        <= 3 * (ELIGIBLE - 3),
        "sample precision",
    )
    peak = expected["peak_allocated_bytes"] = row.get("peak_allocated_bytes")
    require(peak is not None and expected["retained_bytes"] <= peak <= 78 * GIB, "peak")
    require(row == expected, "coverage")
    return row


def validate(proof, crop=768, *, rank=None, step=None):
    """Strict standard-library check for one rank and update."""
    require(type(crop) is int and crop == 768 and type(proof) is dict, "scope")
    return _check(
        proof,
        crop,
        proof.get("rank") if rank is None else rank,
        proof.get("step") if step is None else step,
    )


def _policy(torch, device):
    enabled = torch.is_autocast_enabled(device.type)
    require(
        not enabled or torch.get_autocast_dtype(device.type) == torch.bfloat16,
        "autocast",
    )
    return enabled


def _rng(torch, device):
    cpu = torch.get_rng_state()
    return (cpu,) if device.type == "cpu" else (cpu, torch.cuda.get_rng_state(device))


def _equal(torch, a, b, what):
    require(
        a.shape == b.shape
        and a.device == b.device
        and a.dtype == b.dtype
        and a.is_contiguous()
        and b.is_contiguous()
        and torch.equal(a.detach().view(torch.uint8), b.detach().view(torch.uint8)),
        what,
    )
    lo, hi = torch.aminmax(a.detach())
    require(math.isfinite(lo.item()) and math.isfinite(hi.item()), "finite " + what)


def _versions(tensors):
    return tuple(t._version for t in tensors)


class _Tracker:
    def __init__(self, device, n, rank, step, eligibility, op):
        import torch

        self.torch = torch
        self.device, self.n = device, n
        self.rank, self.step = rank, step
        self.selected = positions(rank, step)
        self.shape = (1, n, 4, n, 32)
        self.eligibility, self.op = eligibility, op
        self.visits = [Counter() for _ in FAMILIES]
        self.stats = Counter(
            forward_autocast=0, backward_autocast=0, sampled_backward_autocast=0
        )
        self.hooks = ExitStack()
        self.closed = False
        self.samples, self.pending, self.policies = {}, {}, {}
        self.retained = 0
        if device.type == "cuda":
            stats = torch.cuda.memory_stats(device)
            self.pressure = stats["num_alloc_retries"], stats["num_ooms"]
            self._space()

    def _space(self):
        # The allocator may reuse cached blocks. Leave 4 GiB for the temporary
        # pack, direct outputs, detached VJPs and comparisons at each check.
        if self.device.type == "cuda":
            cuda = self.torch.cuda
            free, _ = cuda.mem_get_info(self.device)
            reusable = cuda.memory_reserved(self.device) - cuda.memory_allocated(
                self.device
            )
            require(
                free + reusable >= 4 * GIB + _retained(self.n) - self.retained,
                "headroom",
            )

    def _keep(self, t):
        saved = t.detach().clone()
        self.retained += saved.untyped_storage().nbytes()
        require(
            self.retained <= _retained(self.n) and saved.stride() == t.stride(),
            "capture",
        )
        return saved

    def _rng_check(self, before):
        torch = self.torch
        require(
            all(
                torch.equal(a, b)
                for a, b in zip(before, _rng(torch, self.device), strict=True)
            ),
            "RNG",
        )
        self.stats["rng_checks"] += 1

    def _phase(self, site):
        torch = self.torch
        v = self.visits[site]
        task = torch._C._current_graph_task_id()
        if not torch.is_grad_enabled():
            require(
                task < 0 and site < ELIGIBLE and not v["forward"] and v["no_grad"] < 3,
                "recycle",
            )
            return "no_grad"
        phase = "recompute" if task >= 0 else "forward"
        require(not v[phase] and v["forward"] == int(task >= 0), "checkpoint")
        return phase

    def _mask(self, site, args, kw):
        torch = self.torch
        x = kw.get("q_x")
        require(
            not self.closed
            and not args
            and site not in self.pending
            and x is kw.get("kv_x")
            and kw.get("use_cueq_triangle_kernels") is (site >= ELIGIBLE)
            and len(kw.get("biases", ())) == 2,
            "route",
        )
        mask, bias = kw["biases"]
        require(
            mask.shape == (1, self.n, 1, 1, self.n)
            and not mask.requires_grad
            and mask.dtype in (torch.float32, torch.bfloat16)
            and bias.shape == (1, 1, 4, self.n, self.n)
            and bias.dtype == x.dtype
            and bias.requires_grad == torch.is_grad_enabled()
            and mask.device == x.device == bias.device == self.device,
            "mask and bias",
        )
        lo, hi = torch.aminmax(mask.detach())
        require(math.isfinite(lo.item()) and hi.item() == 0.0, "additive mask")
        self.pending[site] = id(x)
        self.stats["mask_checks"] += 1

    def _watch(self, site, index, t):
        torch = self.torch

        def incoming(dy):
            v = self.visits[site]
            key = f"grad{index}"
            require(
                not self.closed
                and not torch.is_grad_enabled()
                and torch._C._current_graph_task_id() >= 0
                and v["forward"] == v["recompute"] == 1
                and not v[key]
                and dy.shape == self.shape
                and dy.dtype == torch.bfloat16
                and dy.device == self.device
                and dy.is_contiguous()
                and not dy.requires_grad
                and dy.storage_offset() == 0
                and not dy.is_neg(),
                "upstream",
            )
            enabled = _policy(torch, self.device)
            require(
                self.policies.setdefault(site, enabled) == enabled,
                "mixed upstream precision",
            )
            v[key] += 1
            self.stats["backward_autocast"] += int(enabled)
            self.stats["dense_upstream"] += 1
            if site in self.selected:
                sample = self.samples[site]
                sample["backward"] = enabled
                self._space()
                sample[index] = self._keep(dy)
                self.stats["sampled_upstream"] += 1
            # PyTorch keeps the live gradient when the hook returns None.

        self.hooks.callback(t.register_hook(incoming).remove)

    def _compare(self, site, mha, x, phase, views):
        torch, n = self.torch, self.n
        weights = tuple(
            layer.weight for layer in (mha.linear_q, mha.linear_k, mha.linear_v)
        )
        require(
            x.shape == (1, n, n, 128)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.requires_grad == (phase != "no_grad")
            and all(
                w.dtype == torch.float32
                and w.requires_grad
                and w.is_leaf
                and w.shape == (128, 128)
                and w.is_contiguous()
                for w in weights
            )
            and len(views) == 3
            and all(
                t.shape == self.shape
                and t.dtype == torch.bfloat16
                and t.requires_grad == x.requires_grad
                for t in views
            ),
            "live projection",
        )
        self._space()
        enabled = _policy(torch, self.device)
        tensors = (x, *weights, *views)
        versions = _versions(tensors)
        before = _rng(torch, self.device)
        with torch.no_grad():
            packed = self.eligibility.pack(*(t.detach() for t in views))
            direct = self.op.project(*(t.detach() for t in (x, *weights)), CONFIG)
            for label, a, b in zip(("q", "k", "v"), packed, direct, strict=True):
                _equal(torch, a, b, label)
                self.stats["verified_outputs"] += 1
        require(
            versions == _versions(tensors) and enabled == _policy(torch, self.device),
            "mutation",
        )
        self._rng_check(before)
        self.stats["activation_bf16"] += 1
        self.stats["weight_fp32"] += 3
        self.stats["forward_autocast"] += int(enabled)
        self.stats[FAMILIES[site]] += 1
        self.stats[phase] += 1
        if phase == "forward":
            if site in self.selected:
                self.samples[site] = dict(
                    inputs=tuple(self._keep(t) for t in (x, *weights)), forward=enabled
                )
            for index, t in enumerate(views):
                self._watch(site, index, t)

    def bind(self, site, mha):
        torch = self.torch
        original = mha._prep_qkv

        def inspect_mask(module, args, kw):
            self._mask(site, args, kw)

        @wraps(original)
        def observe(q_x, kv_x, apply_scale=True):
            phase = self._phase(site)
            require(
                not self.closed
                and self.pending.pop(site, None) == id(q_x)
                and q_x is kv_x
                and apply_scale is False
                and mha.training,
                "projection route",
            )
            eligible = self.eligibility.eligible(mha, q_x, kv_x, apply_scale)
            require(eligible is (site < ELIGIBLE), "unsupported layout")
            views = original(q_x, kv_x, apply_scale=apply_scale)
            if eligible:
                self._compare(site, mha, q_x, phase, views)
            else:
                require(
                    q_x.dtype == torch.float32
                    and len(views) == 3
                    and all(
                        t.dtype == torch.float32 and t.shape == self.shape
                        for t in views
                    ),
                    "confidence",
                )
                self.stats["confidence_fp32"] += 1
            self.visits[site][phase] += 1
            return views

        hook = mha.register_forward_pre_hook(inspect_mask, with_kwargs=True)
        self.hooks.callback(hook.remove)
        self.hooks.enter_context(patch.object(mha, "_prep_qkv", observe))

    def _replay(self, sample):
        torch = self.torch
        self._space()
        before = _rng(torch, self.device)
        leaves = sample["inputs"]
        dy = tuple(sample[i] for i in range(3))
        versions = _versions((*leaves, *dy))
        enabled = sample["backward"]
        nonzero = False
        for grad in dy:
            lo, hi = torch.aminmax(grad)
            require(
                math.isfinite(lo.item()) and math.isfinite(hi.item()),
                "nonfinite upstream",
            )
            nonzero |= bool(lo.item() or hi.item())
        require(nonzero, "empty upstream")

        def run(direct):
            with torch.enable_grad():
                args = tuple(t.detach().requires_grad_() for t in leaves)
                with torch.autocast(
                    self.device.type, enabled=sample["forward"], dtype=torch.bfloat16
                ):
                    y = (
                        self.op.project(*args, CONFIG)
                        if direct
                        else self.op.reference(*args)
                    )
                with torch.autocast(
                    self.device.type, enabled=enabled, dtype=torch.bfloat16
                ):
                    require(_policy(torch, self.device) == enabled, "replay autocast")
                    grads = torch.autograd.grad(y, args, dy)
                require(
                    all(
                        a.shape == g.shape and a.dtype == g.dtype
                        for a, g in zip(args, grads, strict=True)
                    ),
                    "VJP cast",
                )
                return tuple(t.detach() for t in (*y, *grads))

        stock = run(False)
        result = run(True)
        keys = ("detached_outputs",) * 3 + ("verified_dx",) + ("verified_dw",) * 3
        for key, a, b in zip(keys, stock, result, strict=True):
            _equal(torch, a, b, key)
            self.stats[key] += 1
        require(versions == _versions((*leaves, *dy)), "VJP mutation")
        self._rng_check(before)
        self.stats["sampled"] += 1
        self.stats["sampled_backward_autocast"] += int(enabled)

    def remove(self):
        self.closed = True
        self.hooks.close()
        self.pending.clear()
        self.policies.clear()
        self.samples.clear()
        self.retained = 0

    def close(self):
        try:
            require(
                not self.closed
                and not self.pending
                and set(self.samples) == set(self.selected)
                and self.retained == _retained(self.n),
                "incomplete sample",
            )
            recycles = self.visits[0]["no_grad"]
            expected = Counter(
                no_grad=recycles, forward=1, recompute=1, grad0=1, grad1=1, grad2=1
            )
            require(
                all(v == expected for v in self.visits[:ELIGIBLE])
                and all(
                    v == Counter(forward=1, recompute=1) for v in self.visits[ELIGIBLE:]
                ),
                "per-site counts",
            )
            self.hooks.close()
            for site in self.selected:
                self._replay(self.samples[site])
            peak = self.retained
            if self.device.type == "cuda":
                stats = self.torch.cuda.memory_stats(self.device)
                require(
                    (stats["num_alloc_retries"], stats["num_ooms"]) == self.pressure,
                    "memory pressure",
                )
                peak = stats["allocated_bytes.all.peak"]
            a, b, c = self.selected
            row = dict(
                version=1,
                crop=self.n,
                rank=self.rank,
                step=self.step,
                first=a,
                second=b,
                third=c,
                sites=ELIGIBLE,
                recycles=recycles,
                retained_bytes=self.retained,
                peak_allocated_bytes=peak,
                **self.stats,
            )
            return _check(row, self.n, self.rank, self.step)
        finally:
            self.remove()


def install(model, crop=768, *, rank, step):
    """Attach for one update. Call close after backward or remove on abort."""
    import torch

    from scripts.openbind.profiling import head_eligibility, head_projection

    require(
        type(crop) is int and crop == 768 and head_eligibility.CONFIG == CONFIG, "scope"
    )
    sites = list(head_eligibility.sites(model, crop=crop))
    require(
        tuple(family for family, _ in sites) == FAMILIES
        and len({id(mha) for _, mha in sites}) == len(FAMILIES),
        "sites",
    )
    tracker = _Tracker(
        torch.device("cuda", torch.cuda.current_device()),
        crop,
        rank,
        step,
        head_eligibility,
        head_projection,
    )
    try:
        for index, (_, mha) in enumerate(sites):
            tracker.bind(index, mha)
    except BaseException:
        tracker.remove()
        raise
    return tracker
