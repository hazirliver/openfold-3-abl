"""One-update live direct-store substitution for the 768 smoke only.

Use the same implementation in recycles, forward and non-reentrant replay.
Watch the normalized input shared by linear_z, Q, K, V and linear_g. Keep
three detached samples with the original weight values and incoming MHA
gradients. After backward compare against isolated stock AND direct replays.
Never feed a detached replay into training. These checks synchronize.
"""

import math
from collections import Counter
from functools import wraps
from unittest.mock import patch

from scripts.openbind.profiling import verify_head_projection as base

require = base.require
KEYS = tuple(f"linear_{name}.weight" for name in "zqkvgo")
SITES = base.ELIGIBLE
SAMPLES = 3


def _kept(n, fp32):
    # Four BF16 pair tensors and both FP32 parameter and gradient copies.
    masks = (SAMPLES + fp32) * n * n * 2
    return SAMPLES * (4 * n * n * 128 * 2 + 2 * (5 * 128 + 4) * 128 * 4) + masks


def _check(row, n, rank, step):
    selected = base.positions(rank, step)
    require(
        type(row) is dict and all(type(v) is int for v in row.values()), "joint types"
    )
    r = base.RECYCLES[step - 201]
    calls = SITES * (r + 2)
    fp32 = row.get("fp32_masks", -1)
    require(0 <= fp32 <= SAMPLES, "mask count")
    expected = dict(
        version=1,
        crop=n,
        rank=rank,
        step=step,
        first=selected[0],
        second=selected[1],
        third=selected[2],
        sites=SITES,
        recycles=r,
        msa=8 * (r + 2),
        trunk=96 * (r + 2),
        confidence_fp32=16,
        no_grad=r * SITES,
        forward=SITES,
        recompute=SITES,
        direct=calls,
        stock=16,
        mask_checks=calls + 16,
        head_major=3 * calls,
        dense_upstream=3 * SITES,
        sampled=SAMPLES,
        reverse=sum(i % 2 for i in selected),
        fp32_masks=fp32,
        retained_bytes=_kept(n, fp32),
        rng_checks=calls + 2 * SAMPLES,
        stock_y=SAMPLES,
        stock_dx=SAMPLES,
        stock_dw=SAMPLES * len(KEYS),
        direct_y=SAMPLES,
        direct_dx=SAMPLES,
        direct_dw=SAMPLES * len(KEYS),
    )
    for key, limit in (
        ("forward_autocast", calls),
        ("backward_autocast", 3 * SITES),
        ("sampled_backward_autocast", SAMPLES),
        ("transposed_dy", SAMPLES),
    ):
        expected[key] = row.get(key, -1)
        require(0 <= expected[key] <= limit, key)
    require(
        expected["backward_autocast"] % 3 == 0
        and 0
        <= expected["backward_autocast"] // 3 - expected["sampled_backward_autocast"]
        <= SITES - SAMPLES,
        "joint precision",
    )
    peak = expected["peak_allocated_bytes"] = row.get("peak_allocated_bytes", 0)
    require(
        expected["retained_bytes"] <= peak <= 78 * base.GIB and row == expected,
        "joint coverage",
    )
    return row


def validate(proof, crop=768, *, rank=None, step=None):
    """Check a signed rank-update receipt using only the standard library."""
    require(type(crop) is int and crop == 768 and type(proof) is dict, "joint scope")
    return _check(
        proof,
        crop,
        proof.get("rank") if rank is None else rank,
        proof.get("step") if step is None else step,
    )


def _compare(torch, live, replayed, arm, branch):
    label = f"{arm} {branch}"
    require(
        not replayed.requires_grad
        and live.dtype == replayed.dtype
        and live.shape == replayed.shape
        and live.device == replayed.device
        and live.stride() == replayed.stride(),
        label + " layout",
    )
    if not torch.equal(live.view(torch.uint8), replayed.view(torch.uint8)):
        maximum = (live.float() - replayed.float()).abs().max().item()
        raise ValueError(f"Joint {label} bit mismatch (max abs {maximum:.8g})")
    lo, hi = torch.aminmax(live)
    require(math.isfinite(lo.item()) and math.isfinite(hi.item()), label + " nonfinite")


def _parameters(layer):
    mha = layer.mha
    result = {}
    for key in KEYS:
        name = key.split(".")[0]
        linear = getattr(layer if name == "linear_z" else mha, name)
        shape = (4 if name == "linear_z" else 128, 128)
        w = linear.weight
        require(
            linear.training
            and linear.bias is None
            and linear.precision is None
            and w.shape == shape
            and w.requires_grad
            and w.is_leaf
            and w.is_contiguous(),
            "joint weights",
        )
        result[key] = w
    require(len({x.data_ptr() for x in result.values()}) == len(KEYS), "shared weights")
    return result


class _Tracker(base._Tracker):
    def __init__(self, device, n, rank, step, eligibility, replay):
        super().__init__(device, n, rank, step, eligibility, replay)
        # Reuse the dense Q/K/V upstream checks without retaining those tensors.
        self.joint_sites, self.selected = self.selected, ()
        self.routes = Counter()
        self.stats.update(fp32_masks=0, transposed_dy=0, reverse=0)
        self.pair_shape = (1, n, n, 128)

    def _space(self):
        if self.device.type == "cuda":
            cuda = self.torch.cuda
            free, _ = cuda.mem_get_info(self.device)
            reusable = cuda.memory_reserved(self.device) - cuda.memory_allocated(
                self.device
            )
            require(
                free + reusable
                >= 6 * base.GIB + _kept(self.n, SAMPLES) - self.retained,
                "joint headroom",
            )

    def _keep(self, t):
        require(
            t.device == self.device
            and t.layout == self.torch.strided
            and not t.is_neg(),
            "joint capture",
        )
        self._space()
        saved = t.detach().clone()
        self.retained += saved.untyped_storage().nbytes()
        require(
            self.retained <= _kept(self.n, SAMPLES)
            and saved.stride() == t.stride()
            and saved.data_ptr() != t.data_ptr(),
            "joint retention",
        )
        return saved

    def _save_gradient(self, sample, key, t):
        torch = self.torch
        dtype, shape = t.dtype, t.shape

        def capture(grad):
            require(
                not self.closed
                and key not in sample
                and not torch.is_grad_enabled()
                and torch._C._current_graph_task_id() >= 0
                and not grad.requires_grad
                and grad.dtype == dtype
                and grad.shape == shape,
                "joint gradient " + key,
            )
            enabled = base._policy(torch, self.device)
            require(
                sample.setdefault("backward", enabled) == enabled, "joint gradient AMP"
            )
            if key == "dy":
                require(
                    grad.is_contiguous() or grad.transpose(1, 2).is_contiguous(),
                    "dY layout",
                )
                self.stats["transposed_dy"] += int(not grad.is_contiguous())
            else:
                require(grad.is_contiguous(), "gradient layout " + key)
            sample[key] = self._keep(grad)
            # Returning None leaves the real gradient in place.

        self.hooks.callback(t.register_hook(capture).remove)

    def _sample(self, site, layer, kw):
        torch = self.torch
        x = kw["q_x"]
        mask, bias = kw["biases"]
        reverse = bool(site % 2)
        strides = (1, 4, 4 * self.n) if reverse else (1, 4 * self.n, 4)
        require(
            site not in self.samples
            and bias.stride()[-3:] == strides
            and x.dtype == torch.bfloat16
            and x.shape == self.pair_shape
            and x.requires_grad
            and x.is_contiguous(),
            "orientation or input",
        )
        params = _parameters(layer)
        require(all(p.dtype == torch.float32 for p in params.values()), "FP32 leaves")
        self.stats["reverse"] += int(reverse)
        self.stats["fp32_masks"] += int(mask.dtype == torch.float32)
        sample = dict(
            x=self._keep(x),
            mask=self._keep(mask),
            forward=base._policy(torch, self.device),
            params={k: self._keep(t) for k, t in params.items()},
        )
        self.samples[site] = sample
        self._save_gradient(sample, "dx", x)
        for name, p in params.items():
            self._save_gradient(sample, name, p)

    def bind(self, site, layer):
        torch = self.torch
        mha = layer.mha
        stock = mha._prep_qkv
        family = base.FAMILIES[site]

        def before(module, args, kw):
            self._mask(site, args, kw)
            if site in self.joint_sites and self._phase(site) == "forward":
                self._sample(site, layer, kw)

        def after(module, args, y):
            if torch.is_grad_enabled() and torch._C._current_graph_task_id() < 0:
                sample = self.samples[site]
                require(
                    "y" not in sample
                    and y.requires_grad
                    and y.dtype == torch.bfloat16
                    and y.shape == self.pair_shape
                    and y.is_contiguous(),
                    "MHA output",
                )
                sample["y"] = self._keep(y)
                self._save_gradient(sample, "dy", y)

        @wraps(stock)
        def wrapped(q_x, kv_x, apply_scale=True):
            phase = self._phase(site)
            require(
                not self.closed
                and self.pending.pop(site, None) == id(q_x)
                and q_x is kv_x
                and apply_scale is False
                and mha.training,
                "joint route",
            )
            active = site < SITES
            require(
                q_x.dtype == (torch.bfloat16 if active else torch.float32),
                "joint precision",
            )
            policy = base._policy(torch, self.device) if active else False
            rng = base._rng(torch, self.device) if active else None
            route = "direct" if active else "stock"
            previous = self.routes[route]
            output = self.eligibility.route(
                family, mha, stock, self.routes, q_x, kv_x, apply_scale
            )
            require(
                self.routes[route] == previous + 1
                and len(output) == 3
                and all(
                    t.shape == self.shape
                    and t.device == self.device
                    and t.dtype == q_x.dtype
                    and t.requires_grad == (phase != "no_grad")
                    for t in output
                ),
                "joint dispatch",
            )
            if active:
                require(
                    all(t.is_contiguous() and t.storage_offset() == 0 for t in output)
                    and len({t.data_ptr() for t in (q_x, *output)}) == 4,
                    "head layout",
                )
                self._rng_check(rng)
                self.stats[family] += 1
                self.stats[phase] += 1
                self.stats["head_major"] += 3
                self.stats["forward_autocast"] += int(policy)
                if phase == "forward":
                    for i, t in enumerate(output):
                        self._watch(site, i, t)
            else:
                self.stats["confidence_fp32"] += 1
            self.visits[site][phase] += 1
            return output

        self.hooks.callback(
            mha.register_forward_pre_hook(before, with_kwargs=True).remove
        )
        if site in self.joint_sites:
            self.hooks.callback(mha.register_forward_hook(after).remove)
        self.hooks.enter_context(patch.object(mha, "_prep_qkv", wrapped))

    def _replay(self, site, sample):
        torch = self.torch
        names = {"x", "mask", "params", "forward", "backward", "y", "dy", "dx", *KEYS}
        require(
            sample.keys() == names and sample["backward"] == self.policies[site],
            "incomplete joint gradients",
        )
        self.stats["sampled_backward_autocast"] += int(sample["backward"])
        lo, hi = torch.aminmax(sample["dy"])
        require(
            math.isfinite(lo.item())
            and math.isfinite(hi.item())
            and bool(lo.item() or hi.item()),
            "empty or nonfinite dY",
        )
        args = (sample["x"], sample["mask"], sample["params"], sample["dy"])
        tensors = (*args[:2], *args[2].values(), args[3])
        versions = base._versions(tensors)
        for arm in ("stock", "direct"):
            self._space()
            before = base._rng(torch, self.device)
            y, dx, grads = self.op.evaluate(
                *args,
                reverse=bool(site % 2),
                forward_amp=sample["forward"],
                backward_amp=sample["backward"],
                direct=arm == "direct",
            )
            require(
                grads.keys() == set(KEYS) and versions == base._versions(tensors),
                "joint replay " + arm,
            )
            self._rng_check(before)
            for field, value in (("y", y), ("dx", dx)):
                _compare(torch, sample[field], value, arm, field)
                self.stats[arm + "_" + field] += 1
            for key in KEYS:
                _compare(torch, sample[key], grads[key], arm, "dw " + key)
                self.stats[arm + "_dw"] += 1
            del y, dx, grads, value
        self.stats["sampled"] += 1

    def close(self):
        try:
            require(
                not self.closed
                and not self.pending
                and set(self.samples) == set(self.joint_sites),
                "joint samples",
            )
            recycles = self.visits[0]["no_grad"]
            expected = Counter(
                no_grad=recycles, forward=1, recompute=1, grad0=1, grad1=1, grad2=1
            )
            require(
                all(v == expected for v in self.visits[:SITES])
                and all(
                    v == Counter(forward=1, recompute=1) for v in self.visits[SITES:]
                ),
                "joint per-site coverage",
            )
            self.hooks.close()
            for site in self.joint_sites:
                self._replay(site, self.samples[site])
            peak = self.retained
            if self.device.type == "cuda":
                stats = self.torch.cuda.memory_stats(self.device)
                require(
                    (stats["num_alloc_retries"], stats["num_ooms"]) == self.pressure,
                    "joint memory pressure",
                )
                peak = stats["allocated_bytes.all.peak"]
            a, b, c = self.joint_sites
            row = dict(
                version=1,
                crop=self.n,
                rank=self.rank,
                step=self.step,
                first=a,
                second=b,
                third=c,
                sites=SITES,
                recycles=recycles,
                retained_bytes=self.retained,
                peak_allocated_bytes=peak,
                **self.routes,
                **self.stats,
            )
            return _check(row, self.n, self.rank, self.step)
        finally:
            self.remove()


def install(model, crop=768, *, rank, step):
    """Substitute for one update only. Use close after backward or remove on abort."""
    import torch

    from scripts.openbind.profiling import head_eligibility, head_joint_replay

    require(
        type(crop) is int
        and crop == 768
        and head_eligibility.CONFIG == base.CONFIG
        and tuple(head_joint_replay.KEYS) == KEYS,
        "joint scope",
    )
    sites = list(head_eligibility.sites(model, crop=crop))
    layers = [
        layer
        for _, path, _ in head_eligibility.STACKS
        for block in model.get_submodule(path).blocks
        for layer in (block.pair_stack.tri_att_start, block.pair_stack.tri_att_end)
    ]
    require(
        tuple(family for family, _ in sites) == base.FAMILIES
        and len(layers) == len(sites)
        and all(
            layer.mha is mha for layer, (_, mha) in zip(layers, sites, strict=True)
        ),
        "joint site identity",
    )
    tracker = _Tracker(
        torch.device("cuda", torch.cuda.current_device()),
        crop,
        rank,
        step,
        head_eligibility,
        head_joint_replay,
    )
    try:
        for i, layer in enumerate(layers):
            tracker.bind(i, layer)
    except BaseException:
        tracker.remove()
        raise
    return tracker
