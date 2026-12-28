"""Scoped BMM timing path after separate numerical qualification.

Install on the model for one update, then close after backward. Call remove
on abort. The receipt certifies layout and dispatch coverage only. There is
no reference product, tensor comparison, RNG read or explicit synchronization.
"""


def require(ok):
    if not ok:
        raise ValueError("Unexpected BMM timing dispatch")


def validate(row, crop=768):
    """Validate one rank-update with the standard library alone."""
    require(type(crop) is int and crop == 768)
    expected = dict(
        version=1,
        crop=768,
        sites=8,
        forward=8,
        recompute=8,
        backward=16,
        packed_operands=64,
        packed_products=32,
    )
    require(type(row) is dict and row == expected)
    require(all(type(n) is int for n in row.values()))
    return row


class _Packed:
    """The sole replacement on the trial instance. Keep its dispatch scopes."""

    def __init__(self, trial, scope):
        import torch

        self.device = scope.device
        n = scope.crop
        self.shape = (128, n, n)
        self.dense = (n**2, n, 1)
        self.strided = torch.strided
        self.pack = trial.probe.pack
        self.layout = trial.obs.layout
        self.products = 0
        self.expected = {}
        phases = (("forward", 0), ("recompute", 0), ("backward", 0), ("backward", 1))
        for swapped in (False, True):
            calls = trial.probe.expected_calls(swapped, n)
            for (phase, i), spec in zip(phases, calls, strict=True):
                self.expected[swapped, phase, i] = (
                    getattr(torch, spec["dtype"]),
                    tuple(map(tuple, spec["strides"])),
                )

    def check(self, tensor, dtype, stride):
        require(
            tensor.device == self.device
            and tensor.layout == self.strided
            and tensor.shape == self.shape
            and tensor.dtype == dtype
            and tensor.stride() == stride
            and not tensor.is_conj()
            and not tensor.is_neg()
        )

    def __call__(self, func, args, record, swapped):
        key = swapped, record["phase"], len(record["calls"])
        require(key in self.expected and len(args) == 2)
        dtype, strides = self.expected[key]
        for x, stride in zip(args, strides, strict=True):
            self.check(x, dtype, stride)
        a, b = self.pack(args[0]), self.pack(args[1])
        self.check(a, dtype, self.dense)
        self.check(b, dtype, self.dense)
        product = func(a, b)
        self.check(product, dtype, self.dense)
        record["calls"].append([self.layout(t) for t in (*args, product)])
        self.products += 1
        return product


class _Timing:
    def __init__(self, trial, scope):
        self.scope = scope
        self.trial = trial
        try:
            self.packed = _Packed(trial, scope)
            scope.product = self.packed
        except BaseException:
            scope.remove()
            raise

    def remove(self):
        self.scope.remove()

    def close(self):
        scope, trial = self.scope, self.trial
        # Reconcile the observed launches directly. The shadow-only close
        # method would attest numerical checks that this path never performs.
        observation = trial.obs._Tracker.close(scope)
        summary = observation["summary"]
        require(not scope.failed and not scope.dispatching and summary["matches"])
        require(scope.product is self.packed and scope.checks == 0)
        require(self.packed.products == 32)
        if scope.device.type == "cuda":
            for site in observation["sites"]:
                site["visits"].sort(key=lambda v: trial.obs.PHASES.index(v["phase"]))
            require(trial.fingerprint(observation) == trial.OBSERVATION)
        proof = dict(
            version=1,
            crop=scope.crop,
            **{k: summary[k] for k in ("sites", "forward", "recompute", "backward")},
            packed_operands=2 * self.packed.products,
            packed_products=self.packed.products,
        )
        if scope.device.type == "cuda":
            validate(proof)
        return proof


def install(model, crop=768):
    if __package__:
        from scripts.openbind.profiling import bmm_pack_trial as trial
    else:
        import bmm_pack_trial as trial

    return _Timing(trial, trial.install(model, crop=crop))
