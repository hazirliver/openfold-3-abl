"""Time the two verified routes together on the candidate rank only."""

from contextlib import ExitStack

if __package__:
    from scripts.openbind.profiling import tpf_joint_timing as attention
    from scripts.openbind.profiling import tpf_tri_route as multiplication
else:
    import tpf_joint_timing as attention
    import tpf_tri_route as multiplication

ATTENTION = (
    "forward",
    "backward",
    "stock16_forward",
    "stock16_backward",
    "joint_forward",
    "joint_backward",
)
MULTIPLICATION = tuple(multiplication._counts(0, "joint"))
FIELDS = (
    "recycles",
    *("attention_" + name for name in ATTENTION),
    *("multiplication_" + name for name in MULTIPLICATION),
)
HEADER = ("version", "crop", "joint", "recycles")


def _require(ok):
    if not ok:
        raise ValueError("Invalid paired candidate timing")


def validate(proof, crop=768, *, joint: bool):
    """Reconstruct the exact route receipts from the rank's flat counters."""
    _require(
        joint is True
        and type(proof) is dict
        and proof.keys() == {*HEADER, *FIELDS}
        and all(type(v) is int for v in proof.values())
    )
    header = {k: proof[k] for k in HEADER}
    a = {k: proof["attention_" + k] for k in ATTENTION}
    m = {k: proof["multiplication_" + k] for k in MULTIPLICATION}
    attention.validate(header | a, crop, joint=True)
    multiplication.validate(dict(header, shadow=0, **m), crop, mode="joint")
    return proof


class _Timing:
    def __init__(self, a, m, crop, cleanup):
        self.a, self.m, self.crop = a, m, crop
        self.device = a.probe.device
        self._check()
        self.cleanup = cleanup.pop_all()

    def _check(self):
        p = self.a.probe
        _require(
            self.a.joint is True
            and p._compare_call is self.a.dispatch
            and self.m.mode == "joint"
            and p.torch is self.m.torch
            and p.device == self.device == self.m.device
            and self.device.type == "cuda"
            and type(self.device.index) is int
            and self.device.index >= 0
            and p.torch.cuda.current_device() == self.device.index
        )

    def remove(self):
        self.cleanup.close()

    def close(self):
        try:
            self._check()
            m = multiplication.validate(self.m.close(), self.crop, mode="joint")
            a = attention.validate(self.a.close(), self.crop, joint=True)
            _require(a["recycles"] == m["recycles"])
            return {
                **{k: a[k] for k in HEADER},
                **{"attention_" + k: a[k] for k in ATTENTION},
                **{"multiplication_" + k: m[k] for k in MULTIPLICATION},
            }
        finally:
            self.remove()


def install(model, crop=768, *, joint: bool):
    """Guard the candidate before loading either private library pair."""
    _require(joint is True and model is not None and type(crop) is int and crop == 768)
    from scripts.openbind.profiling import tpf_dual_build

    with ExitStack() as cleanup:
        a = attention.install(model, crop, joint=True)
        cleanup.callback(a.remove)
        m = multiplication.install(
            model, *tpf_dual_build.multiplication(), crop=crop, mode="joint"
        )
        cleanup.callback(m.remove)
        return _Timing(a, m, crop, cleanup)
