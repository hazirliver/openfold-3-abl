"""Route one 768 timing update through the verified wheel or joint kernels.

Both arms install the smoke probe's native hooks and load the pinned pair.
Replace only that instance's comparison callback before the first launch.
The timing path checks host metadata and forwards the original buffers once.
Numerical and RNG evidence must come from the separate live smoke.
"""

from functools import partial

if __package__:
    from scripts.openbind.profiling import tpf_joint_route as route
else:
    import tpf_joint_route as route


def _require(ok, label):
    if not ok:
        raise ValueError(f"TPF joint timing failed ({label})")


def validate(proof, crop=768, *, joint: bool):
    """Verify a rank-update. The harness must match recycles to its draw."""
    route._crop(crop)
    _require(type(joint) is bool, "arm")
    _require(
        type(proof) is dict and all(type(v) is int for v in proof.values()),
        "receipt types",
    )
    r = proof.get("recycles", -1)
    _require(0 <= r <= 3, "recycles")
    forward = 104 * (r + 2)
    _require(
        proof
        == dict(
            version=1,
            crop=crop,
            joint=int(joint),
            recycles=r,
            forward=forward,
            backward=104,
            stock16_forward=16 * (r + 2),
            stock16_backward=16,
            joint_forward=forward if joint else 0,
            joint_backward=104 if joint else 0,
        ),
        "coverage",
    )
    return proof


def _dispatch(torch, device, crop, joint, counts, backward, original, trial, args):
    width = route._layout(torch, device, crop, backward, args)
    stream = route._stream(torch, device)
    use_joint = joint and width == 32
    native = trial if use_joint else original
    _require(native(*args) is None, "native return")
    _require(route._stream(torch, device) == stream, "stream")
    key = "backward" if backward else "forward"
    if width == 16:
        counts["stock16_" + key] += 1
    else:
        counts[key] += 1
        counts["joint_" + key] += int(use_joint)


class _Timing:
    def __init__(self, probe, joint):
        self.probe, self.joint = probe, joint
        self.counts = dict.fromkeys(
            (
                "forward",
                "backward",
                "stock16_forward",
                "stock16_backward",
                "joint_forward",
                "joint_backward",
            ),
            0,
        )
        # _Probe._call retains its nesting, abort and cleanup guards. No
        # process-wide class patch or second layer of native hooks is needed.
        self.dispatch = partial(
            _dispatch, probe.torch, probe.device, probe.n, joint, self.counts
        )
        probe._compare_call = self.dispatch

    def remove(self):
        self.probe.remove()

    def close(self):
        p = self.probe
        try:
            _require(not (p.closed or p.failed or p.busy), "incomplete")
            _require(
                p._compare_call is self.dispatch
                and not any(p.counts.values())
                and len(p.hooks) == 3
                and all(getattr(m, k, None) is h for m, k, h in p.hooks),
                "hooks",
            )
            return validate(
                dict(
                    version=1,
                    crop=p.n,
                    joint=int(self.joint),
                    recycles=self.counts["forward"] // 104 - 2,
                    **self.counts,
                ),
                p.n,
                joint=self.joint,
            )
        finally:
            self.remove()


def install(model, crop=768, *, joint: bool):
    """Install before one update, close after backward, remove on abort."""
    route._crop(crop)
    _require(type(joint) is bool and model is not None, "timing scope")
    probe = route.install(model, crop)
    try:
        return _Timing(probe, joint)
    except BaseException:
        probe.remove()
        raise
