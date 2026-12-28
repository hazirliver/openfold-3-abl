"""Bridge the private joint timing harness to the two triangle projections."""

import hashlib
from functools import lru_cache
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import tpf_tri_route as route
else:
    import tpf_tri_route as route

# Only the private prefix adapter provides the pinned projection loader.
ADAPTER = "c8396e886021de33454cdec0c01e248592f039bf70beefa729d01cf710d4f0e4"


@lru_cache(maxsize=1)
def _bridge():
    # The repository's tpf_joint_route is an unrelated attention probe.
    path = Path(__file__).with_name("tpf_joint_route.py")
    route._require(
        __name__ == "scripts.openbind.profiling.tpf_joint_timing"
        and path.is_file()
        and path.resolve() == path
        and Path(route.__file__).resolve() == path.with_name("tpf_tri_route.py")
        and hashlib.sha256(path.read_bytes()).hexdigest() == ADAPTER,
        "staged projection adapter",
    )
    from scripts.openbind.profiling import tpf_joint_route

    route._require(
        Path(tpf_joint_route.__file__).resolve() == path
        and tpf_joint_route.tpf_tri_route is route,
        "projection loader identity",
    )
    return tpf_joint_route


def _mode(joint):
    route._require(type(joint) is bool, "timing arm")
    return "joint" if joint else "original"


def validate(proof, crop=768, *, joint: bool):
    return route.validate(proof, crop, mode=_mode(joint))


def install(model, crop=768, *, joint: bool):
    mode = _mode(joint)
    route._scope(crop, mode)
    route._require(model is not None, "training model")
    return route.install(model, *_bridge().modules(), crop=crop, mode=mode)
