"""Factorial screen of the direct split backward and BF16 pair transition.

The four arms keep the same non-reentrant checkpoint policy. The two
independent layout traversals intentionally retain one block to match
the original layout census. They do not enter the timer.
"""

import json
import signal
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

from scripts.openbind.profiling import layout_stack as stack
from scripts.openbind.profiling.tpf_stack import require

GATE = "61745164b9f48bcc373297da0dfbcf18420c1222dbd6af2b391a893b2ca3493e"
ARMS = ("0", "gate", "split", "both")
KEEP = dict.fromkeys(ARMS, 0)
ORDERS = tuple(
    tuple(ARMS[stack.ARMS.index(k)] for k in order) for order in stack.ORDERS
)
META = dict(stack.META, gate=GATE, retain=KEEP)
ORIGINAL = stack.dispatch


@contextmanager
def dispatch(kernel, model, calls, modules, arm, observe=None):
    if observe is not None:
        require(arm == "split_keep1")
        with (
            patch.object(stack, "KEEP", {"split_keep1": 1}),
            ORIGINAL(kernel, model, calls, modules, arm, observe),
        ):
            yield
        return

    from scripts.openbind.profiling.gate_precise import Gate

    require(arm in ARMS and len(model.blocks) == 48)
    enabled = arm in ("gate", "both")
    path = "split" if arm in ("split", "both") else "0"
    count = [0] * 48

    def swiglu(module, previous, pos, x, use_kernel=False):
        require(not use_kernel and x.shape[-1] == 128 and x.numel() == 768 * 768 * 128)
        count[pos] += 1
        if enabled:
            return Gate.apply(module.linear_a(x), module.linear_b(x))
        return previous(x)

    with ExitStack() as cleanup:
        for i, block in enumerate(model.blocks):
            layer = block.pair_stack.pair_transition.swiglu
            require(layer.c_in == 128 and layer.c_out == 512)
            wrapper = partial(swiglu, layer, layer.forward, i)
            cleanup.enter_context(patch.object(layer, "forward", wrapper))
        with ORIGINAL(kernel, model, calls, modules, path):
            yield
    require(count == [2] * 48)


def protocol():
    return patch.multiple(
        stack, ARMS=ARMS, KEEP=KEEP, META=META, ORDERS=ORDERS, dispatch=dispatch
    )


def validate(row):
    with protocol():
        return stack.validate(row)


if __name__ == "__main__":
    signal.alarm(780)
    with protocol():
        print(json.dumps(stack.main(), allow_nan=False), flush=True)
