"""Repeat 9785 with the installed and combined timed positions exchanged."""

import json
import signal
import sys
from unittest.mock import patch

from scripts.openbind.profiling import tpf_stack_trace as trace


def exchange():
    """Hold warmup, every draw, the other two arms and the observer fixed."""
    orders = trace.combo.ORDERS
    first = trace.combo.META["warmup_rounds"]
    swap = {"installed": "both", "both": "installed"}
    return orders[:first] + tuple(
        tuple(swap.get(k, k) for k in order) for order in orders[first:]
    )


def validate(row):
    trace.require(
        type(row) is dict
        and type(row.get("swap_job")) is int
        and row["swap_job"] == 9785
    )
    with patch.object(trace.combo, "ORDERS", exchange()):
        trace.validate({k: v for k, v in row.items() if k != "swap_job"})
    return row


def run():
    with patch.object(trace.combo, "ORDERS", exchange()):
        row = trace.run()
    return validate(dict(row, swap_job=9785))


if __name__ == "__main__":
    signal.alarm(600)
    try:
        print(json.dumps(run(), allow_nan=False), flush=True)
    except Exception as exc:
        frame, lines = exc.__traceback__, []
        while frame:
            if frame.tb_frame.f_globals.get("__file__") in (__file__, trace.__file__):
                lines.append(str(frame.tb_lineno))
            frame = frame.tb_next
        print(
            "Swapped trace failed", type(exc).__name__, "/".join(lines), file=sys.stderr
        )
        raise SystemExit(1) from None
