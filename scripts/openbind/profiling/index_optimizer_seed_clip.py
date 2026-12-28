"""Check 1,600 paired clipping decisions in the reversed seed-43 optimizer runs.

After saving the timing pair, pipe --emit to PYTHONPATH=candidate/src
python3 -BS - in repeat-H11LoxFL. Verify two independent exports using
--candidate-digest before binding PIN. Use --check and --report on stdin.
"""

from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_clip as first
from scripts.openbind.profiling import index_optimizer_seed_power as power
from scripts.openbind.profiling.stack_seed_stage import replace_once

PIN = "84b251a4555027f944cae8e1742fe9e25f9c5ef4c3b05029850bdef2c55dbfde"


def emit():
    with power.adapter():
        return first.emit()


def check(row, *, candidate=False):
    with power.adapter(), patch.object(first, "PIN", PIN):
        return first.check(row, candidate=candidate)


def report(row):
    with power.adapter(), patch.object(first, "PIN", PIN):
        text = first.report(row)
    text = replace_once(
        text,
        "Both used seed 42 and background delivery.",
        "Both used seed 43 and background delivery. Batched ran first.",
    )
    text = replace_once(
        text,
        f"The separate [five-update smoke]({power.STEM}-smoke.json)",
        f"The separate [seed-42 replay]({power.first.STEM}-smoke.json)",
    )
    return replace_once(
        text,
        "Gaps are absolute differences. Capping each norm at 10 gives a mean of",
        "Gaps are absolute differences. Signed changes from compiled to batched "
        f"were {row['mean_preclip_delta']:+.6f} in mean preclip norm, "
        f"{row['mean_capped_norm_delta']:+.6f} in mean capped norm and "
        f"{row['mean_loss_delta']:+.6f} in mean loss. Capping each norm at 10 "
        "gives a mean absolute gap of",
    )


def main():
    power.first.run_cli(__doc__, emit, check, report)


if __name__ == "__main__":
    main()
