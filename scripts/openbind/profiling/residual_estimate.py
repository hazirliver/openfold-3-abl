"""Project isolated H100 timings onto the archived 768 schedule, per GPU.

The projection assumes the two observed first-batch layouts persist, including
replay through all four additions. It does not establish exposed wall time.
The synthetic checkpoint encloses one operation rather than a full block and
the observers did not capture the upstream gradient at the residual.
"""

import json
from collections import Counter
from pathlib import Path

from scripts.openbind.profiling import check_residual_bf16 as probe
from scripts.openbind.profiling import hopper_flops, pair_layout

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
SUMMARY = (
    "hybrid-attn-prefetch-8-1x8-768/candidate/runs/compare-turbo-768-9095/summary.json"
)
SITES = ("tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end")


def sites_per_pass(layout):
    """Check the first batch with one no-grad recycle and one replay."""
    pair_layout.validate(layout, 768)
    rows = {
        (r["family"], r["site"], r["edge"], r["grad_enabled"]): r
        for r in layout["records"]
    }
    if len(rows) != len(layout["records"]):
        raise ValueError("Mixed layouts within an observed edge")
    sites = Counter()
    for family in ("msa", "trunk"):
        n = layout["blocks"][family]
        for site in (*SITES, "pair_transition"):
            name = "transposed" if site == "tri_att_end" else "dense"
            meta = probe.case_metadata(768, name, "checkpoint")
            for grad, calls in ((0, 1), (1, meta["checks"]["calls_per_arm"])):
                for edge, stride in (
                    ("in", "residual_stride"),
                    ("out", "update_stride"),
                ):
                    # Entering the transition proves replay reached the preceding
                    # addition, even if early stop prevents the transition return.
                    if site == "pair_transition" and edge == "out":
                        continue
                    row = rows[family, site, edge, grad]
                    if (row["dtype"], row["stride"], row["count"]) != (
                        "bfloat16",
                        meta[stride],
                        n * calls,
                    ):
                        raise ValueError(
                            f"Unexpected {family} {site} {edge} layout or coverage"
                        )
            if site in SITES:
                sites[name] += n
    return sites


def estimate(report, sites, draws):
    """Count a checkpoint timing once, including its replay and backward."""
    probe.validate(report)
    passes = dict(no_grad=sum(draws), plain=0, checkpoint=len(draws))
    cases = []
    no_replay = dict(no_grad=sum(draws), plain=len(draws), checkpoint=0)
    plain_ms = 0
    for case in report["cases"]:
        layout, mode = case["layout"], case["mode"]
        units = sites[layout] * passes[mode]
        ms = case["median_paired_saved_ms"]
        plain_ms += ms * sites[layout] * no_replay[mode] / len(draws)
        cases.append(
            dict(
                layout=layout,
                mode=mode,
                timing_units=units,
                forwards=units * case["checks"]["calls_per_arm"],
                projected_ms_per_update=ms * units / len(draws),
            )
        )
    return dict(
        timed_updates=len(draws),
        extra_recycles=sum(draws),
        cases=cases,
        forwards_per_update=sum(c["forwards"] for c in cases) / len(draws),
        projected_ms_per_update=sum(c["projected_ms_per_update"] for c in cases),
        projected_ms_per_update_without_checkpointing=plain_ms,
    )


def archived(root=ROOT):
    def read(name):
        return json.loads((root / name).read_text())

    layout = read("pair-layout-768.json")["layout"]
    if layout != read("pair-grad-768-smoke.json")["layout"]:
        raise ValueError("Different first-batch layouts")
    seed, draws = hopper_flops.timed_recycles(read(SUMMARY))
    if seed != 42 or hopper_flops.SCHEDULES[seed][0] != "1":
        raise ValueError("Expected the seed-42 schedule with one initial recycle")
    (report,) = read("residual-bf16-768.json")["records"]
    return estimate(report, sites_per_pass(layout), draws)


if __name__ == "__main__":
    print(json.dumps(archived(), indent=2))
