"""Paired diagnostic, preserving the preparation cost."""

# ruff: noqa: E501
import json

from plots import BLUE, ORANGE, ROOT, TEAL, bar


def main():
    p = ROOT / "exports/replaychecks"
    ref, test = [json.loads((p / (k + ".json")).read_text()) for k in ("R01", "R02")]
    assert (
        test["matched"]
        and ref["valid"] == test["valid"]
        and ref["recycles"] == test["recycles"]
    )
    a, b = [x["windows"]["221-244"] for x in (ref, test)]
    prime = test["prime_ms"] / 1000
    bar(
        "prefill",
        "Ready batches shortened the timed window",
        "One diagnostic pair   /   cuEq 384   /   24 updates on eight H100s",
        [
            ("Stock input delivery", a, BLUE),
            ("Ready before timing", b, TEAL),
            ("Preparation alone", prime, ORANGE),
            ("Preparation + execution", prime + b, ORANGE),
        ],
        "s",
    )
    body = f"""# R01 and R02 · Moving input work outside the window

Preparing 24 batches per rank in advance shortened the timed window by {a - b:.2f} s, but adding preparation back made the run {prime + b - a:.2f} s longer.

![Input preparation and training times](../figures/prefill.svg)

Could the 236 delay persist if the model received the same crops without waiting? One pair resumed the full step-200 checkpoint on the same ordered GPUs. Both runs used cuEq 384, eight ranks, one loader worker per rank, the original seed and epoch length, identical marker settings, barriers at 220 and a CUDA fence at 244. The first used regular prefetch depth two. In the second, the trainer took the next 24 collated batches from the existing iterator before starting the timer, then returned them in order. Both terminated together across ranks after update 244 and passed the separate 352-sample audit. Neither qualifies as a 200-update control.

| Quantity | R01 regular delivery | R02 ready batches |
|---|---:|---:|
| Preparation barrier and queue fill (s) | {ref["prime_ms"] / 1000:.3f} | {prime:.3f} |
| Updates 221–244 (s) | {a:.3f} | {b:.3f} |
| Updates 233–237 (s) | {ref["windows"]["233-237"]:.3f} | {test["windows"]["233-237"]:.3f} |
| Update 236 host interval (s) | {ref["windows"]["236-236"]:.3f} | {test["windows"]["236-236"]:.3f} |
| Rank 0 wait at 236 (ms) | 7,537.25 | 0.007 |
| Spread at first reduction at 236 (ms) | 8,125.88 | 789.96 |
| Peak allocated per GPU (GiB) | {ref["peak"]:.2f} | {test["peak"]:.2f} |

The difference of **{1000 * (a - b) / 24:,.0f} ms/update** is a diagnostic contrast. R02 changes the overlap of worker CPU activity, memory pressure and GPU work. A production change must reduce service time or overlap more work while paying all preparation costs. The Slurm task-level memory samples in [resource accounting](../reports/evidence.md) do not measure the peak of the full queue.

The largest per-rank absolute loss difference was {test["max_loss_delta"]:.5f} at rank 1, step 235. Rank-mean absolute differences averaged 0.00094 before queue fill and 0.00242 over 221–244. The same R01 comparison with clean A1 reached a maximum of 0.10510 over 221–244. Restart noise is present. Crop, recycle, learning-rate and finite gradient checks do not prove bitwise feature identity or accuracy.

Rebuild with `python3 scripts/openbind/profiling/replay_report.py`. Run each mode in a new attempt on the same node, waiting for the first check to pass.

```bash
STOP=244 bash scripts/openbind/profiling/launch.sh cueq 384 paired "$NODE"
STOP=244 bash scripts/openbind/profiling/launch.sh cueq 384 prefill "$NODE"
```

[R01 metrics](../exports/replaychecks/R01.json) · [R02 metrics](../exports/replaychecks/R02.json) · [R01 phases](../exports/replaychecks/R01-timeline.json) · [R02 phases](../exports/replaychecks/R02-timeline.json) · [Input study](../reports/input.md)
"""
    (ROOT / "results/R01-R02.md").write_text(body)
    path = ROOT / "reports/input.md"
    title = "## Paired ready-batch test"
    path.write_text(
        path.read_text().split(title)[0].rstrip()
        + f"\n\n{title}\n\n[The 24-update test](../results/R01-R02.md) reduced the timed interval from {a:.2f} to {b:.2f} s. Preparation took {prime:.2f} s outside the window. This confirms that earlier delivery can shift the last arrival. It leaves the benefit of a faster preprocessing implementation unmeasured.\n"
    )


if __name__ == "__main__":
    main()
