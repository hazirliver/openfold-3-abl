"""Time the recurring 32-query, 128-key attention patterns on 9359.

Use backward_streams --emit for each immutable read. Run --collect on the
intermediate. Archive only the summary. Run --report on the checked summary.
"""

import json
import statistics as stats
import sys
from collections import Counter

from scripts.openbind.profiling import head_grad_trace as base
from scripts.openbind.profiling import index_backward_size as sizes
from scripts.openbind.profiling.hopper_checks import require, unique

FORWARD = "_train_diffusion"
BACK = "backward"
RAW = "7ab92ddc849f53d44031dc4767e9772f896ca060932ce124cd5720b8b4a7f3f5"
PIN = "a5ce9c2afd80e3c5b8f5d76543a104dbcf0e0aa0825fc098f1a06218f23aaccd"


def padded(height):
    require(type(height) is int and height > 0)
    return ((height + 31) // 32) * 32


def spans(phase, seq, p):
    """Disjoint intervals on one stream. Never merge through unrelated phases."""
    require(phase in (FORWARD, BACK))

    def signature(i, code, factor):
        key, _ = seq[i]
        return key[1] == code and key[2][0] == p * factor

    def hits(code, factor):
        return [i for i in range(len(seq)) if signature(i, code, factor)]

    norms = hits("1eb555b4a349d3bb", 128)
    forward = hits("254bc7963210d70d", 16)
    gradients = hits("c49df06dd5781f05", 16)
    ends = hits("0aa8b4c1334f6fd2", 128)
    require(len(gradients) == (len(forward) if phase == BACK else 0))
    previous = -1
    for index, q in enumerate(forward):
        start = max((n for n in norms if n < q), default=-1)
        stop = q + 3
        require(previous < start < q - 3 and stop <= len(seq))
        require(
            signature(q - 2, "c3bd36e3d4421e57", 64)
            and signature(q - 1, "c3bd36e3d4421e57", 64)
            and signature(q + 1, "f428dd0b489f5b42", 64)
            and all(
                seq[k][0][0] == "gemm" and seq[k][0][2][:3] == [1, 1, 4 * p]
                for k in (q - 3, q + 2)
            )
        )
        # The entire interval from the norm through the value product includes
        # query work. It is not all duplicate key work.
        yield "front", seq[start:stop]
        yield "adds", seq[q - 2 : q]
        previous = stop - 1
        if phase == FORWARD:
            continue
        w = gradients[index]
        finish = next((k for k in ends if k > w), -1)
        require(
            previous < w - 12
            and w + 9 < finish
            and signature(w - 12, "f428dd0b489f5b42", 16)
            and signature(w + 1, "3b6f8f6e8c6b690e", 16)
            and signature(w + 6, "57e0f50babb6e86b", 1)
        )
        transfers = [seq[w + k] for k in (2, 3, 4, 5, 7, 8, 9)]
        # 32 samples x 4 heads x 128 keys x p query positions x FP32.
        require(all(k == ["DtoD", None, [], 65536 * p] for k, _ in transfers))
        yield "grad", seq[w - 12 : finish + 1]
        yield "copies", transfers
        previous = finish


def collect(raw):
    require(raw["reference"] == base.PINS["kernels"])
    h, trace, _ = sizes.inputs()
    result = []
    for step, original in zip(sizes.TRAIN, trace["steps"], strict=True):
        p = padded(round(h[step][0] * 1000))
        totals = Counter()
        forward, replay = [], []
        backward_ns = 0
        for (number, phase), records in raw["events"]:
            if number != step:
                continue
            seq = [(raw["keys"][k], duration) for k, duration in records]
            if phase == BACK:
                backward_ns += sum(t for _, t in seq)
            for label, rows in spans(phase, seq, p):
                if label == "front":
                    (forward if phase == FORWARD else replay).append(
                        [key for key, _ in rows]
                    )
                    label = "forward" if phase == FORWARD else "recompute"
                totals[label] += sum(t for _, t in rows)
                if label in ("forward", "recompute", "grad"):
                    totals["cast_copy"] += sum(
                        t for k, t in rows if k[0] == "copy_cast"
                    )
        require(
            len(forward) == 6
            and forward == replay
            and round(original["work_ms"] * 1e6) == backward_ns
        )
        result.append(dict(step=step, padded=p, matches=len(forward), ns=dict(totals)))
    fingerprint = base.sp.fingerprint(raw)
    require(fingerprint == RAW)
    return dict(job=9359, rank=0, source=fingerprint, rows=result)


def model(scenario, factor):
    heights, _, _ = sizes.inputs()
    _, arrivals = sizes.phases.read(10007)

    def gain(frac, steps=sizes.phases.STEPS):
        return stats.fmean(
            min(
                frac * factor * padded(round(x * 1000)) / 1000 - dt / 1e6
                for x, dt in zip(heights[s], arrivals[s - 221], strict=True)
            )
            for s in steps
        )

    target = (
        sizes.phases.side("index-adds-768-pair")["fused"]["seconds_per_update"]
        * 1000
        / 101
    )
    needed = sizes.phases.required(gain, target)
    threshold = "Out of reach" if needed is None else f"{needed:.1%}"
    return (
        f"| {scenario} | {factor:.2f} | {gain(0.5):.1f} "
        f"| {gain(0.5, sizes.phases.OMIT):.1f} | {gain(1):.1f} | {threshold} |"
    )


def report(data):
    require(data["source"] == RAW and base.sp.fingerprint(data) == PIN)
    rows = data["rows"]
    fields = ("forward", "recompute", "grad", "cast_copy", "adds", "copies")
    results = []
    for r in rows:
        cells = " | ".join(f"{r['ns'][k] / 1e6:.2f}" for k in fields)
        results.append(f"| {r['step']} | {r['padded']} | {cells} |")

    def rate(names):
        return stats.median(
            sum(row["ns"][k] for k in names) / row["padded"] / 1000 for row in rows
        )

    scenarios = [
        model("Adds and seven copies", rate(("adds", "copies"))),
        model("All copies, casts and those adds", rate(fields[3:])),
        model("Whole measured intervals", rate(fields[:3])),
    ]
    model_code = "../../../../openfold3/projects/of3_all_atom/config/model_config.py"
    attn = "../../../../openfold3/core/model/primitives/attention.py"
    blocks = "../../../../openfold3/core/utils/atom_attention_block_utils.py"
    return f"""# Atom attention at 768 tokens

[Rank zero of 9359](stack-compile-768-kernels.json) showed six matching
patterns per update in training diffusion and six in backward. All 30
forward sequences matched the corresponding recompute sequences in launch
shape, order and symbol. The shapes fit
[32 queries and 128 keys]({model_code}#L42) and the two additions in the
[attention implementation]({attn}#L158).

## Measured GPU work in milliseconds

Forward and recompute start at the nearest large layer normalization before
the softmax and end with the value product. Gradient starts 12 operations
before the corresponding softmax backward and ends with the first matching
normalization backward. These disjoint intervals include query and key work.
The last three columns are subsets. Each of seven device copies per gradient
site had the exact byte count of a full FP32 score tensor. Order and size
cannot establish tensor identity.

| Step | Atoms padded | Forward | Replay | Gradient | Copy/cast | Adds | Device copies |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(results)}

## Projected savings in 10007

Use the median observed milliseconds per thousand padded atoms. Apply the
same fractional saving to each rank and reselect the last arrival over
[23 complete intervals](index-phase-windows.md). The second half-cost
estimate excludes 240–241. The required reduction targets 1% throughput
on [9981](index-adds-768-pair.json). Each scenario includes the preceding one.

| Work targeted | ms/1k | Halve, ms | Omit 240–241, ms | Remove all, ms | Required |
|---|---:|---:|---:|---:|---:|
{chr(10).join(scenarios)}

Defer a standalone addition kernel. Even eliminating those adds and every
copy and cast in the measured intervals falls short of 1% under this model.
The [key gather]({blocks}#L186) can repeat the same atom across four windows.
A larger change would need to reduce projection or normalization costs too.
Preserve gradient accumulation order and check actual upstream gradients.
These estimates overlap the [family model](index-backward-size.md)."""


if __name__ == "__main__":
    if sys.argv[1:] not in (["--collect"], ["--report"]):
        sys.exit("Use --collect or --report on stdin")
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if sys.argv[1] == "--collect":
        output = collect(data)
        require(base.sp.fingerprint(output) == PIN)
        print(json.dumps(output, indent=2, allow_nan=False))
    else:
        print(report(data))
