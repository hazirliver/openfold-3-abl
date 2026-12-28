"""Refresh the self-contained timing viewer from checked public summaries.

Use --check for a read-only freshness check. The HTML itself is the source
of the static markup. This writer replaces the single numeric data block.
"""

import argparse
import json
from pathlib import Path

from scripts.openbind.profiling.hopper_checks import require, unique

DOC = Path(__file__).resolve().parents[3] / "docs/research"
RECEIPTS = DOC / "profiling/hopper-20261228"
PAGE = DOC / "hopper-timing.html"
MARK = '<script id="measurements" type="application/json">'


def read(name):
    return json.loads(
        (RECEIPTS / f"{name}.json").read_bytes(), object_pairs_hook=unique
    )


def timing(seed):
    record = read(f"seed{seed}")
    require(not record["instrumented"] and record["seed"] == seed)
    return comparison(record["result"], ("original", "tiles"))


def comparison(result, roles):
    arms = []
    for k in roles:
        row = result[k]
        arms.append(
            [
                row["job"],
                round(row["tokens_s"], 2),
                round(row["allocation_tokens_s"], 2),
                round(row["telemetry"]["gpu"], 2),
                round(row["telemetry"]["watts"], 2),
            ]
        )
    require(len(result["block_saved_ms"]) == 12 and min(result["block_saved_ms"]) > 0)
    return dict(
        arms=arms,
        blocks=[round(v, 1) for v in result["block_saved_ms"]],
        allocation=round(result["allocation_gain_pct"], 2),
        clips=len(result["clip_mismatches"]),
    )


def traces(panel, n):
    require(
        panel["step_columns"]
        == ["rank", "step", "no_activity", "nccl_only", "other_only", "overlap"]
    )
    rows = panel["step_ms"]
    require(len(rows) == len({(r, s) for r, s, *_ in rows}) == n)
    gaps = []
    for gap, context in zip(panel["longest"], panel["longest_context"], strict=True):
        length, rank, step, end, _, _, phase, _, _, _, outer = gap
        label = phase or outer or "unmarked"
        require(any((r, s) == (rank, step) for r, s, *_ in rows))
        gaps.append(
            [
                rank,
                step,
                round(end),
                round(length, 1),
                label,
                round(context["gen2_ms"], 1),
            ]
        )
    require(len(gaps) == 10)
    return dict(
        gaps=gaps,
        steps=[[r, s, *[round(x, 3) for x in times]] for r, s, *times in rows],
        direct=round(panel["entire"]["compute_launch_or_node_pct"], 2),
    )


def payload():
    clock = read("clock")
    require(clock["instrumented"] and clock["seed"] == 42)
    captures = {
        clock["result"][k]["job"]: traces(clock[k]["traces"], 31)
        for k in ("tiles", "original")
    }
    require(set(captures) == {10324, 10325})
    for name, job in (("shapes", 10412), ("profile", 10716)):
        extra = read(name)
        require(extra["job"] == job)
        captures[job] = traces(extra["traces"], 32)
    treatments = {}
    for label, name, reference, jobs in (
        ("full", "live", "original", (10321, 10615)),
        ("graph", "integrated", "original", (10321, 10397)),
        ("gate", "live", "integrated", (10397, 10615)),
    ):
        receipt = read(name)
        require(receipt["seed"] == 42)
        pair = receipt["relative_to"][reference]
        roles = ("control", "trial")
        require(tuple(pair[k]["job"] for k in roles) == jobs)
        treatments[label] = comparison(pair, roles)
    return dict(
        training={s: timing(s) for s in (42, 43)},
        additional=treatments,
        captures=captures,
    )


def refresh(html, data):
    require(html.count(MARK) == 1)
    head, body = html.split(MARK)
    _, tail = body.split("</script>", 1)
    values = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return head + MARK + values + "</script>" + tail


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    require(PAGE.resolve(strict=True) == PAGE)
    old = PAGE.read_text()
    new = refresh(old, payload())
    if args.check:
        require(old == new)
    else:
        PAGE.write_text(new)


if __name__ == "__main__":
    main()
