"""Compare 16-rank numerical variation across three controls and one trial.

Feed --emit to python3 -BS - in the private profiling directory. Only the
six aggregate comparisons leave the stage. Apply --check then --report locally.
"""

import argparse
import hashlib
import inspect
import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_clip as clip
from scripts.openbind.profiling import index16_pair_power as power
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_clip_check import digest
from scripts.openbind.profiling.stack_seed_drift import verify_campaigns

PINS = (
    (
        "repeat-SMAZjsTY",
        "stack16_delivery",
        "e5efe7b0314cec2231ccf5e29d58160d5e6f9707ce9c6ba0ac4e7d520cd3f603",
        ((9552, "candidate"),),
    ),
    (
        "repeat-OFjE6l5r",
        "stack16_optimizer",
        "4a7aeef4bc219e27dcac48ea1c1da9e9620ebed91f8957071a26a859808e0313",
        ((9627, "baseline"),),
    ),
    (
        clip.CAMPAIGN,
        "index16_pair",
        power.PLAN,
        ((9888, "baseline"), (9889, "candidate")),
    ),
)
PIN = "475197d9ff04ca0a3eceb66c6db9e53580f9024c4588c8a9217260016408041d"
FIELDS = ("clip_disagreements", "norm_mae", "capped_mae", "loss_mae", "update_mae")


def records(history=False):
    (delivery,) = [s for s in card.GROUPS[768] if s.jobs == (9551, 9552)]
    specs = [delivery, card.optimizer16_pair(card.ROOT)]
    if not history:
        specs.append(card.INDEX16)
    result = []
    for spec in specs:
        row = card.read(card.ROOT / (spec.timing + ".json"))
        card.timing(spec, 768, row)
        require(
            (
                row["parent_job"],
                row["audit_job"],
                row["schedule_job"],
                row["reference_job"],
                row["depth"],
            )
            == (8433, 8432, 9007, 9368, 8)
        )
        result.append((spec, row))
    return result


def differences(a, b):
    """Pair by update and rank before averaging. Equal to 10 is unclipped."""

    def distance(x, y):
        return fmean(abs(i - j) for i, j in zip(x, y, strict=True))

    def first(x, y):
        return next(
            (
                201 + i // 16
                for i, (u, v) in enumerate(zip(x, y, strict=True))
                if u != v
            ),
            None,
        )

    x, u, m = a
    y, v, n = b
    require(len(x) == len(y) == len(u) == len(v) == 3200 and len(m) == len(n) == 200)
    return dict(
        first_norm=first(x, y),
        first_loss=first(u, v),
        clip_disagreements=sum((i > 10) != (j > 10) for i, j in zip(x, y, strict=True)),
        norm_mae=distance(x, y),
        capped_mae=distance([min(10, i) for i in x], [min(10, i) for i in y]),
        loss_mae=distance(u, v),
        update_mae=distance(m, n),
    )


def collect(readers):
    root = Path.cwd()
    verify_campaigns(root, readers)
    sys.path.insert(0, str(root / readers[1][0] / "candidate/src"))
    from scripts.openbind.profiling import hopper_tails
    from scripts.openbind.profiling.stack16_optimizer import _replay
    from scripts.openbind.summarize import compare, load_run

    samples = {}
    ref = None
    for folder, _, runs, _, _ in readers:
        for job, side, norm_digest in runs:
            run = root / folder / side / "runs" / f"compare-turbo-768-{job}"
            require(run.resolve(strict=True) == run)
            data = load_run(run)
            summary, batches, means, timed, lr = data
            require(
                summary["world_size"] == 16
                and summary["finite"] is True
                and list(batches) == list(means) == list(lr) == list(range(201, 401))
                and timed == list(range(221, 401))
            )
            norms = hopper_tails.norms(batches, 16)
            require(digest(hopper_tails.stats(norms)) == norm_digest)
            items = [sample for batch in batches.values() for sample in batch]
            identity = ([sample["valid_tokens"] for sample in items], _replay(run))
            if ref is None:
                ref, expected = data, identity
            matched = compare(data, ref)
            require(
                identity == expected
                and matched["lr_matches"]
                and all(matched["input_matches"].values())
                and all(matched["provenance_matches"].values())
                and (matched["speedup"] or matched["cross_node_ratio"])
            )
            samples[job] = (
                list(norms.values()),
                [x["components"]["loss"] for x in items],
                list(means.values()),
            )
    return [
        dict(left=i, right=j, **differences(samples[i], samples[j]))
        for i, j in combinations(samples, 2)
    ]


def emit(history=False):
    readers = []
    for (spec, row), (folder, module, plan, roles) in zip(
        records(history), PINS[: 2 if history else 3], strict=True
    ):
        reader = Path(__file__).with_name(module + ".py")
        sha = hashlib.sha256(reader.read_bytes()).hexdigest()
        runs = []
        for job, side in roles:
            arm = row[spec.roles[spec.jobs.index(job)]]
            require(arm["timed_valid_tokens"] == 1611690)
            runs.append((job, side, digest(arm["preclip"])))
        # Each original extractor checks its own stage and dispatch against 9368.
        script = f"""import hashlib,json,sys
from pathlib import Path
def verify(p,stamp):
    f=Path(p).absolute()
    if f.resolve(strict=True)!=f or hashlib.sha256(f.read_bytes()).hexdigest()!=stamp:
        sys.exit(1)
verify("plan.json",{plan!r})
for side in ("baseline","candidate"):
    manifest=Path(side)/"preflight/helpers"
    verify(manifest,json.loads(Path("plan.json").read_bytes())["manifests"][side+"/helpers"])
    for line in manifest.read_text().splitlines():
        stamp, name=line.split("  ",1)
        verify(Path(side)/"src"/name,stamp)
verify("candidate/src/scripts/openbind/profiling/{module}.py",{sha!r})
from scripts.openbind.profiling import {module} as reader
print(json.dumps(reader.extract(Path.cwd(),*{spec.jobs!r}),allow_nan=False))
"""
        readers.append((folder, spec.jobs, runs, script, digest(row)))
    funcs = "\n".join(
        inspect.getsource(f)
        for f in (require, digest, verify_campaigns, differences, collect)
    )
    return f"""import json,hashlib,sys,subprocess
from pathlib import Path
from itertools import combinations
from statistics import fmean
{funcs}
try:
    print(json.dumps(collect({readers!r}),allow_nan=False))
except Exception as e:
    t=e.__traceback__
    while t.tb_next:
        t=t.tb_next
    sys.exit(f"Variation check failed in {{t.tb_frame.f_code.co_name}}:{{t.tb_lineno}}")
"""


def _compare(row, x, y):
    require(row.keys() == set(FIELDS) | {"first_norm", "first_loss", "left", "right"})
    require(
        type(row["left"]) is type(row["right"]) is int
        and (row["left"], row["right"]) == (x["job"], y["job"])
    )
    require(all(card.number(row[k]) >= 0 for k in FIELDS))
    for metric in ("norm", "loss"):
        first = row["first_" + metric]
        require(
            (first is None and not row[metric + "_mae"])
            or (type(first) is int and 201 <= first <= 400 and row[metric + "_mae"] > 0)
        )
    a, b = x["preclip"], y["preclip"]
    n, m = a["above_threshold"], b["above_threshold"]
    d = row["clip_disagreements"]
    require(
        type(d) is int
        and abs(n - m) <= d <= min(n + m, 6400 - n - m)
        and (n + m - d) % 2 == 0
    )
    require(
        row["capped_mae"] <= min(10, row["norm_mae"]) + 1e-12
        and row["update_mae"] <= row["loss_mae"] + 1e-12
        and abs(a["mean"] - b["mean"]) <= row["norm_mae"] + 1e-12
        and abs(a["mean_capped"] - b["mean_capped"]) <= row["capped_mae"] + 1e-12
        and abs(x["mean_loss"] - y["mean_loss"]) <= row["update_mae"] + 1e-12
    )


def validate(rows):
    require(type(rows) is list and len(rows) == 6)
    arms = [arm for _, arm in clip._controls()]
    timing = clip.timing()
    arms.extend(timing[key] for key in clip.ROLES)
    require([arm["job"] for arm in arms] == [9552, 9627, 9888, 9889])
    for row, (a, b) in zip(rows, combinations(arms, 2), strict=True):
        _compare(row, a, b)
    receipt = clip.check(card.read(card.ROOT / (power.STEM + "-clip.json")))
    for field, ref in zip(
        FIELDS,
        (
            "clip_disagreements",
            "mean_abs_rank_preclip_delta",
            "mean_abs_rank_capped_delta",
            "mean_abs_rank_loss_delta",
            "mean_abs_mean_loss_delta",
        ),
        strict=True,
    ):
        card.close(rows[-1][field], receipt[ref])
    return rows


def report(rows):
    output = [
        "# How much do repeated two-node controls differ?",
        "",
        "Three control jobs and indexed job 9889 shared the standard optimizer, "
        "background delivery, parent 8433, training seed 42, 3,200 draws, "
        "200 learning rates and 16 final replay states. Only "
        f"[9888 → 9889]({clip.STEM}.json) used the same devices across arms. "
        "Earlier controls [9552](stack16-delivery-768.json) and "
        "[9627](stack16-optimizer-768.json) ran on other hosts.",
        "",
        "| Jobs | First norm change | First loss change | Clip disagreements | "
        "Norm | Capped norm | Rank loss | Update loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda r: r["right"]):
        output.append(
            f"| {r['left']} → {r['right']} | {r['first_norm'] or 'None'} | "
            f"{r['first_loss'] or 'None'} | {r['clip_disagreements']} | "
            f"{r['norm_mae']:.6f} | "
            f"{r['capped_mae']:.6f} | {r['loss_mae']:.6f} | {r['update_mae']:.6f} |"
        )
    output.extend(
        [
            "",
            "First change means a difference in any logged rank scalar, with warmup "
            "from update 201. The final four columns are mean absolute gaps. "
            "Capping uses 10 on each rank. Update loss averages ranks first.",
            "",
            "These comparisons reuse controls. They describe observed variation on one "
            "training seed and cannot establish equivalence. "
            f"[Matched clipping breakdown]({power.STEM}-clip.md).",
        ]
    )
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "report"):
        flags.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit())
        return
    rows = validate(json.load(sys.stdin, object_pairs_hook=unique))
    require(digest(rows) == PIN)
    print(report(rows) if args.report else json.dumps(rows, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
