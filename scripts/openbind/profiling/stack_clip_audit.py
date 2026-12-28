"""Check the largest preclip changes with fixed sample order at 768 tokens.

Emit one verified reader per pair. Keep scalar comparisons and only the
positions where one of the runs crosses the clipping threshold. Never join
different training seeds on step and rank.
"""

import argparse
import hashlib
import inspect
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean

from scripts.openbind.profiling import stack_receiver_variation as variation
from scripts.openbind.profiling.hopper_checks import require, unique

ROOT = variation.ROOT
N, CAP = variation.N, variation.CAP
FILES = {
    9588: (
        "stack-loop-adds-768",
        "78fb0fd2ab69d8c7e43edb44430f2397ce208ae8c16a6fe6718f9ceb4416fdab",
    ),
    9625: (
        "stack-softmax-768",
        "e7ba55713e7f993e22fc370dee4c37b4bb71b2c8f1f3517680eeaca478cd2c75",
    ),
    9669: (
        "stack-seed43-adds-768",
        "bf9a13593792b49579a7bf95f82183dc2b66f12be56a42cf8c09e38f8bc76c43",
    ),
    9705: (
        "stack-seed43-softmax-768",
        "bbc1d6d4575428432197d26e5637fe99c745ad5b30fc558deb5fb0f227c4d935",
    ),
}
CONTROLS = "9b04150e0ad5a78c9c204373fd957e7eaf6a2f3400875610799a88c412ec2ffc"


def digest(data):
    s = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


def load(root, stem):
    path = root / (stem + ".json")
    require(path.is_file() and path.resolve() == path)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def reference(root, first):
    ref = load(root, FILES[first][0] + "-pair")
    soft = first in (9625, 9705)
    seed = first in (9669, 9705)
    require(
        ref.get("train_seed", 42) == (43 if seed else 42)
        and ref["reference_job"] == (first if seed else 9310)
        and ref["smoke_job"] == (9608 if soft else 9513)
        and ref["receiver_loop"] is True
        and ref["original"]["job"] == first
        and ref["fused"]["job"] == first + 1
        and ref["world_size"] == 8
        and ref["updates"] == 200
        and ref["comparison"]["matched_samples"] == N
        and ref["comparison"]["matched_replay_ranks"] == 8
    )
    if seed:
        require(ref["parent_job"] == 9662 and ref["audit_job"] == 9635)
    return ref


def collect(ref, a, b):
    left, right = ref["original"], ref["fused"]
    x, l, _, c = a
    y, r, _, d = b
    pos = sorted(c | d)
    return dict(
        timing_sha256=digest(ref),
        distance=variation._pair(left, right, a, b),
        events=[[201 + i // 8, i % 8, x[i], y[i], l[i], r[i]] for i in pos],
    )


def stream(first, pin, name, file_sha):
    from importlib import import_module

    root = Path.cwd()
    local = root / "candidate/src/scripts/openbind/profiling"
    source = local / (name + ".py")
    if (
        source.resolve() != source
        or hashlib.sha256(source.read_bytes()).hexdigest() != file_sha
    ):
        raise ValueError("Unexpected timing helper")
    reader = import_module("scripts.openbind.profiling." + name)
    if Path(reader.__file__) != source:
        raise ValueError("Wrong checkout")
    from scripts.openbind.profiling import compare_runs as runs
    from scripts.openbind.profiling import receiver_pair

    ref = reader.extract(root, first, first + 1)
    if digest(ref) != pin:
        raise ValueError("Unexpected timing report")
    draws = []
    hashes = []
    for i, role in enumerate(("original", "fused")):
        folder = runs.attempt(root, "candidate", "candidate-adds-" + role)
        path = runs.run_path(folder)
        if path != root / "candidate/runs" / f"compare-turbo-768-{first + i}":
            raise ValueError("Wrong attempt")
        data = runs.load_run(path)
        if any(ref[role][k] != v for k, v in receiver_pair.tails(data).items()):
            raise ValueError("Changed gradient or loss summary")
        draws.append(variation._draws(data))
        group = data[0]["input_hashes"]
        if len(group) != 5 or not all(group.values()):
            raise ValueError("Missing schedule")
        hashes.append(digest(group))
    if hashes[0] != hashes[1]:
        raise ValueError("Mismatched draws")
    result = collect(ref, *draws)
    result["schedule_sha256"] = hashes[0]
    print(json.dumps(result, allow_nan=False))


def emit(root, first):
    ref = reference(root, first)
    name = "stack_seed_pair" if first >= 9669 else "stack_adds_pair"
    script = """import hashlib,json,math,sys
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from scripts.openbind.summarize import require
from scripts.openbind.profiling import stack_placement
power=SimpleNamespace(stack=stack_placement)
STEPS=list(range(201,401))
N,CAP=1600,10
"""
    for f in (
        variation._draws,
        variation._gaps,
        variation._delta,
        variation._pair,
        digest,
    ):
        script += inspect.getsource(f) + "\n"
    script += "variation=SimpleNamespace(_pair=_pair,_draws=_draws)\n"
    script += inspect.getsource(collect) + inspect.getsource(stream)
    script += f"""
try:
    stream({first}, {digest(ref)!r}, {name!r}, {FILES[first][1]!r})
except Exception as e:
    tb=e.__traceback__
    while tb.tb_next:
        tb=tb.tb_next
    sys.exit(f"Check failed in {{tb.tb_frame.f_code.co_name}} at {{tb.tb_lineno}}")
"""
    compile(script, "clipping", "exec")
    return script


def close(a, b):
    require(math.isclose(a, b, rel_tol=2e-10, abs_tol=1e-12))


def validate(data, ref):
    require(
        type(data) is dict
        and data.keys() == {"timing_sha256", "schedule_sha256", "distance", "events"}
        and data["timing_sha256"] == digest(ref)
        and re.fullmatch("[0-9a-f]{64}", data["schedule_sha256"])
    )
    p = data["distance"]
    events = data["events"]
    left, right = ref["original"], ref["fused"]
    expect = variation._delta(left, right)
    counts = {"both_clipped", "clip_disagreements", "shared_unclipped", "left", "right"}
    require(
        type(p) is dict and p.keys() == counts | set(variation.DISTS) | expect.keys()
    )
    require(
        all(type(p[k]) is int and p[k] >= 0 for k in counts)
        and p["left"] == left["job"]
        and p["right"] == right["job"]
        and type(events) is list
        and 0 <= len(events) < N
    )
    require(all(type(t) in (int, float) and math.isfinite(t) for t in p.values()))
    for k, v in expect.items():
        close(p[k], v)
    for k in variation.DISTS:
        require(p[k] >= 0)
        if k in ref["comparison"]:
            close(p[k], ref["comparison"][k])
    pos = []
    for row in events:
        require(type(row) is list and len(row) == 6)
        s, r, a, b, l, m = row
        require(
            type(s) is type(r) is int
            and 201 <= s <= 400
            and 0 <= r < 8
            and all(type(x) in (int, float) and math.isfinite(x) for x in row)
            and min(a, b) >= 0
            and max(a, b) > CAP
        )
        pos.append((s, r))
    require(pos == sorted(set(pos)))
    both = sum(min(row[2:4]) > CAP for row in events)
    shared = N - len(events)
    require(
        both == p["both_clipped"]
        and len(events) - both == p["clip_disagreements"]
        and p["shared_unclipped"] == shared
    )
    for j, run in enumerate((left, right), 2):
        v = run["preclip"]
        excess = [row[j] - CAP for row in events if row[j] > CAP]
        require(
            v["count"] == N
            and v["threshold"] == CAP
            and len(excess) == v["above_threshold"]
        )
        if excess:
            close(v["maximum"], max(excess) + CAP)
        else:
            require(v["maximum"] <= CAP)
        close(
            fmean(excess) * len(excess) / N if excess else 0,
            v["mean"] - v["mean_capped"],
        )
    for k, inside, kind in [
        ("preclip", "norm", lambda a, b, l, m: abs(a - b)),
        ("capped", "norm", lambda a, b, l, m: abs(min(a, CAP) - min(b, CAP))),
        ("loss", "loss", lambda a, b, l, m: abs(l - m)),
    ]:
        vals = [kind(*r[2:]) for r in events]
        total = p[f"mean_abs_rank_{k}_delta"] * N
        other = p[f"mean_abs_unclipped_{inside}_delta"] * shared
        close(total, other + math.fsum(vals))
        require(p[f"max_abs_rank_{k}_delta"] >= max([total / N, *vals]) - 1e-12)
    return data


def peak(data):
    p = data["distance"]
    if not data["events"]:
        return None
    s, r, x, y, a, b = max(data["events"], key=lambda v: max(v[2:4]))
    delta = y - x
    return dict(
        step=s,
        rank=r,
        control=x,
        trial=y,
        loss_delta=b - a,
        raw_fraction=delta / (p["mean_preclip_delta"] * N)
        if p["mean_preclip_delta"]
        else None,
        mean_without=(p["mean_preclip_delta"] * N - delta) / (N - 1),
        capped_without=(p["mean_capped_norm_delta"] * N - min(CAP, y) + min(CAP, x))
        / (N - 1),
    )


def positions(data, slot):
    return {tuple(t[:2]) for t in data["events"] if t[slot] > CAP}


def unclipped(data):
    p = data["distance"]
    total = p["mean_preclip_delta"] * N
    outside = math.fsum(r[3] - r[2] for r in data["events"])
    return (total - outside) / p["shared_unclipped"]


def report(root=ROOT):
    controls = load(root, "stack-variation-768-loop-adds")
    require(digest(controls) == CONTROLS)
    jobs = controls["controls"]["batched"]
    pairs = [p for p in controls["pairs"] if p["left"] in jobs and p["right"] in jobs]
    require(len(pairs) == 3)
    rows, peaks, repeated = [], [], []
    schedules, loaded = {}, {}
    for first, (stem, _) in FILES.items():
        if first == 9705:
            path = root / (stem + "-clips.json")
            if not (path.exists() or path.is_symlink()):
                continue
        ref = reference(root, first)
        data = validate(load(root, stem + "-clips"), ref)
        loaded[first] = data
        seed = ref.get("train_seed", 42)
        schedule = data["schedule_sha256"]
        require(schedules.setdefault(seed, schedule) == schedule)
        p = data["distance"]
        if first == 9588:
            require(p == controls["pairs"][-1])
        trial = "Softmax" if first in (9625, 9705) else "Additions"
        label = f"{first} → {first + 1}"
        a, b = positions(data, 2), positions(data, 3)
        rows.append(
            f"| {seed} | {trial} | [{label}]({stem}-clips.json) | "
            f"{len(a)} → {len(b)} | "
            f"{len(a & b)} | {p['shared_unclipped']} | {unclipped(data):+.5f} | "
            f"{p['mean_abs_unclipped_norm_delta']:.5f} | "
            f"{p['mean_abs_unclipped_loss_delta']:.6f} |"
        )
        event = peak(data)
        if event is not None:
            peaks.append(
                f"| {label} | {event['step']} / {event['rank']} | "
                f"{event['control']:.2f} → {event['trial']:.2f} | "
                f"{p['mean_preclip_delta']:+.5f} → {event['mean_without']:+.5f} | "
                f"{p['mean_capped_norm_delta']:+.5f} → "
                f"{event['capped_without']:+.5f} | "
                f"{event['loss_delta']:+.5f} |"
            )
    require(len(set(schedules.values())) == len(schedules) == 2)
    for add, soft in [(9588, 9625), (9669, 9705)]:
        if soft in loaded:
            a, b = positions(loaded[add], 3), positions(loaded[soft], 2)
            repeated.append(
                f"Jobs {add + 1} and {soft} clipped {len(a)} and {len(b)} draws "
                f"with {len(a & b)} positions in common."
            )

    def span(key):
        vals = [p[key] for p in pairs]
        return f"{min(vals):.6f}–{max(vals):.6f}"

    return "\n".join(
        [
            "# Clipping on eight H100s at 768 tokens",
            "",
            "Each comparison matches 200 updates × 8 ranks, including warmup. "
            "A draw clips above 10. Ordered additions and the incremental softmax "
            "share the batched optimizer. The last three columns use only draws "
            "at or below 10 in both arms. Signed changes are trial minus control.",
            "",
            "| Seed | Change | Jobs | Clips | Both clipped | Neither | Mean Δ norm | "
            "Mean absolute norm gap | Mean absolute loss gap |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Three [seed-42 controls](stack-variation-768-loop-adds.json) "
            f"gave {span('mean_abs_unclipped_norm_delta')} in absolute norm gap "
            f"and {span('mean_abs_unclipped_loss_delta')} for loss. They share runs "
            "and include different placements. They give context only.",
            "",
            "The ordered-addition trial and the softmax control repeat the same "
            "configuration on the same draw schedule within a seed. "
            + " ".join(repeated),
            "",
            "## Sensitivity to the largest preclip norm in either arm",
            "",
            "Both mean columns compare all draws with the other 1,599. "
            "The last column gives the loss change on the omitted draw alone.",
            "",
            "| Jobs | Update / rank | Norm at peak | Mean Δ norm | "
            "Mean Δ capped norm | Δ loss at peak |",
            "|---|---|---:|---:|---:|---:|",
            *peaks,
            "",
            "Omitting the extreme draw is a sensitivity check. The training runs "
            "include every draw. Capping each scalar norm at 10 cannot recover "
            "gradient direction or the optimizer update. Keep the two seeds separate.",
        ]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    for action in ("emit", "check"):
        group.add_argument("--" + action, type=int, choices=FILES)
    group.add_argument("--report", action="store_true")
    opts = cli.parse_args()
    if opts.report:
        print(report())
    elif opts.emit:
        print(emit(ROOT, opts.emit))
    else:
        obj = json.load(sys.stdin, object_pairs_hook=unique)
        print(
            json.dumps(
                validate(obj, reference(ROOT, opts.check)), indent=2, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
