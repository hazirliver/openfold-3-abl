"""Estimate forward product costs from the five archived cuEq rank-zero steps.

Run python -m scripts.openbind.profiling.shape_census [--check-native-384].
The stacks give summed device time, without input shapes or launch counts.
Infer shapes from the enclosing module, source order and recurring symbols.
Include no-grad cycles and checkpoint replay once. Exclude gradient kernels,
templates, confidence, fused gates, attention cores and unattributable adds.
These timings cannot establish exposed wall time or current TPF performance.
"""

import argparse
import json
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median

from scripts.openbind.profiling.hopper_flops import SCHEDULES

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling"
EXPORTS = ROOT / "h100-20261223/exports"
RAW = ROOT / "observability-20261225/1x8/raw/native-rank-0.sqlite"
STEPS = range(233, 238)
CROPS = {"S01": 384, "S05": 768}
BLOCKS = {"msa_module": 4, "pairformer_stack": 48}
NARROW = {
    384: "nvjet_tst_128x160_64x5_1x2_h_bz_TNT",
    768: "nvjet_tst_128x256_64x4_1x2_h_bz_coopA_TNN",
}
EXPAND = "nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT"


def require(ok):
    if not ok:
        raise ValueError("Inconsistent shape census evidence")


def mapping(n):
    # Attention._prep_qkv and _wrap_up have five bias-free linear maps.
    # SwiGLUTransition has two expansions and one contraction. The contraction
    # shares the narrow kernel with attention but has a different input width.
    # N01/N02 ordinal 4 and T02 support the batched multiplication attribution.
    att = [(NARROW[n], f"mm_{n}_128_128", 5)]
    return {
        "tri_att_start": att,
        "tri_att_end": att,
        "pair_transition": [
            (EXPAND, f"mm_{n}_128_512", 2),
            (NARROW[n], f"mm_{n}_512_128", 1),
        ],
        "tri_mul_out": [("nvjet_tst_192x192_64x4_2x1_v_bz_coopB_TNN", f"bmm_{n}", 1)],
        "tri_mul_in": [("nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN", f"bmm_{n}", 1)],
    }


def step_work(n, step, window, gpu):
    """Validate both the enclosing calls and the phase coverage of each leaf."""
    host = window["host"]
    passes = host["pairformer_stack"]["calls"]
    require(type(passes) is int and passes == 1 + int(SCHEDULES[42][step - 201]))
    require(gpu["wall"] == round(window["wall_ms"] * 1e6))
    expected, scopes = {}, set()
    for group, blocks in BLOCKS.items():
        require(host[group]["calls"] == passes)
        for site, leaves in mapping(n).items():
            tag = f"{group}.blocks.*.pair_stack.{site}"
            scopes.add(tag)
            require(host[tag]["calls"] == blocks * (passes + 1))
            inner = ["_cueq_triangle_mult"] if site.startswith("tri_mul") else []
            for phase in ("grad", "recompute", "no_grad"):
                if phase == "no_grad" and passes == 1:
                    continue
                parents = [] if phase == "recompute" else ["run_trunk", group]
                for symbol, shape, _ in leaves:
                    expected[phase, *parents, tag, *inner, "Kernel", symbol] = shape

    total, work = 0, Counter()
    for stack, ns in gpu["stacks"]:
        require(type(ns) is int and ns > 0)
        total += ns
        if stack[-1].startswith("nvjet_") and scopes.intersection(stack):
            require(tuple(stack) in expected)
            work[expected.pop(tuple(stack))] += ns
    require(not expected and total == round(window["gpu_work_ms"] * 1e6))
    return passes, work


def census(case, trace, profile):
    n = CROPS[case]
    windows = trace["windows"]
    require(
        trace["rank"] == 0 and trace["requested_steps"] == [STEPS.start, STEPS.stop - 1]
    )
    require(profile.keys() == windows.keys() == set(map(str, STEPS)))
    factors = Counter()
    for leaves in mapping(n).values():
        for _, shape, count in leaves:
            factors[shape] += count
    results = [step_work(n, s, windows[str(s)], profile[str(s)]) for s in STEPS]
    rows = {}
    for shape, factor in factors.items():
        counts = [(p + 1) * sum(BLOCKS.values()) * factor for p, _ in results]
        totals = [work[shape] for _, work in results]
        means = [t / c / 1000 for t, c in zip(totals, counts, strict=True)]
        rows[shape] = dict(
            products_per_block=factor,
            estimated_products=sum(counts),
            observed_scoped_us=sum(totals) / 1000,
            observed_scoped_ms_per_update=sum(totals) / (len(results) * 1e6),
            estimated_us_per_product=sum(totals) / sum(counts) / 1000,
            step_mean_us_range=[min(means), max(means)],
        )
    return dict(
        crop=n,
        observed_forward_passes=[p for p, _ in results],
        inferred_replays=len(results),
        shapes=rows,
        unassigned=[f"add_{n}"],
    )


def native_check(path=RAW):
    """Independently check the ambiguous projection order on native 384."""
    sql = """SELECT e.start,e.end,e.globalTid,coalesce(e.text,s.value)
             FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId=s.id
             WHERE coalesce(e.text,s.value)
             GLOB 'u23[3-7]/r0/*pair_stack.pair_transition'"""
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        spans = sorted(
            (a, b, tid, tag.split("/")[-1].split(".")[0])
            for a, b, tid, tag in db.execute(sql)
            if tag.split("/")[-1].split(".")[0] in BLOCKS
        )
        passes = sum(2 + int(SCHEDULES[42][s - 201]) for s in STEPS)
        require(
            Counter(row[3] for row in spans)
            == {g: passes * n for g, n in BLOCKS.items()}
        )
        require(
            all(
                a < b and (i == 0 or spans[i - 1][1] <= a)
                for i, (a, b, _, _) in enumerate(spans)
            )
        )
        starts = [row[0] for row in spans]
        links = {}
        for t, tid, cid in db.execute(
            "SELECT start,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
        ):
            i = bisect_right(starts, t) - 1
            if i >= 0 and t < spans[i][1] and tid == spans[i][2]:
                require(cid not in links)
                links[cid] = i
        calls = defaultdict(list)
        for cid, t, ns, symbol in db.execute(
            """SELECT k.correlationId,k.start,k.end-k.start,s.value
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
               WHERE s.value GLOB 'nvjet_*'"""
        ):
            if cid in links:
                require(ns > 0)
                calls[links[cid]].append((t, symbol, ns))
    times = [[], [], []]
    for i in range(len(spans)):
        rows = sorted(calls[i])
        require([symbol for _, symbol, _ in rows] == [EXPAND, EXPAND, NARROW[384]])
        for values, (_, _, ns) in zip(times, rows, strict=True):
            values.append(ns)
    return dict(
        transition_scopes=len(spans),
        order_verified=True,
        median_projection_us=[median(v) / 1000 for v in times],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-native-384", action="store_true")
    args = parser.parse_args()
    result = dict(
        scope="archived_cueq_forward_including_replay",
        steps=list(STEPS),
        blocks=BLOCKS,
        attribution="inferred_from_scopes_and_symbols",
        profiles={
            case: census(
                case,
                json.loads((EXPORTS / f"{case}.json").read_text()),
                json.loads((EXPORTS / f"gpu/{case}.json").read_text()),
            )
            for case in CROPS
        },
    )
    if args.check_native_384:
        result["native_384"] = native_check()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
