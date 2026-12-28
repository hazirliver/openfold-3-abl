"""Offline sensitivity of the first gradient reduction to size-dependent work."""

import argparse
import json
import math
from pathlib import Path
from statistics import correlation, fmean, median
from typing import NamedTuple

if __package__:
    from scripts.openbind.profiling import hopper_checks, hopper_windows
    from scripts.openbind.profiling import hopper_interval as markers
    from scripts.openbind.profiling.hopper_flops import SCHEDULES
else:
    import hopper_checks
    import hopper_interval as markers
    import hopper_windows
    from hopper_flops import SCHEDULES


ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling"
STEPS = range(221, 330)
SIZE = 4401
ANCHORS = (SIZE, 14388)
PROFILES = hopper_windows.CASES
PREFIX = hopper_windows.STEPS
RETAINED = (*range(232, 239), 242)  # export.py retains only these arrivals.
RANKS = range(8)


def check(ok):
    if not ok:
        raise ValueError("Inconsistent shape, timing or replay records")


def join(dims, control, report):
    """S06 is rank-major. The marker timeline is step-major."""
    (tokens, cycles, _), _, _ = markers.unpack(report)
    schedule = list(map(int, SCHEDULES[42][20:]))
    valid = control["valid"]
    check(
        control["backend"] == "cueq"
        and control["crop"] == 384
        and control["recycles"] == schedule
        and cycles == [x + 1 for x in schedule]
        and len(valid) == 180
        and sum(valid) == tokens
    )
    shapes = dims["S06"]
    for key, steps in (("S06", STEPS), ("S01", range(221, 245))):
        check(len(dims[key]) == len(RANKS))
        for rank, records in enumerate(dims[key]):
            check(set(records) == set(map(str, steps)))
            check(all(v == shapes[rank][s] for s, v in records.items()))
    windows = []
    for i, step in enumerate(STEPS):
        rows = report["timeline"][str(step)]["ranks"]
        batch = [rank[str(step)] for rank in shapes]
        check(sum(d["counts"]["token_mask"] for d in batch) == valid[i])
        sizes = []
        for row, d in zip(rows, batch, strict=True):
            (n,) = d["dims"]["atom_mask"]
            check(type(n) is int and n > 0 and d["counts"]["atom_mask"] == n)
            sizes.append(n)
            start, finish = map(markers.number, row["worker"]["create_all_features"])
            a, b = map(markers.number, row["worker"]["collate"])
            request, take = map(markers.number, row["wait"])
            loss, end = map(markers.number, row["loss"])
            back, stop = map(markers.number, row["backward"])
            check(start <= finish <= a <= b <= take and 0 <= request <= take)
            check(take <= loss < end <= back < stop <= row["arrival"])
        windows.append((rows, sizes))
    return windows


def replay(record):
    head, *rows, result = record["records"]
    check(
        record["experiment"] == "loss-reuse"
        and head["atoms"] == SIZE
        and head["chunk"] == 2
        and head["samples"] == 32
        and all(r["exact"] is True and r["rng_equal"] is True for r in rows)
    )
    runs = [r["wall_ms"] for r in rows if r["warmup"] is False]
    check(len(runs) == result["pairs"] == 6)
    stock = median(r["stock2"] for r in runs)
    saving = median(r["stock2"] - r["reuse2"] for r in runs)
    check(
        0 < saving < stock and math.isclose(stock, result["median_wall_ms"]["stock2"])
    )
    check(math.isclose(saving, result["median_saved_ms"]))
    return stock, saving


class Compiler(NamedTuple):
    atoms: int
    stock: float
    compiled: float
    saving: float
    vs_reuse: float
    first: float
    stock_peak: float
    compiled_peak: float

    @property
    def normalized(self):
        return self.saving * (SIZE / self.atoms) ** 2

    @property
    def cold_ms(self):
        return self.first - self.compiled

    def payback(self, advance):
        return math.ceil(max(0, self.cold_ms) / advance) if advance > 0 else "—"


def compiler(record, atoms):
    check(record["experiment"] == "loss-compile" and record["atoms"] == atoms)
    rows = record["records"]
    hopper_checks.loss_compile(rows, atoms)
    result = rows[-1]
    # The verifier permits a correctly documented numerical failure. A
    # failed probe cannot supply a performance anchor for this comparison.
    check(result["within_tolerance"] is True and result["median_vs_stock_ms"] > 0)
    wall = result["median_wall_ms"]
    peak = result["median_extra_peak_mib"]
    return Compiler(
        atoms,
        wall["stock2"],
        wall["compiled2"],
        result["median_vs_stock_ms"],
        result["median_vs_reuse_ms"],
        rows[1]["wall_ms"]["compiled2"],
        peak["stock2"],
        peak["compiled2"],
    )


def profile(code, shapes, panel, timeline, complete=None):
    """Require exact agreement on all eight originally published windows."""
    crop = PROFILES[code]
    check(
        panel["mode"] == "nsys"
        and panel["backend"] == "cueq"
        and panel["crop"] == crop
        and panel["rank"] == 0
        and (panel["first"], panel["last"], panel["stop"]) == (232, 238, 244)
        and panel["recycles"] == list(map(int, SCHEDULES[42][20:44]))
        and len(panel["valid"]) == len(PREFIX)
        and len(shapes) == len(RANKS)
        and all(set(rank) == set(map(str, PREFIX)) for rank in shapes)
        and set(timeline) == set(map(str, RETAINED))
    )
    original = {s: hopper_windows.project(row) for s, row in timeline.items()}
    if complete is not None:
        check(isinstance(complete, dict) and set(complete) == set(map(str, PREFIX)))
        check(all(complete[s] == row for s, row in original.items()))
        check(all(hopper_windows.project(row) == row for row in complete.values()))
    arrivals = original if complete is None else complete
    windows, sizes = {}, {}
    for i, step in enumerate(PREFIX):
        batch = [rank[str(step)] for rank in shapes]
        sizes[step] = []
        for draw in batch:
            dims, counts = draw["dims"], draw["counts"]
            n, valid = counts["atom_mask"], counts["token_mask"]
            check(
                type(n) is int
                and n > 0
                and dims["atom_mask"] == [n]
                and type(valid) is int
                and 0 < valid <= crop
                and dims["msa"] == dims["msa_mask"]
                and dims["msa"][1] == dims["template_restype"][1] == crop
            )
            sizes[step].append(n)
        check(sum(d["counts"]["token_mask"] for d in batch) == panel["valid"][i])
        if str(step) not in arrivals:
            continue
        entry = arrivals[str(step)]
        rows = entry["ranks"]
        for row, d in zip(rows, batch, strict=True):
            check(
                type(row["rank"]) is int
                and row["sample"] == d["counts"]
                and type(row["cycles"]) is int
                and row["cycles"] == panel["recycles"][i] + 1
                and type(row["arrival"]) in (int, float)
            )
            end = 0.0
            for pair in (row["loss"], row["backward"], *row["reduce"]):
                a, b = map(markers.number, pair)
                check(end <= a < b <= markers.number(row["end"]))
                end = b
        times = [r["arrival"] for r in rows]
        check(type(entry["late"]) is int)
        check(abs(max(times) - min(times) - markers.number(entry["skew"])) <= 0.002)
        windows[step] = (rows, sizes[step])
    return windows, sizes


def prefix_bounds(windows, sizes, saving):
    """Bound max(a) - max(a - d) by min(d) and max(d) for unknown arrivals."""
    observed = len(windows) * raw(windows.values(), saving)[1]
    missing = [s for step, s in sizes.items() if step not in windows]
    return tuple(
        (observed + sum(saving * (bound(s) / SIZE) ** 2 for s in missing)) / len(sizes)
        for bound in (min, max)
    )


def raw(windows, saving):
    fixed, switched, changed = [], [], 0
    for rows, sizes in windows:
        times = [r["arrival"] for r in rows]
        delta = [saving * (n / SIZE) ** 2 for n in sizes]
        new = [a - b for a, b in zip(times, delta, strict=True)]
        last = max(RANKS, key=times.__getitem__)
        fixed.append(delta[last])
        switched.append(times[last] - max(new))
        changed += last != max(RANKS, key=new.__getitem__)
    return fmean(fixed), fmean(switched), changed


def queued(windows, saving, depth):
    """hopper_queue.simulate for a shorter prefix and a different saving per rank."""
    check(depth in (8, 12) and math.isfinite(saving) and saving >= 0)
    origin = shift = 0.0
    previous, takes = [], []
    for i, (rows, sizes) in enumerate(windows):
        ready, requests, arrivals = [], [], []
        for rank, row in enumerate(rows):
            worker = row["worker"]
            start = origin + worker["create_all_features"][0]
            finish = origin + worker["collate"][1]
            advance = 0.0
            if i:
                last, earlier = previous[rank]
                old, new = last, last - earlier
                if i >= 8:
                    old = max(last, takes[i - 8][rank][0])
                if i >= depth:
                    take, gain = takes[i - depth][rank]
                    new = max(new, take - gain)
                check(old <= start + 250)
                advance = min(max(0, start), max(0, old - new))
            ready.append((finish, advance))
            request, take = (origin + t for t in row["wait"])
            gain = max(request, finish) - max(request - shift, finish - advance)
            requests.append((take, gain))
            arrivals.append(row["arrival"] - gain - saving * (sizes[rank] / SIZE) ** 2)
        previous = ready
        takes.append(requests)
        shift = max(r["arrival"] for r in rows) - max(arrivals)
        origin += min(r["end"] for r in rows)
    check(0 <= shift < origin)
    return shift / len(windows)


def measurements(compilers):
    lines = [
        "# First gradient reduction and size-dependent work",
        "",
        "## Measured synthetic H100 timings",
        "",
        "N is the atom-mask length. Each probe ran forward and backward for "
        "32 samples in chunks of two. "
        "The warm times are medians over six orders after two warmups. Savings "
        "use the median of paired differences. The compiled arm includes eager "
        "reuse, so its saving against stock already includes the reuse benefit.",
        "",
        "| N | Stock ms | Compiled ms | Saved vs stock ms | Saved vs reuse ms "
        "| First compiled s | Cold excess s | Payback updates |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in compilers:
        lines.append(
            f"| {c.atoms:,} | {c.stock:.2f} | {c.compiled:.2f} | {c.saving:.2f} | "
            f"{c.vs_reuse:.2f} | {c.first / 1000:.2f} | {c.cold_ms / 1000:.2f} | "
            f"{c.payback(c.saving)} |"
        )
    lines.extend(
        [
            "",
            "Cold excess is the first compiled call minus its warm median. This "
            "includes setup and first-use overhead. Payback divides that one-time "
            "cost by the paired saving at constant N and rounds up. Both probes "
            "used one dynamic graph and met the 1e−5 numerical checks. The compiled "
            "results differ slightly from stock.",
            "",
            "| N | Stock extra peak MiB | Compiled extra peak MiB | Difference MiB |",
            "|---:|---:|---:|---:|",
        ]
    )
    for c in compilers:
        lines.append(
            f"| {c.atoms:,} | {c.stock_peak:,.1f} | {c.compiled_peak:,.1f} | "
            f"{c.stock_peak - c.compiled_peak:,.1f} |"
        )
    lines.extend(
        [
            "",
            "These medians measure the increase in allocated memory above each "
            "isolated call’s starting allocation. Full training peak also depends "
            "on live activations, concurrent work and which phase sets the peak.",
        ]
    )
    return lines


def profiler_table(panels, compilers):
    complete = len(panels["S01"][0]) == len(PREFIX)
    steps = PREFIX if complete else RETAINED
    check(all(set(windows) == set(steps) for windows, _ in panels.values()))
    lines = [
        "",
        "## Earlier cuEq profiler runs",
        "",
        "S01, S04 and S05 each have 192 shapes across updates 221–244. "
        "Per-update valid-token sums and recycle schedules match the run summaries. "
        "The original timelines retain only updates 232–238 and 242. "
        + (
            "The complete re-export reproduces all eight windows exactly. All "
            "192 rank records per crop match their loader counts and cycles."
            if complete
            else "All 64 rank records per crop match loader counts and cycles."
        ),
        "",
        "Nsight targeted rank 0 and may change which rank arrives last. "
        "S01’s original postcheck failed after capture while resolving a relative "
        "audit path. A later recheck passed all 352 observed crops. Use S01 "
        "as timing evidence only.",
        "",
        "| Run | Crop | N across 192 draws | N in original eight | Rank 0 last |",
        "|---|---:|---:|---:|---:|",
    ]
    for code, (observed, sizes) in panels.items():
        full = [n for batch in sizes.values() for n in batch]
        kept = [n for step in RETAINED for n in sizes[step]]
        traced = sum(
            max(rows, key=lambda r: r["arrival"])["rank"] == 0
            for rows, _ in observed.values()
        )
        lines.append(
            f"| {code} | {PROFILES[code]} | {min(full):,}–{max(full):,} | "
            f"{min(kept):,}–{max(kept):,} | {traced}/{len(observed)} |"
        )
    lines.extend(
        [
            "",
            "Projected mean advance in ms per update, with waits held fixed. Each "
            "row scales a paired saving at its reference N by the squared size ratio. "
            "Payback assumes one cold start and repeated exposure at the "
            "24-update mean after recomputing the last rank.",
            "",
            (
                "| Run | Reference N | New last, original 8 | Fixed last, 24 | "
                "New last, 24 | Changed | Without 244 | 244 alone | Payback updates |"
                if complete
                else "| Run | Reference N | Original last | New last | Changed | "
                "New last without 242 | 24-update bounds | Payback updates |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if complete else ""),
        ]
    )
    peak_shares = []
    for code, (observed, sizes) in panels.items():
        for c in compilers:
            gain = c.normalized
            fixed, switched, changes = raw(observed.values(), gain)
            if complete:
                earlier = raw([observed[s] for s in RETAINED], gain)[1]
                omitted = raw([observed[s] for s in PREFIX if s != 244], gain)[1]
                isolated = raw([observed[244]], gain)[1]
                if code == "S05":
                    peak_shares.append(isolated / (len(observed) * switched))
                lines.append(
                    f"| {code} | {c.atoms:,} | {earlier:.2f} | {fixed:.2f} | "
                    f"{switched:.2f} | {changes}/24 | {omitted:.2f} | "
                    f"{isolated:.2f} | {c.payback(switched)} |"
                )
                continue
            reduced = raw([v for s, v in observed.items() if s != 242], gain)[1]
            low, high = prefix_bounds(observed, sizes, gain)
            lines.append(
                f"| {code} | {c.atoms:,} | {fixed:.2f} | {switched:.2f} | "
                f"{changes}/8 | {reduced:.2f} | {low:.2f}–{high:.2f} | "
                f"{c.payback(high)}–{c.payback(low)} |"
            )
    peak, step = max((max(batch), s) for s, batch in panels["S05"][1].items())
    importance = (
        f"At 768 tokens, update 244 alone contributes {min(peak_shares):.1%}–"
        f"{max(peak_shares):.1%} of the projected advance over all 24 updates. "
        if complete
        else ""
    )
    lines.extend(
        [
            "",
            (
                "The last two timing columns recompute the latest arrival without "
                "update 244 and for that update alone. The original eight omit "
                if complete
                else "The bounds combine eight recomputed advances with the minimum or "
                "maximum rank saving on each of 16 updates missing arrivals, including "
            )
            + f"the 768-token maximum N of {peak:,} at update {step}. "
            + importance
            + "Both N² calibrations extrapolate below 4,401 "
            "and omit fixed costs, overlap and possible recompiles. The old "
            "cuEq traces cannot establish gains on current graph-loop or hybrid runs.",
        ]
    )
    return lines


def render(windows, stock, saving, targets, compilers, panels):
    draws = [
        (r, n) for rows, sizes in windows for r, n in zip(rows, sizes, strict=True)
    ]
    last = [
        sizes[max(RANKS, key=lambda j: rows[j]["arrival"])] for rows, sizes in windows
    ]
    squares = [n * n for _, n in draws]

    def corr(phase):
        return correlation(squares, [r[phase][1] - r[phase][0] for r, _ in draws])

    lines = [
        *measurements(compilers),
        "",
        "## Depth-8 bounded reader at 384 tokens",
        "",
        f"Updates 221–329 cover {len(draws)} rank updates across eight GPUs. "
        f"Atom-mask length N averaged {fmean(n for _, n in draws):,.1f} overall and "
        f"{fmean(last):,.1f} on the last rank entering the first gradient reduction. "
        f"Pearson r with N² was {corr('loss'):.3f} for host loss time and "
        f"{corr('backward'):.3f} for backward time. Both can include earlier work.",
        "",
        "S06 shapes and depth-8 bounded-reader markers are joined by update and rank. "
        "A1 confirms the per-update valid-token totals for these shapes. S01 agrees "
        "on all 192 overlapping shapes. The markers match A1’s timed token total and "
        "seed-42 recycle schedule. Per-draw identity is assumed across captures.",
        "",
        f"The earlier reuse replay measured stock at {stock:.2f} ms at N = 4,401. "
        "Its six paired savings and the hypothetical target times use this baseline. "
        "Each compiler row uses its own paired stock control. Normalize to N = "
        "4,401, then scale each saving by (N / 4,401)² before the reduction.",
        "",
        "| Scenario | Saving at 4,401 (ms) | Original last (ms) | New last (ms) | "
        "Last rank changed | Depth 8 (ms) | Depth 12 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    queue_only = queued(windows, 0, 12)
    scenarios = [("Reuse replay", saving)]
    scenarios.extend((f"Compiler at {c.atoms:,}", c.normalized) for c in compilers)
    for target in targets:
        check(0 < target < stock)
        scenarios.append((f"Assume {target:g} ms", stock - target))
    for label, gain in scenarios:
        fixed, switched, changes = raw(windows, gain)
        lines.append(
            f"| {label} | {gain:.2f} | {fixed:.2f} | {switched:.2f} | "
            f"{changes}/{len(windows)} | {queued(windows, gain, 8):.2f} | "
            f"{queued(windows, gain, 12) - queue_only:.2f} |"
        )
    lines.extend(
        [
            "",
            "These are projected mean advances per update. Original last holds the "
            "observed rank fixed. New last recomputes the maximum across all ranks "
            "with independent updates. Depth columns propagate earlier requests and "
            "queue refills across updates and subtract the matching zero-saving case. "
            "The model fixes worker service, freezes pre-window work and assumes all "
            "shapes use the same loss path. The markers predate graph-loop. Actual "
            "overlap, memory pressure and throughput require a clean paired test.",
        ]
    )
    lines.append("")
    for c in compilers:
        d8 = c.payback(queued(windows, c.normalized, 8))
        d12 = c.payback(queued(windows, c.normalized, 12) - queue_only)
        lines.append(
            f"- With the N = {c.atoms:,} calibration, recovering one cold start "
            f"would take roughly {d8} updates at depth 8 or {d12} at depth 12."
        )
    lines.extend(profiler_table(panels, compilers))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--target-ms", type=float, nargs="+", default=[120, 90, 60])
    args = parser.parse_args()
    exports = args.root / "h100-20261223/exports"
    latest = args.root / "hopper-20261225"

    def read(path):
        return json.loads(path.read_bytes())

    dims = read(exports / "dims.json")
    windows = join(
        dims,
        read(exports / "first/A1.json"),
        read(latest / "msa-readinto-ipc.json"),
    )
    compilers = [compiler(read(latest / f"loss-compile-{n}.json"), n) for n in ANCHORS]
    path = latest / "arrival-windows.json"
    complete = None
    if path.exists():
        complete = read(path)
        check(
            isinstance(complete, dict)
            and complete.keys() == PROFILES.keys()
            and all(isinstance(v, dict) for v in complete.values())
        )
    panels = {
        code: profile(
            code,
            dims[code],
            read(exports / f"panel/{code}.json"),
            read(exports / f"panel/{code}-timeline.json"),
            complete[code] if complete is not None else None,
        )
        for code in PROFILES
    }
    print(
        render(
            windows,
            *replay(read(latest / "loss-reuse-4401.json")),
            args.target_ms,
            compilers,
            panels,
        )
    )


if __name__ == "__main__":
    main()
