"""Exclusive device time early and late in five backward passes from job 9359.

Run --emit KERNELS.json and stream the result to python3 -BS - window.sqlite
9359. Feed the anonymous output on stdin to --check or --report KERNELS.json.
The reference is stack-compile-768-kernels.json. Only its digest is streamed.
"""

import inspect
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import stack_kernel_report as report
    from scripts.openbind.profiling import stack_kernels as sk
    from scripts.openbind.profiling.stack_patterns import check, fingerprint
    from scripts.openbind.profiling.stack_step_cost import PIN, unique
else:
    import stack_kernel_report as report
    import stack_kernels as sk
    from stack_patterns import check, fingerprint
    from stack_step_cost import PIN, unique


def emit(reference):
    report.validate(reference)
    core, marker, _ = (
        Path(sk.__file__).read_text().partition('if __name__ == "__main__":')
    )
    _, start, body = Path(__file__).read_text().partition("\n# Standalone reader\n")
    check(marker and start)
    return "\n".join(
        (
            core,
            "from unittest.mock import patch\nsk = sys.modules[__name__]",
            inspect.getsource(check),
            inspect.getsource(fingerprint),
            body.partition("\n# Local verification\n")[0],
            f"stream({fingerprint(reference)!r})",
        )
    )


# Standalone reader
MS = 1_000_000
WIDTHS = (250, 500, 1000)


def ns(ms, signed=False):
    check(type(ms) is float and abs(ms) < 10**7 and (signed or ms >= 0))
    n = round(ms * MS)
    check(n / MS == ms)
    return n


def widths(duration):
    check(duration > 2000 * MS)
    side = [250 * MS, 250 * MS, 500 * MS]
    return [*side, duration - 2000 * MS, *reversed(side)]


def partition(step, host, segments, ref):
    """Partition the whole device span once, splitting boundary crossings."""
    first, last = segments[0][0], segments[-1][1]
    start, end = host
    check(start <= first and end - start == ns(ref["host_ms"]))
    spans = widths(last - first)
    solo = [Counter() for _ in spans]
    work, busy, shared = Counter(), Counter(), Counter()
    previous, stop, i, past = first, first + spans[0], 0, 0
    for a, b, label, count in segments:
        check(previous <= a < b <= last)
        previous = b
        past += max(0, b - max(end, a)) * count
        while a < b:
            while a >= stop:
                i += 1
                stop += spans[i]
            length = min(b, stop) - a
            busy[i] += length
            work[i] += length * count
            if label is None:
                shared[i] += length
            else:
                solo[i][label] += length
            a += length
    check(past == ns(ref["past_phase_ms"]))
    return dict(
        step=step,
        host_ms=ref["host_ms"],
        first_after_host_start_ms=(first - start) / MS,
        last_minus_host_end_ms=(last - end) / MS,
        device_span_ms=(last - first) / MS,
        slices=[
            dict(
                span_ms=span / MS,
                busy_ms=busy[i] / MS,
                shared_ms=shared[i] / MS,
                work_ms=work[i] / MS,
                solo_ms={k: n / MS for k, n in sorted(solo[i].items())},
            )
            for i, span in enumerate(spans)
        ],
    )


def validate(data, reference):
    """Check all slice lengths and reconcile exclusive totals to the nanosecond."""
    check(
        data.keys() == {"rank", "job", "reference_sha256", "steps"}
        and type(data["rank"]) is int
        and data["rank"] == 0
        and type(data["job"]) is int
        and data["job"] == reference["job"]
        and data["reference_sha256"] == fingerprint(reference)
        and type(data["steps"]) is list
        and len(data["steps"]) == len(sk.STEPS)
    )
    families = reference["phases"]["backward"]["families"]
    totals = Counter()
    for row, step in zip(data["steps"], reference["steps"], strict=True):
        ref = step["backward"]
        check(
            row.keys()
            == {
                "step",
                "host_ms",
                "first_after_host_start_ms",
                "last_minus_host_end_ms",
                "device_span_ms",
                "slices",
            }
            and type(row["step"]) is int
            and row["step"] == step["step"]
            and type(row["slices"]) is list
        )
        host = ns(row["host_ms"])
        delay = ns(row["first_after_host_start_ms"])
        lag = ns(row["last_minus_host_end_ms"], True)
        span = ns(row["device_span_ms"])
        past = ns(ref["past_phase_ms"])
        check(
            host == ns(ref["host_ms"])
            and span == host + lag - delay
            and (lag > 0) == (past > 0)
            and past <= max(0, lag) * ref["calls"]
        )
        work, solo, busy = 0, 0, 0
        for part, length in zip(row["slices"], widths(span), strict=True):
            check(
                part.keys() == {"span_ms", "work_ms", "busy_ms", "shared_ms", "solo_ms"}
                and ns(part["span_ms"]) == length
                and type(part["solo_ms"]) is dict
                and part["solo_ms"].keys() <= families.keys()
            )
            values = {f: ns(v) for f, v in part["solo_ms"].items()}
            active, shared, issued = (
                ns(part[k]) for k in ("busy_ms", "shared_ms", "work_ms")
            )
            check(
                all(values.values())
                and active <= length
                and active == sum(values.values()) + shared
                and active <= issued <= active + (ref["calls"] - 1) * shared
            )
            totals.update(values)
            work += issued
            busy += active
            solo += sum(values.values())
        check(
            work == ns(ref["work_ms"])
            and solo == ns(ref["solo_ms"])
            and busy <= ns(ref["busy_ms"]) + past
            and work - busy <= ns(ref["overlap_ms"]) + past
        )
    check(all(totals[f] == ns(v["solo_ms"]) for f, v in families.items()))
    return data


def backward_tail(db, job, expected):
    """Observe the existing single sweep without saving IDs or symbol names."""
    segments = defaultdict(list)
    hosts = {}
    owners = {}

    class Trace(sk.Timeline):
        def __init__(self, parts):
            super().__init__(parts)
            self.ends = {s: b for _, b, s, _ in parts}
            self.latest = self.t

        def record(self, a, b, key, other, family, sha, geometry, size):
            super().record(a, b, key, other, family, sha, geometry, size)
            check(self.serial <= 1_500_000)
            if key and key[3] == "backward":
                start, end, step, phase = key
                check(start <= a < b <= self.ends[step])
                hosts[step] = (start, end)
                # Timeline keeps both counter objects alive through finish().
                owner = id(self.steps[step, phase]), id(self.families[phase, family])
                owners[owner] = step, family
                self.latest = max(self.latest, b)

        def segment(self, end):
            # The heap is constant until the next activity endpoint. Include
            # non-backward activity when deciding if this segment runs alone.
            if self.t < end and self.t < self.latest:
                active = []
                for _, _, counters in self.active:
                    if counters:
                        tag = owners.get((id(counters[0]), id(counters[1])))
                        if tag:
                            active.append(tag)
                check(active and end <= self.latest)
                step, family = active[0]
                check(
                    len(segments[step]) < 200_000 and all(s == step for s, _ in active)
                )
                label = family if len(self.active) == 1 else None
                segments[step].append((self.t, end, label, len(active)))
            super().segment(end)

    with patch.object(sk, "Timeline", Trace):
        ref = sk.extract(db, job)
    check(fingerprint(ref) == expected)
    rows = [
        partition(s, hosts[s], segments[s], r["backward"])
        for s, r in zip(sk.STEPS, ref["steps"], strict=True)
    ]
    return validate(dict(rank=0, job=job, reference_sha256=expected, steps=rows), ref)


def stream(expected):
    try:
        check(len(sys.argv) == 3 and sys.argv[2] == "9359")
        path = Path(sys.argv[1])
        check(path.is_file() and not path.is_symlink())
        uri = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            # Limit the existing ordered cursors to two billion SQLite VM ops.
            budget = iter(range(20_000))
            db.set_progress_handler(lambda: int(next(budget, None) is None), 100_000)
            data = backward_tail(db, 9359, expected)
        print(json.dumps(data, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Backward timing verification failed")


# Local verification
def window(row, width, last):
    """Recombine the disjoint slices into one start- or end-aligned window."""
    n = WIDTHS.index(width) + 1
    pieces = row["slices"][-n:] if last else row["slices"][:n]
    solo = Counter()
    for part in pieces:
        solo.update(part["solo_ms"])
    return dict(
        solo=solo,
        kernel_ms=sum(v for k, v in solo.items() if k in report.KERNELS),
        transfer_ms=sum(v for k, v in solo.items() if k in report.TRANSFERS),
        shared_ms=sum(p["shared_ms"] for p in pieces),
        inactive_ms=(width * MS - sum(ns(p["busy_ms"]) for p in pieces)) / MS,
    )


def render(data, reference):
    report.validate(reference)
    steps = validate(data, reference)["steps"]
    lines = [
        "# Backward work near device completion at 768 tokens",
        "",
        f"Rank 0 in job {reference['job']}. "
        "CUDA API entry during the backward host range "
        "assigns each activity. The device interval runs from the first such "
        "GPU activity to the last completion, including copies and fills. "
        "A negative end offset means the device finished before the host range closed.",
        "",
        "| Update | Host ms | Start delay ms | End offset ms | Device span ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in steps:
        lines.append(
            f"| {row['step']} | {row['host_ms']:.3f} | "
            f"{row['first_after_host_start_ms']:.3f} | "
            f"{row['last_minus_host_end_ms']:+.3f} | {row['device_span_ms']:.3f} |"
        )
    lines += [
        "",
        "Each family gets only time running alone on the recorded GPU. "
        "Shared time counts simultaneous activity once. Remaining time has "
        "no recorded backward activity. The nested windows overlap.",
        "",
        "| Update | Window ms | First kernels ms | Final kernels ms | "
        "Final copies and fills ms | Final shared ms | Final remaining ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    windows = {}
    for row in steps:
        windows[row["step"]] = []
        for width in WIDTHS:
            a, b = [window(row, width, last) for last in (False, True)]
            windows[row["step"]].extend((a, b))
            lines.append(
                f"| {row['step']} | {width} | {a['kernel_ms']:.2f} | "
                f"{b['kernel_ms']:.2f} | {b['transfer_ms']:.2f} | "
                f"{b['shared_ms']:.2f} | {b['inactive_ms']:.2f} |"
            )
    header = [
        "",
        "| Family | First 250 | Last 250 | First 500 | Last 500 | "
        "First 1000 | Last 1000 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    families = sorted(
        reference["phases"]["backward"]["families"],
        key=lambda f: (-sum(w[-1]["solo"][f] for w in windows.values()), f),
    )

    def table(rows):
        lines.extend(header)
        columns = list(zip(*rows, strict=True))
        for f in [None, *families]:
            label = "All kernels" if f is None else report.FAMILIES[f]
            cells = [
                fmean(x["kernel_ms"] if f is None else x["solo"][f] for x in col)
                for col in columns
            ]
            lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in cells) + " |")

    lines += ["", "## Mean exclusive milliseconds across five updates"]
    table(windows.values())
    lines += [
        "",
        "<details>",
        "<summary>Exclusive milliseconds by family for each update</summary>",
    ]
    for step, row in windows.items():
        lines += ["", f"### Update {step}"]
        table([row])
    lines += [
        "",
        "</details>",
        "",
        "Symbol families are heuristic. Timing does not show which kernels "
        "can move to another rank, when dependencies become available, or "
        "whether gradients would return before synchronization. No throughput "
        "gain is inferred from these five profiled updates.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        check(len(sys.argv) == 3 and sys.argv[1] in ("--emit", "--check", "--report"))
        ref = json.loads(Path(sys.argv[2]).read_bytes(), object_pairs_hook=unique)
        check(fingerprint(ref) == PIN and ref["job"] == 9359)
        if sys.argv[1] == "--emit":
            print(emit(ref))
        else:
            report.validate(ref)
            payload = json.load(sys.stdin, object_pairs_hook=unique)
            if sys.argv[1] == "--report":
                print(render(payload, ref))
            else:
                print(
                    json.dumps(
                        validate(payload, ref), allow_nan=False, separators=(",", ":")
                    )
                )
    except Exception:
        sys.exit("Invalid backward timing data or reference")
