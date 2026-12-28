"""Measure repeated atom conditioning in archived 384 and 768 sampler windows."""

import argparse
import inspect
import json
import sys

from scripts.openbind.profiling import sampler_landmarks as landmarks
from scripts.openbind.profiling import stack_sampler_queue as queue
from scripts.openbind.profiling import stack_sampler_sync as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_patterns import fingerprint

SMALL = "7ee3758098cfff1de704353e44df9d2b0887233a521f5f456cbee521bf463a26"
LARGE = "f7beb9799ffcecf32a4c2a8aca346f3a5714264b8bc98435fbbb905a7c581713"
ROOT = base.evidence.audit.ROOT


def emit():
    """Run the same source checks as the 9359 wait report before extracting."""
    code = base.emit()
    anchor = "row = capture_reads(db, expected)"
    reader, separator, _ = inspect.getsource(landmarks).partition(
        'if __name__ == "__main__":'
    )
    require(separator and code.count(anchor) == 1)
    code = code.replace(
        anchor,
        anchor
        + f"""
            check(fingerprint(row) == {base.PIN!r})
            tid, parts, _, _, _ = sk.markers(db, sk.capture(db))
            ns = {{"__name__": "landmarks"}}
            exec(compile({reader!r}, "<sampler_landmarks>", "exec"), ns)
            windows = [p for p in parts if p[3] == PHASE]
            row = ns["extract"](db, windows, tid)""",
    )
    compile(code, "sampler_atom_cost", "exec")
    return code


def small_names():
    for nodes in (1, 2):
        for arm in ("native", "candidate"):
            for rank in range(0, nodes * 8, 8):
                name = f"{nodes}x8/raw/{arm}-rank-{rank}.sqlite"
                yield name, nodes, "compiled" if arm == "candidate" else arm, rank


def collect(rows):
    require(fingerprint(rows) == LARGE)
    traces = ROOT.parent / "observability-20261225"
    data = {}
    for name, *_ in small_names():
        path = traces / name
        require(path.resolve(strict=True) == path)
        data[name] = landmarks.read(path, 232, 238)
    return validate(dict(archive=data, job9359=rows))


def validate(data):
    require(
        type(data) is dict
        and data.keys() == {"archive", "job9359"}
        and fingerprint(data["archive"]) == SMALL
        and fingerprint(data["job9359"]) == LARGE
    )
    rows = data["job9359"]
    waits = queue.reference()["updates"]
    phase = base.evidence.side("stack-compile-768-kernels")["phases"][base.PHASE]
    require(
        sum(r["sampler_kernels"] for r in rows) == phase["kernels"]
        and [(r["sampler_host_ns"], r["step"]) for r in rows]
        == [(w["host_ns"], w["step"]) for w in waits]
    )
    for window in [*data["archive"].values(), rows]:
        for update in window:
            require(len(update["denoise"]) == 20)
            for call in update["denoise"]:
                require(
                    all(type(v) is int and v > 0 for v in call.values())
                    and call["static_host_ns"] + call["dynamic_host_ns"]
                    <= call["reps_host_ns"]
                    <= update["sampler_host_ns"]
                )
    return data


def costs(rows):
    hits = [call for row in rows for call in row["denoise"][1:]]
    require(len(hits) == len(rows) * 19)

    def mean(key):
        return sum(hit[key] for hit in hits) / len(rows)

    static = mean("static_gpu_ns")
    norms = mean("encoder_norm_gpu_ns") + mean("decoder_norm_gpu_ns")
    return dict(
        kernels=mean("static_kernels"),
        host=mean("static_host_ns") / 1e6,
        gpu=static / 1e6,
        norms=norms / 1e6,
        total=(static + norms) / 1e6,
    )


def report(data):
    validate(data)
    rows = data["job9359"]
    large = costs(rows)
    phase = base.evidence.side("stack-compile-768-kernels")["phases"][base.PHASE]
    fraction = 100 * large["total"] * len(rows) / phase["work_ms"]
    lines = [
        "# Repeated work in the atom encoder",
        "",
        f"On rank zero at 768 tokens, **{large['total']:.2f} ms** per update "
        f"({fraction:.1f}% of GPU work issued by the sampler) fell in the "
        "candidate regions after their first use. This is a trace estimate. "
        "The time saved in a training update remains unknown.",
        "",
        "## Measured spans at inferred boundaries",
        "",
        "Milliseconds per profiled update. The first of 20 calls stays in the "
        "model. The changing coordinate projection and its addition stay in all "
        "20 calls. Columns cover only the other work for the 19 potential hits. "
        "The launch count and host time exclude both normalizations. The last "
        "column sums GPU kernel durations only.",
        "",
        "| Workload | Rank | Updates | Encoder launches | Host span | "
        "Encoder GPU | Two norms GPU | Total GPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def add(name, rank, window):
        c = costs(window)
        lines.append(
            f"| {name} | {rank} | {len(window)} | {c['kernels']:,.1f} | "
            f"{c['host']:.2f} | {c['gpu']:.2f} | {c['norms']:.2f} | {c['total']:.2f} |"
        )

    for path, nodes, arm, rank in small_names():
        add(f"384 · {nodes}×8 {arm}", rank, data["archive"][path])
    add("768 · 1×8 · 9359", 0, rows)
    for row in rows:
        add(f"768 · update {row['step']}", 0, [row])
    lines += [
        "",
        "## Attribution and limits",
        "",
        "The [reader](../../../../scripts/openbind/profiling/sampler_landmarks.py) "
        "checks one ordered launch stream, 20 reference charge operations, "
        "projection and residual patterns, then two normalizations with the same "
        "padded atom grid. Update 236 used two launches for each of its three "
        "projections. The two normalizations have separate weights. Check their "
        "outputs independently.",
        "",
        "These boundaries come from the kernel sequence and "
        "[source](../../../../openfold3/core/model/layers/"
        "sequence_local_atom_attention.py#L456). "
        "Profiler overhead and intervening waits affect host spans. Host and GPU "
        "times overlap. The encoder already includes 19 count-based broadcasts. "
        "Do not add those savings or the [queue estimate](stack-sampler-queue.md) "
        "to this table.",
        "",
        "The 384 traces cover updates 232–238 from the earlier observability "
        "runs. The [9359 trace](stack-compile-768-kernels.md) covers 233–237. "
        "All five host durations match the [wait report](stack-sampler-sync.md). "
        "Changes in shape, ranks and stacks preclude a direct comparison. "
        "Check byte equality, RNG, peak memory and actual end-to-end timing.",
    ]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    for name in ("emit", "collect", "report"):
        action.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit())
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.collect:
        print(json.dumps(collect(data), allow_nan=False, sort_keys=True))
    else:
        print(report(data))


if __name__ == "__main__":
    main()
