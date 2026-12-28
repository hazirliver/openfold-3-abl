"""Isolate final indexing inside the 44-update 768-token receiver clock.

The only runtime changes in the disposable checkout are a label and a nested
timer on the existing call. Rehearse locally with worker-N before --check
and --submit. Pipe --emit to PYTHONPATH=candidate/src python3 -BS - JOB
from the campaign, then verify its anonymous output with --validate JOB.
"""

import argparse
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

CLOCK = "be67bed4290ff6b1a9f62b6341955b0ef4b8d4bb933cbb1f5d9d7f7077beb54d"
TRACE = "7c9e98be9e819504f3ae0a2c34021474307dcbb2bca1d7deabb14073f7634027"
HELPERS = "dc2bdc7dceac3d22b7c4c30b887ff7c8d9227bad9e105c64dc7960f077757fd5"
LAUNCH = "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f"
METRICS = ("seconds", "activity_pct", "watts", "direct_w", "samples", "full_and_90pct")


def stage(root):
    folder = tpf_slot60.checkout(root)
    for name in ("aux_queue_clock.py", "phase_energy.py"):
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    replace(
        folder / "phase_clock.py",
        CLOCK,
        [
            (
                '("aux_embedding", "post_rollout")',
                '("aux_embedding", "post_rollout", "index_call")',
                1,
            ),
        ],
    )
    anchor = (
        '    all_atom, "safe_multi_chain_permutation_alignment", "post_rollout"'
        "\n                )"
    )
    extra = """
                from openfold3.core.utils import permutation_alignment as index_ops

                instrument(index_ops, "get_final_atom_permutation_index", "index_call")\
"""
    replace(folder / "trace_rank.py", TRACE, [(anchor, anchor + extra, 1)])
    return folder


def command(folder, node):
    require(re.fullmatch("worker-([0-9]|10)", node))
    return [
        sys.executable,
        "-BS",
        str(folder / "rerun.py"),
        "--candidate-phases",
        "--threaded-receive",
        "--aux-queue",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--crop",
        "768",
        "--node",
        node,
    ]


def rehearsal(folder, node):
    args = command(folder, node)
    dry = subprocess.check_output(args, cwd=folder.parents[2], text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    rerun.validate_phase_probe(plan)
    require(
        plan["jobs"] == [["candidate", "candidate-phases", "markers"]]
        and plan["launcher_sha256"] == LAUNCH
        and plan["manifests"]["candidate/core"] == rerun.PHASE_CORE
        and plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["manifests"]["baseline/helpers"] == HELPERS
        and plan["receiver_sha256"] == rerun.RECEIVER_SHA256
        and plan["aux_queue_sha256"] == rerun.AUX_QUEUE_SHA256
        and plan["stop"] == 244
    )
    return dry


def extract(root, job, collect):
    """Run the ordinary source, chunk, prefix, monitor and IPC checks first."""
    from scripts.openbind.profiling import aux_queue_clock as aux
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import phase_energy as energy
    from scripts.openbind.profiling import rerun

    tools = root / "candidate/src/scripts/openbind/profiling"
    plan = graph.read(root / "plan.json")
    require(
        plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["manifests"]["baseline/helpers"] == HELPERS
        and plan["launcher_sha256"] == LAUNCH
        and plan["aux_queue_sha256"] == rerun.sha(tools / "aux_queue_clock.py")
        and all(
            Path(m.__file__).resolve().parent == tools
            for m in (aux, graph, energy, rerun, aux.clock)
        )
    )
    proof = energy.extract(root, job)
    require("receiver" in proof)
    folder = root / "observations/candidate-phases"
    records = [graph.read(folder / f"phase-{r:05d}.json") for r in range(8)]
    queue = aux.summarize(records)
    result = collect(records)
    for row, q, sync in zip(
        result["steps"], queue["steps"], proof["sync_windows"], strict=True
    ):
        require(row["step"] == q["step"] == sync["step"])
        for axis in ("host", "stream"):
            require(
                -min(row[axis]["offset_ns"]) / 1e6
                == q[axis]["spread_ms"]
                == sync[axis]["arrival_spread_ms"]
            )
    counts = (
        "job",
        "reference_job",
        "verified_draws",
        "compiled_calls",
        "nodes",
        "per_node",
        "rank_updates",
        "limit_w",
    )
    sensors = {"total": proof["total"], "index_call": proof["phases"]["index_call"]}
    require(sensors["index_call"]["segments"] == 192)
    return dict(
        **{k: proof[k] for k in counts},
        **{k: queue[k] for k in ("max_uncertainty_ms", "max_abs_drift_ms")},
        **{label: {k: series[k] for k in METRICS} for label, series in sensors.items()},
        sensitivity=result,
    )


def emit():
    from scripts.openbind.profiling import index_sensitivity

    script = "\n".join(
        [
            inspect.getsource(index_sensitivity).split('if __name__ == "__main__"')[0],
            "from pathlib import Path",
            f"HELPERS={HELPERS!r}\nLAUNCH={LAUNCH!r}\nMETRICS={METRICS!r}",
            inspect.getsource(require),
            inspect.getsource(extract),
            """try:
    require(len(sys.argv) == 2)
    print(json.dumps(extract(Path.cwd(), int(sys.argv[1]), collect), allow_nan=False))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    sys.exit("Clock failed in %s at %s" % (tb.tb_frame.f_code.co_name, tb.tb_lineno))
""",
        ]
    )
    compile(script, "index_clock", "exec")
    return script


def validate(data, job):
    from scripts.openbind.profiling import index_sensitivity
    from scripts.openbind.profiling.phase_followup import numeric

    shape = dict(
        job=job,
        reference_job=9310,
        verified_draws=352,
        compiled_calls=11264,
        nodes=1,
        per_node=8,
        rank_updates=192,
    )
    extra = {
        "sensitivity",
        "total",
        "index_call",
        "max_abs_drift_ms",
        "max_uncertainty_ms",
        "limit_w",
    }
    require(
        type(job) is int
        and job > 9575
        and type(data) is dict
        and numeric(data)
        and data.keys() == shape.keys() | extra
        and all(type(data[k]) is int and data[k] == v for k, v in shape.items())
        and data["limit_w"] == 700
        and min(data["max_uncertainty_ms"], data["max_abs_drift_ms"]) >= 0
    )
    sensitivity = index_sensitivity.validate(data["sensitivity"])
    for label in ("total", "index_call"):
        row = data[label]
        require(
            type(row) is dict
            and row.keys() == set(METRICS)
            and all(type(row[k]) is int for k in ("samples", "full_and_90pct"))
            and 0 <= row["full_and_90pct"] <= row["samples"]
            and 0 <= row["activity_pct"] <= 100
            and min(row["watts"], row["direct_w"], row["seconds"]) > 0
        )
    require(
        data["index_call"]["seconds"] < data["total"]["seconds"]
        and data["index_call"]["samples"] <= data["total"]["samples"]
    )
    # Integrals use calibrated event boundaries. Elapsed durations above are
    # raw event differences, so each rank can contribute at most its drift.
    event_s = sum(sum(r["stream"]["index_call_ns"]) for r in sensitivity["steps"]) / 1e9
    require(
        abs(data["index_call"]["seconds"] - event_s)
        <= 8 * data["max_abs_drift_ms"] / 1000 + 192 * 2e-9
    )
    return data


def report(data):
    from scripts.openbind.profiling import index_sensitivity

    md = index_sensitivity.report(data["sensitivity"])
    rows = []
    for k, label in (("total", "All timed work"), ("index_call", "Index call")):
        s = data[k]
        rows.append(
            f"| {label} | {s['seconds'] / 192 * 1000:.2f} | "
            f"{s['activity_pct']:.2f}% | {s['direct_w']:.1f} | {s['watts']:.1f} | "
            f"{s['full_and_90pct']}/{s['samples']} |"
        )
    return "\n".join(
        [
            md.rstrip(),
            "",
            "## GPU readings",
            "",
            f"[Job {data['job']}](stack-compile-768-index-clock.json) verified "
            "all 352 draws and "
            "11,264 compiled calls. The 24 timed updates cover 192 rank windows. "
            f"Maximum drift was {data['max_abs_drift_ms']:.2f} ms and calibration "
            f"uncertainty was {data['max_uncertainty_ms']:.2f} ms.",
            "",
            "| Interval | ms per rank update | Active | Gauge W | Counter W "
            "| Full activity at ≥630 W |",
            "|---|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Readings are time weighted within calibrated stream boundaries. "
            "Short intervals can include work sampled outside them. "
            "The last column counts simultaneous readings on individual GPUs. "
            "The index call is included in the total.",
        ]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    for name in ("check", "submit", "emit"):
        action.add_argument("--" + name, action="store_true")
    for name in ("validate", "report"):
        action.add_argument("--" + name, type=int)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if args.emit or args.validate is not None or args.report is not None:
        if args.node:
            cli.error("Offline extraction does not require a node")
        if args.emit:
            print(emit())
            return
        job = args.validate if args.validate is not None else args.report
        data = validate(json.load(sys.stdin, object_pairs_hook=unique), job)
        print(
            report(data) if args.report else json.dumps(data, indent=2, allow_nan=False)
        )
        return
    if not args.node:
        cli.error("Expected worker-N")
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        dry = rehearsal(folder, args.node)
        if args.check or args.submit:
            subprocess.run(
                [*command(folder, args.node), "--submit" if args.submit else "--check"],
                cwd=folder.parents[2],
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
