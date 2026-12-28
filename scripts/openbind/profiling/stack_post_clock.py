"""Post-rollout sensitivity for the 24 timed updates of job 9575.

Pipe --emit into PYTHONPATH=candidate/src python3 -BS - in the archived
campaign. Feed the anonymous result to --check or --report locally. Arrays
follow local rank order. Arrival offsets are zero on the latest rank and
negative on earlier ranks, independently for each clock and update.
"""

import hashlib
import inspect
import json
import sys
from pathlib import Path
from statistics import mean

from scripts.openbind.profiling.hopper_checks import require, unique

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
ARCHIVE = ROOT / "stack-compile-768-aux-clock.json"
PROOF = "b4d0a8b7466a36886e4b8571cbbe53946e9061d76a6cb8ffbbdc8aadeec77109"
RELEASE = "74af4e98d20c84ce2f6ab5859cc3a77de6240574188267f992f1e439a508edc9"
READER = "80ce8d318ff82a0605bc37659a3125f9bd32d1bb7fecb71afd17e0a60b09894e"
AXES = ("host", "stream")


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def collect(records, proof, aux):
    """Check the private rank files against the original staged extraction."""
    require(digest(proof) == PROOF)
    summary = aux.summarize(records)
    require(digest(summary) == digest({k: proof[k] for k in summary}))
    ranks = []
    for record in records:
        spans = record["spans"]
        post = [r for r in spans if r["label"] == "post_rollout"]
        sync = [r for r in spans if r["label"] == "_sync_and_average_grads"]
        ranks.append(
            [
                (
                    s["host_ns"][0],
                    aux.clock.host_ns(record, s["cuda_ms"][0]),
                    p["cuda_ms"][1] - p["cuda_ms"][0],
                )
                for p, s in zip(post, sync, strict=True)
            ]
        )

    def offsets(times):
        latest = max(times)
        return [t - latest for t in times]

    rows = []
    for step, group in zip(range(221, 245), zip(*ranks, strict=True), strict=True):
        host, stream, events = zip(*group, strict=True)
        rows.append(
            dict(
                step=step,
                host_offset_ns=offsets(host),
                stream_offset_ns=offsets(stream),
                post_event_ms=list(events),
            )
        )
    data = dict(job=9575, clock_sha256=PROOF, steps=rows)
    return dict(**data, receipt_sha256=digest(data))


def extract(root):
    tools = root / "candidate/src/scripts/openbind/profiling"
    source = tools / "aux_queue_clock.py"
    require(source.resolve(strict=True) == source)
    require(hashlib.sha256(source.read_bytes()).hexdigest() == READER)
    from scripts.openbind.profiling import aux_queue_clock as aux
    from scripts.openbind.profiling import graph_depth

    require(Path(aux.__file__).resolve() == source)
    require(Path(aux.clock.__file__).resolve() == tools / "phase_clock.py")
    proof = aux.extract(root, 9575)
    folder = root / "observations/candidate-phases"
    records = [graph_depth.read(folder / f"phase-{r:05d}.json") for r in range(8)]
    receipt = collect(records, proof, aux)
    require(receipt["receipt_sha256"] == RELEASE)
    return receipt


def emit():
    return "\n".join(
        [
            "import hashlib, json, sys\nfrom pathlib import Path",
            f"PROOF={PROOF!r}\nREADER={READER!r}\nRELEASE={RELEASE!r}",
            *(inspect.getsource(fn) for fn in (require, digest, collect, extract)),
            """try:
    require(len(sys.argv) == 1)
    print(json.dumps(extract(Path.cwd()), allow_nan=False))
except Exception:
    sys.exit("Post-rollout clock verification failed")""",
        ]
    )


def reference():
    require(ARCHIVE.resolve(strict=True) == ARCHIVE)
    old = json.loads(ARCHIVE.read_bytes(), object_pairs_hook=unique)
    require(digest(old) == PROOF)
    return old


def arrival(offsets, caps):
    require(type(offsets) is list and len(offsets) == 8)
    require(all(type(v) is int for v in offsets) and max(offsets) == 0)
    first, last = offsets.index(min(offsets)), offsets.index(0)
    costs = [c - t for c, t in zip(caps, offsets, strict=True)]
    return dict(
        first_rank=first,
        last_rank=last,
        shifted_last_rank=costs.index(min(costs)),
        spread_ms=-min(offsets) / 1e6,
        first_cap_ms=caps[first] / 1e6,
        last_cap_ms=caps[last] / 1e6,
        reselected_ms=min(costs) / 1e6,
        pre_post_reselected_ms=min(costs) / 1e6,
    )


def validate(data, old):
    """Rebuild the old queue caps and arrival statistics from relative ns."""
    require(
        digest(old) == PROOF
        and data.keys() == {"job", "clock_sha256", "steps", "receipt_sha256"}
    )
    require(
        type(data["job"]) is int
        and data["job"] == 9575
        and data["clock_sha256"] == PROOF
    )
    require(
        digest({k: v for k, v in data.items() if k != "receipt_sha256"})
        == data["receipt_sha256"]
    )
    require(type(data["steps"]) is list)
    arrivals = {k: [] for k in AXES}
    for step, row, prior in zip(
        range(221, 245), data["steps"], old["steps"], strict=True
    ):
        require(
            row.keys()
            == {"step", "host_offset_ns", "stream_offset_ns", "post_event_ms"}
        )
        require(type(row["step"]) is int and row["step"] == prior["step"] == step)
        spans = row["post_event_ms"]
        require(type(spans) is list and len(spans) == 8)
        require(all(type(v) is float and v > 0 for v in spans))
        caps = [
            min(q, p)
            for q, p in zip(prior["queued_ms"], prior["post_host_ms"], strict=True)
        ]
        # For 9575 the pre-post bound never tightened the queue cap.
        require(caps == prior["cap_ms"] == prior["pre_post_cap_ms"])
        ns = [round(v * 1e6) for v in caps]
        require([v / 1e6 for v in ns] == caps)
        for axis in AXES:
            point = arrival(row[axis + "_offset_ns"], ns)
            require(point == prior[axis])
            arrivals[axis].append(point)
    for key, value in old["means"].items():
        require(value == mean(v for row in old["steps"] for v in row[key]))
    for axis, points in arrivals.items():
        fields = [k for k in points[0] if k.endswith("_ms")]
        totals = {k: mean(p[k] for p in points) for k in fields}
        totals.update(
            changed_last=sum(p["last_rank"] != p["shifted_last_rank"] for p in points),
            at_least_150ms=sum(p["reselected_ms"] >= 150 for p in points),
        )
        require(old[axis] == totals)
    # The old receipt binds the extremes and shifted arrivals, but cannot
    # identify every intermediate rank or any post-rollout event duration.
    require(data["receipt_sha256"] == RELEASE)
    return data


def sensitivity(rows, old, axis, percent):
    fixed, shifted = [], []
    changed = 0
    for row, prior in zip(rows, old["steps"], strict=True):
        offsets = row[axis + "_offset_ns"]
        spans = prior["post_host_ms"] if axis == "host" else row["post_event_ms"]
        last = offsets.index(0)
        gains = [
            p * percent / 100 - t / 1e6 for p, t in zip(spans, offsets, strict=True)
        ]
        fixed.append(gains[last])
        shifted.append(min(gains))
        changed += gains.index(min(gains)) != last
    return mean(fixed), mean(shifted), changed


def report(data, old):
    rows = validate(data, old)["steps"]
    event = mean(x for row in rows for x in row["post_event_ms"])
    lines = [
        "# Post-rollout sensitivity at 768 tokens",
        "",
        "Job 9575 · updates 221–244 · eight ranks on one host. "
        f"Mean post-rollout span per rank was {old['means']['post_host_ms']:.2f} ms "
        f"on the host and {event:.2f} ms between current-stream events.",
        "",
        "Each scenario shortens the corresponding interval on every rank and "
        "holds all other costs fixed. The table shows mean advance in gradient "
        "sync arrival per update, first on the original latest rank and then "
        "after selecting the latest rank again on each update.",
        "",
        "| Clock | Reduction | Fixed rank ms | Reselected ms | Rank changes |",
        "|---|---:|---:|---:|---:|",
    ]
    for pct in (20, 40, 60, 100):
        for axis in AXES:
            fixed, gain, changes = sensitivity(rows, old, axis, pct)
            lines.append(
                f"| {axis} | {pct}% | {fixed:.2f} | {gain:.2f} | {changes}/24 |"
            )
    lines.extend(
        [
            "",
            "The two clocks describe the same work. Do not add the columns or clocks. "
            "Event intervals may include idle time and waits for host submissions. "
            "Clock calibration and close arrivals can affect which rank is latest. "
            "These scenarios cannot establish a training speedup.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--emit"]:
            print(emit())
        else:
            require(sys.argv[1:] in (["--check"], ["--report"]))
            obj = json.load(sys.stdin, object_pairs_hook=unique)
            ref = reference()
            if sys.argv[1] == "--report":
                print(report(obj, ref))
            else:
                print(json.dumps(validate(obj, ref), indent=2, allow_nan=False))
    except (ArithmeticError, AttributeError, KeyError, OSError, TypeError, ValueError):
        sys.exit("Invalid post-rollout clock evidence")
