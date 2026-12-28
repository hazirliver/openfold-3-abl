"""Join projection launch counts and timings to the verified SM90a wheel.

Use --emit locally and run the result with python3 -BS - window.sqlite 9359
in the original trace campaign. Check the numeric JSON on stdin with --check.
"""

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_backward_tail as tail
from scripts.openbind.profiling import stack_trimul_sass as sass
from scripts.openbind.profiling.stack_backward_tail import check, fingerprint, sk

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
SYMBOLS = sass.SYMBOLS
NAMES = {
    "input": "4d498aae7f20099c",
    "output": "43ebf00558dfedb7",
    "gate": "11f9cd125fd2505f",
    "fold": "6305ab02601d9d07",
}


def read(stem):
    path = ROOT / (stem + ".json")
    check(path.resolve() == path)
    return json.loads(path.read_bytes(), object_pairs_hook=tail.unique)


def emit(ref):
    check(fingerprint(ref) == tail.PIN)
    source = tail.emit(ref)
    call = "data = backward_tail(db, 9359, expected)"
    check(source.count(call) == 1)
    core, sep, last = source.rpartition("\n")
    check(sep and last == f"stream({tail.PIN!r})")
    body = Path(__file__).read_text().partition("\n# Standalone reader\n")[2]
    reader, sep, _ = body.partition("\n# Local verification\n")
    check(sep and reader)
    return "\n".join(
        (
            core.replace(call, "data = measure(db,expected)"),
            f"NAMES={NAMES!r}\nSYMBOLS={sass.SYMBOLS!r}",
            reader,
            last,
        )
    )


# Standalone reader
def identify(db):
    query = """SELECT d.value,m.value,k.n FROM
        (SELECT demangledName,mangledName,count(*) n
         FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY 1,2) k
        JOIN StringIds d ON d.id=k.demangledName
        LEFT JOIN StringIds m ON m.id=k.mangledName"""
    names = {v: k for k, v in NAMES.items()}
    bindings = {}
    for d, m, n in db.execute(query):
        if not re.search(r"tri(?:angle)?_?mul", d.lower()):
            continue
        key = hashlib.sha256(d.encode()).hexdigest()[:16]
        role = names[key]
        check(
            role not in bindings
            and m
            and n == (3120 if role in ("input", "output") else 840)
        )
        sha = hashlib.sha256(m.encode()).hexdigest()
        check(sha == SYMBOLS[role])
        bindings[role] = dict(trace=key, symbol_sha256=sha, calls=n)
    check(bindings.keys() == NAMES.keys())
    return bindings


def measure(db, expected):
    bindings = identify(db)
    role = {v: k for k, v in NAMES.items()}
    active = {}
    groups = defaultdict(Counter)
    inputs = {}

    class Trace(sk.Timeline):
        def record(self, a, b, key, other, family, sha, geometry, size):
            super().record(a, b, key, other, family, sha, geometry, size)
            if key and family == "triangle_multiplication":
                check(sha in role and a < b <= self.stop)
                _, _, step, phase = key
                pair = step, phase
                kind = role[sha]
                if kind == "input":
                    check(pair not in inputs and geometry[:2] in ((4, 66), (2, 132)))
                    width = 128 if geometry[0] == 4 else 64
                    inputs[pair] = width
                elif kind == "output":
                    width = inputs.pop(pair)
                elif kind == "gate":
                    width = {4: 128, 2: 64}[geometry[0]]
                else:
                    width = {320: 128, 80: 64}[geometry[0]]
                stats = groups[step, phase, kind, width, tuple(geometry)]
                stats["calls"] += 1
                stats["work_ns"] += b - a
                active[self.serial] = stats

        def segment(self, end):
            if self.t < end and len(self.active) == 1:
                stats = active.get(self.active[0][1])
                if stats is not None:
                    stats["solo_ns"] += end - self.t
            super().segment(end)

    with patch.object(sk, "Timeline", Trace):
        ref = sk.extract(db, 9359)
    check(fingerprint(ref) == expected and not inputs)
    rows = [
        dict(step=s, phase=p, role=k, width=w, geometry=list(g), **v)
        for (s, p, k, w, g), v in sorted(groups.items())
    ]
    return dict(job=9359, rank=0, kernels_sha256=expected, bindings=bindings, rows=rows)


# Local verification
def validate(obj, ref):
    pin = fingerprint(ref)
    check(pin == tail.PIN)
    check(obj.keys() == {"job", "rank", "kernels_sha256", "bindings", "rows"})
    check(obj["job"] == 9359 and type(obj["rank"]) is int and obj["rank"] == 0)
    check(
        obj["kernels_sha256"] == pin
        and obj["bindings"]
        == {
            k: dict(
                trace=v,
                symbol_sha256=sass.SYMBOLS[k],
                calls=3120 if k in ("input", "output") else 840,
            )
            for k, v in NAMES.items()
        }
    )
    expected = {}
    totals = defaultdict(Counter)
    for step, n in sk.CYCLES.items():
        for phase, width, calls in (
            ("template", 64, 16 * n),
            ("pairformer_stack", 128, 96 * n),
            ("msa_module", 128, 8 * n),
            ("backward", 64, 16),
            ("backward", 128, 104),
        ):
            for role in NAMES if phase == "backward" else ("input", "output"):
                expected[step, phase, role, width] = calls
    for row in obj["rows"]:
        check(
            row.keys()
            == {
                "step",
                "phase",
                "role",
                "width",
                "geometry",
                "solo_ns",
                "work_ns",
                "calls",
            }
        )
        step, phase, role, width = (row[k] for k in ("step", "phase", "role", "width"))
        check(
            all(
                type(row[k]) is int
                for k in ("step", "width", "calls", "work_ns", "solo_ns")
            )
        )
        key = step, phase, role, width
        check(key in expected and row["calls"] == expected.pop(key))
        check(0 < row["solo_ns"] <= row["work_ns"])
        grid = [4, 66] if width == 128 else [2, 132]
        if role == "output":
            grid = [264, 1]
        if role == "fold":
            grid = [320 if width == 128 else 80, 1]
        check(row["geometry"] == [*grid, 1, 256, 1, 1])
        for k in ("calls", "solo_ns", "work_ns"):
            totals[phase][k] += row[k]
    check(not expected)
    for phase, values in totals.items():
        old = ref["phases"][phase]["families"]["triangle_multiplication"]
        check(sk.summarize(values) == old)
    return obj


TRACE = "e6466018d9315f86c520781e7b8406e0949b008bb8f4e83907b72b097f638a89"


def costs(data, ref):
    from scripts.openbind.profiling import tpf_joint_impact as impact

    validate(data, ref)
    check(fingerprint(data) == TRACE)
    schedule = impact.exposure(read(impact.SUMMARY[:-5]), ref)
    check(schedule["updates"] == 180 and schedule["extra_recycles"] == 254)
    result = {}
    for width, sites in ((128, 104), (64, 16)):
        for role in NAMES:
            group = [
                r for r in data["rows"] if r["role"] == role and r["width"] == width
            ]
            calls = sum(r["calls"] for r in group)
            solo = sum(r["solo_ns"] for r in group) / 1e6
            # One normal pass per cycle and one replay for the final cycle.
            repeat = 2 + 254 / 180 if role in ("input", "output") else 1
            count = sites * repeat
            result[width, role] = dict(
                calls=calls,
                solo_ms=solo / 5,
                per_call_us=solo * 1000 / calls,
                per_update=count,
                projected_ms=count * solo / calls,
            )
    return result


def synthetic(data, count):
    from statistics import median

    from scripts.openbind.profiling import tpf_trimul as probe

    payload = data.copy()
    job = payload.pop("job_id")
    check(job == 9707 and payload.pop("experiment") == "tpf-trimul")
    check(
        payload.pop("manifest_sha256")
        == "e0dbbfc8a3b381e01653a3441407431e2b164a0c36c4351d8ec820ed3bbac9bb"
    )
    probe.validate(payload)
    check(data["machine"]["wheel"]["LDGSTS"] == 2)
    m = data["machine"]["wide"]
    samples = data["samples_ms"]
    lines = [
        "",
        "## Detached SM90a measurements on one H100",
        "",
        f"[Job {job}](tpf-trimul-768.json) used synthetic inputs in both orientations. "
        "All three builds matched the output, saved tensors and 11 gradients "
        "bit for bit. Input, contraction and backward used the same code. "
        "The candidate output kernel contains "
        f"{m['HMMA']} HMMA, {m['LDL']} LDL and {m['STL']} STL sites and uses "
        f"{m['registers']} registers and {m['stack']} bytes of stack per thread.",
        "",
        "| 24 balanced rounds | Wheel µs | Rebuilt µs | Wide µs | "
        "Saved vs wheel µs | Wins | Saved vs rebuild µs | Wins |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = ["Output with saves", "Output only", "Full forward", "Forward + backward"]
    for i, label in enumerate(labels):
        values = [1000 * data["median_ms"][k][i] for k in probe.ARMS]
        text = "".join(f" {v:.1f} |" for v in values)
        for k in ("wheel", "stock"):
            p = data["paired"][k]
            text += f" {p['median_saved_us'][i]:+.1f} | {p['wins'][i]} |"
        lines.append(f"| {label} |{text}")
    lines.extend(
        [
            "",
            "Times are median CUDA event spans. Savings are medians of matched "
            "differences. The first event can include host launch delay. The wheel "
            "saves state if any prepared tensor requires gradients. The main "
            "projection multiplies that paired saving by 354.76 calls per update.",
            "",
            "A separate estimate weights full forward by 250.76 calls and forward "
            "plus backward by 104 before taking the median. The last two columns "
            "show this estimate by orientation. Both projections assume unchanged "
            "exposure and exclude integration costs.",
            "",
            "| Control | With saves ms/update | Full ms/update | Incoming | Outgoing |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k in ("wheel", "stock"):
        direct = data["paired"][k]["median_saved_us"][0] * count / 1000
        series = [
            (x[2] - y[2]) * (count - 104) + (x[3] - y[3]) * 104
            for x, y in zip(samples[k], samples["wide"], strict=True)
        ]
        # Six warmups used incoming. The first timed six use outgoing.
        sides = [
            median(s for i, s in enumerate(series) if (i // 6) % 2 == j) for j in (1, 0)
        ]
        lines.append(
            f"| {k} | {direct:+.2f} | {median(series):+.2f} | "
            f"{sides[0]:+.2f} | {sides[1]:+.2f} |"
        )
    lines.extend(
        [
            "",
            "The two estimates cover the same output work. "
            "Only matched training can establish end-to-end throughput.",
        ]
    )
    return lines


def combined(data):
    from scripts.openbind.profiling import tpf_trimul_joint as joint

    payload = data.copy()
    job = payload.pop("job_id")
    check(job == 9708 and payload.pop("experiment") == "tpf-trimul-joint")
    check(
        payload.pop("manifest_sha256")
        == "c1b4a36d617c9068f64bd3b335a218dcd817311fe460b512f953a77cb7298504"
    )
    joint.validate(payload)
    machine = payload["input_machine"]["input"]
    stats = payload["statistics"]
    labels = {
        "wheel": "Installed",
        "stock": "Rebuild",
        "input": "Input alone",
        "wide": "Output alone",
        "joint": "Both",
    }
    lines = [
        "",
        "## Share input normalization across channel groups",
        "",
        f"[Job {job}](tpf-trimul-joint-768.json) used a 512-thread block "
        "per 64 rows and 128 channels with 228,352 dynamic shared bytes. "
        "The input kernel compiled with "
        f"{machine['registers']} registers, {machine['stack']} stack bytes, "
        f"{machine['HMMA']} HMMA, {machine['LDL']} LDL and {machine['STL']} STL "
        "sites. All five arms matched the installed implementation exactly "
        "with and without saving state, including 11 gradients with saves.",
        "",
        "| Arm | Input µs | Full forward µs | Forward + backward µs |",
        "|---|---:|---:|---:|",
    ]
    for arm, label in labels.items():
        durations = stats["median_ms"][arm]
        lines.append(f"| {label} |" + "".join(f" {v * 1000:.1f} |" for v in durations))
    lines.extend(
        [
            "",
            "Forty matched rounds balance arm position and orientation. The estimates "
            "below use the complete forward and backward event spans from this job "
            "with the same schedule weights as above. Wins count rounds where the "
            "combined change improved each event span.",
            "",
            "| Both vs | Forward wins | Forward + backward wins | "
            "Projected ms saved/update | Incoming | Outgoing |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for control, results in stats["joint"].items():
        a, b = results["orientation_ms"]
        _, forward, total = results["wins"]
        lines.append(
            f"| {labels[control]} | {forward}/40 | {total}/40 | "
            f"{results['projected_ms']:+.2f} | {a:+.2f} | {b:+.2f} |"
        )
    verdict = (
        "Eligible for a live parity check."
        if payload["eligible"]
        else "Hold the combined change."
    )
    lines.extend(
        [
            "",
            f"**{verdict}** The combined change needs at least 100 ms projected "
            "against each stock control, positive estimates for both directions, "
            "160 input HMMA sites, at most 128 registers and no input stack traffic. "
            "A synthetic result does not establish a training gain.",
        ]
    )
    return lines


def report():
    ref = read("stack-compile-768-kernels")
    data = read("stack-trimul-768-trace")
    machine = sass.validate(read("stack-trimul-768-sass"))
    for k, row in machine["symbols"].items():
        check(row["symbol_sha256"] == data["bindings"][k]["symbol_sha256"])
    table = costs(data, ref)
    lines = [
        "# Triangle multiplication on H100 at 768 tokens",
        "",
        "Job 9359, rank 0, updates 233–237. The [trace](stack-trimul-768-trace.json) "
        "matches all four [wheel symbols](stack-trimul-768-sass.json) by digest. "
        "Input grid width identifies the following output launch in the same step "
        "and phase. All original counts and exclusive durations reconcile. The "
        "table excludes the separate PyTorch matrix multiplication.",
        "",
        "| Width | Role | Calls in five steps | Solo ms/update | µs/call | "
        "Projected calls/update | Projected ms/update |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for (width, role), r in table.items():
        lines.append(
            f"| {width} | {role} | {r['calls']} | {r['solo_ms']:.2f} | "
            f"{r['per_call_us']:.2f} | {r['per_update']:.2f} | "
            f"{r['projected_ms']:.2f} |"
        )
    w = machine["output_128"]
    out = table[128, "output"]
    both = out["projected_ms"] + table[128, "input"]["projected_ms"]
    limit = 100_000 / out["per_update"]
    cost = sum(r["solo_ms"] for r in table.values())
    lines.extend(
        [
            "",
            f"The trace measures {cost:.2f} ms/update in this family. Projection "
            "uses the 9310 schedule with 254 extra cycles in 180 updates, unchanged "
            "per-call times and one recomputation per update. Only width 128 counts "
            "towards the proposed specialization.",
            "",
            "## Width-128 output projection",
            "",
            f"The compiled path executes {w['HMMA']} BF16 HMMA instructions in the "
            "contraction. The accumulator has 16 local vector stores to clear it, "
            "16 to write the result and 32 local vector loads before gating. "
            f"That gives {w['local_bytes_per_thread']} logical bytes per thread. "
            "Across 256 threads and 4,608 tiles, the total is "
            f"{w['logical_local_bytes_768'] / 2**20:.0f} MiB "
            "per call. "
            "Caches can serve local memory. This count cannot determine DRAM traffic "
            "or time saved.",
            "",
            f"Saving 100 ms per update requires {limit:.1f} µs per wide call. "
            f"Output alone would need {10000 / out['projected_ms']:.1f}% less time, "
            f"or at most {out['per_call_us'] - limit:.1f} µs per call on this trace. "
            f"Input and output together need {10000 / both:.1f}% less time.",
            "",
            "Compare the installed wheel, a stock rebuild and a width-128 rebuild "
            "on synthetic inputs. Preserve the operation order and check exact output "
            "and saved statistics. Recheck the compiled local instructions. A detached "
            "speedup still needs a matched training test.",
        ]
    )
    probe = ROOT / "tpf-trimul-768.json"
    if probe.exists() or probe.is_symlink():
        lines.extend(synthetic(read(probe.stem), out["per_update"]))
    second = ROOT / "tpf-trimul-joint-768.json"
    if second.exists() or second.is_symlink():
        lines.extend(combined(read(second.stem)))
    return "\n".join(lines)


if __name__ == "__main__":
    ref = read("stack-compile-768-kernels")
    if sys.argv[1:] == ["--emit"]:
        print(emit(ref))
    elif sys.argv[1:] == ["--report"]:
        print(report())
    else:
        check(sys.argv[1:] == ["--check"])
        obj = json.load(sys.stdin, object_pairs_hook=tail.unique)
        print(json.dumps(validate(obj, ref), indent=2, allow_nan=False))
