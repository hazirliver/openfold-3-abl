"""Export a stock/packed-scratch counter replay from its private stage root.

Run python3 -B - results-ID < sr_counters.py. Compare the manifest digest with
the independent dry run. Counts are summed across four launches, percentages
are unweighted launch means. Kernel replay gives no timing evidence.
"""

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean

ARMS = ("stock", "banks")
GPU = "NVIDIA H100 80GB HBM3"
INPUT = "db4f4dd51ee6a700971a9a02d51a229f767140e712bd7c93ff676feb486312b6"
WHEEL = "e0d6a608780f013c15ce1e5fb0bba5ffac5a41c780e78c4377cf763b3346a037"
SOURCES = dict(
    stock="94a621875e72833592e2990635725d01ccf334ca766980f4491ef2f759bf6db9",
    banks="813e89ea402699ea971c3bb81333bc6eb64edb6c5b4d8e738430acb8e998af39",
)
PINNED = dict(
    [
        (
            "hopper_attention.py",
            "387886934502b7164238fca37a08efb13fdc9e664fa37dce06bbe286505eee1b",
        ),
        (
            "tpf_tune_sr.py",
            "2098f873e1070a2fca65f82b22efefe5ec61212c417b1c680b27b72ccd9dc839",
        ),
        (
            "tpf_tune_banks.py",
            "135cc6cd8c49bef0ffc695d720135bed7a32efb0e7ca9c2393f7c5f183ddc4c5",
        ),
        (
            "sr_counters.sh",
            "d9c00f16b26fad69c8f67e3b94249e8338d37469abe2a6c5f46cc3cc21816ba7",
        ),
    ]
)
# Ordered SR leaf geometries from attention-768.json, job 8943 (capture 8138).
KERNEL = "turbopairformer_sr_leaf_kernel"
GEOMETRY = [[12, 4, z, 256, 1, 1] for z in (56, 56, 56, 24)]
SCRATCH = dict(stock=110848, banks=111616)
METRICS = dict(
    load_conflicts="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    store_conflicts="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    load_wavefronts="l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    store_wavefronts="l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    local_loads="smsp__sass_inst_executed_op_local_ld.sum",
    local_stores="smsp__sass_inst_executed_op_local_st.sum",
    hbm_bytes="dram__bytes.sum",
    registers_per_thread="launch__registers_per_thread",
    occupancy_pct="sm__warps_active.avg.pct_of_peak_sustained_active",
    tensor_pct="sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    hbm_pct="dram__throughput.avg.pct_of_peak_sustained_elapsed",
    dynamic_shared_bytes="launch__shared_mem_per_block_dynamic",
)


def require(condition):
    if not condition:
        raise ValueError("Invalid SR counter evidence")


def digest(path):
    require(path.is_file() and not path.is_symlink())
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def manifest(root):
    path = root / "hopper.sha256"
    result = digest(path)
    records = {}
    for line in path.read_text().splitlines():
        sha, sep, name = line.partition("  ")
        require(sep and name not in records)
        require(name == "pyproject.toml" or name.startswith(("openfold3/", "scripts/")))
        source = root / name
        require(source.resolve() == source and digest(source) == sha)
        records[name] = sha
    require(
        {"openfold3/__init__.py", "pyproject.toml", "scripts/openbind/turbo.py"}
        <= records.keys()
    )
    files = {
        name: records["scripts/openbind/profiling/" + name]
        for name in ("hopper.sbatch", *PINNED)
    }
    require(PINNED.items() <= files.items())
    return result, files


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def proof(log, arm):
    records = [
        json.loads(line, object_pairs_hook=unique)
        for line in log.splitlines()
        if line.lstrip().startswith("{")
    ]
    require(len(records) == 1)
    build = records[0]["build"]
    binaries = build["binary_sha256"]
    require(
        re.fullmatch(r"\d+\.\d+\.\d+", build["nvcc"])
        and binaries.keys() == {"wheel", *ARMS}
        and binaries["wheel"] == WHEEL
        and all(re.fullmatch("[0-9a-f]{64}", h) for h in binaries.values())
        and len(set(binaries.values())) == 3
    )
    expected = dict(
        input_sha256=INPUT,
        crop=768,
        step=236,
        tpf="0.1.3.post1",
        torch="2.10.0+cu128",
        gpu=GPU,
        build=dict(
            arch="sm_90a",
            nvcc=build["nvcc"],
            cxx11_abi=True,
            source_sha256=SOURCES,
            binary_sha256=binaries,
        ),
        exact_bitwise_parity=["output", "dq", "dk", "dv", "dbias"],
        sr_dispatch_verified=["wheel", "stock", "banks"],
        rng_unchanged=True,
        scratch_words=[65, 68],
        profile=arm,
    )
    require(
        json.dumps(records[0], sort_keys=True) == json.dumps(expected, sort_keys=True)
    )
    return expected


def dimensions(text):
    m = re.fullmatch(r"\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*", text)
    require(m)
    return list(map(int, m.groups()))


def metrics(row, arm):
    values = {}
    for key, name in METRICS.items():
        raw = row.get(name, "").strip()
        if key == "dynamic_shared_bytes" and raw.lower() in ("", "n/a"):
            continue
        require(
            re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[eE][+-]?\d+)?", raw)
        )
        value = float(raw.replace(",", ""))
        require(math.isfinite(value))
        if key.endswith("_pct"):
            require(0 < value <= 100)
        else:
            require(value.is_integer() and 0 <= value < 2**53)
            value = int(value)
        values[key] = value
    require(0 < values["registers_per_thread"] <= 255 and values["hbm_bytes"] > 0)
    for op in ("load", "store"):
        require(0 <= values[op + "_conflicts"] <= values[op + "_wavefronts"])
        require(values[op + "_wavefronts"] > 0)
    require(values.get("dynamic_shared_bytes", SCRATCH[arm]) == SCRATCH[arm])
    return values


def profile(folder, arm):
    log = (folder / f"{arm}.ncu.log").read_text()
    parity = proof(log, arm)
    passes = [int(x) for x in re.findall(r" - (\d+) pass(?:es)?\b", log)]
    require(len(passes) == 4 and min(passes) > 0)
    with (folder / f"{arm}.csv").open(newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        units = next(reader, None)
        require(
            units
            and not units["ID"]
            and len(set(reader.fieldnames)) == len(reader.fieldnames)
        )
        rows = list(reader)
    require(len(rows) == 4)
    entries = []
    for i, row in enumerate(rows):
        require(None not in row and row["ID"] == str(i))
        require(re.search(rf"\b{KERNEL}\b", row["Kernel Name"]))
        geometry = dimensions(row["Grid Size"]) + dimensions(row["Block Size"])
        require(geometry == GEOMETRY[i])
        entries.append(
            dict(
                ordinal=i,
                passes=passes[i],
                geometry=geometry,
                metrics=metrics(row, arm),
            )
        )
    summary = {}
    for key, name in METRICS.items():
        values = [item["metrics"][key] for item in entries if key in item["metrics"]]
        if not values:
            continue
        require(len(values) == 4)
        if name.endswith(".sum"):
            summary[key] = sum(values)
        elif key.endswith("_pct"):
            summary[key] = fmean(values)
        else:
            require(len(set(values)) == 1)
            summary[key] = values[0]
    return dict(proof=parity, entries=entries, summary=summary)


def extract(folder):
    require(not folder.is_symlink())
    folder = folder.resolve()
    root = folder.parent
    for path in (
        folder / "verified",
        root / "id",
        root / "selection",
        root / "job.log",
    ):
        require(path.is_file() and not path.is_symlink())
    job = (root / "id").read_text().strip()
    require(re.fullmatch("[1-9][0-9]*", job) and folder.name == "results-" + job)
    require(
        re.fullmatch(
            r"sr-counters 8138 worker-[0-9]+", (root / "selection").read_text().strip()
        )
    )
    manifest_sha, sources = manifest(root)
    files = ["input.sha256", "requested.txt", "ncu.version"]
    files.extend(
        f"{arm}.{suffix}" for arm in ARMS for suffix in ("csv", "ncu.log", "ncu-rep")
    )
    hashes = {name: digest(folder / name) for name in files}
    require(all((folder / name).stat().st_size > 0 for name in files))
    require((folder / "input.sha256").read_text().strip() == INPUT)
    require(
        (folder / "requested.txt").read_text().strip() == ",".join(METRICS.values())
    )
    info = re.findall(
        r"(?m)^(NVIDIA [^,\n]*),\s*([0-9.]+),\s*([0-9.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(info) == 1 and info[0][0] == GPU and float(info[0][2]) == 700)
    version = re.search(
        r"\bVersion\s+([0-9]+(?:\.[0-9]+){2,4})\b", (folder / "ncu.version").read_text()
    )
    require(version)
    profiles = {arm: profile(folder, arm) for arm in ARMS}
    stock, banks = (profiles[arm]["summary"] for arm in ARMS)
    require(stock.keys() == banks.keys())
    a, b = (profiles[arm]["proof"]["build"] for arm in ARMS)
    require(a["nvcc"] == b["nvcc"])
    binaries = [item["binary_sha256"] for item in (a, b)]
    require({d["stock"] for d in binaries}.isdisjoint(d["banks"] for d in binaries))
    return dict(
        experiment="sr-counters",
        job_id=int(job),
        capture_job=8138,
        crop=768,
        input_sha256=INPUT,
        manifest_sha256=manifest_sha,
        sha256=hashes,
        acquisition=dict(
            gpu=GPU,
            driver=info[0][1],
            power_limit_w=700,
            ncu_version=version[1],
            replay_mode="kernel",
            cache_control="all",
            clock_control="none",
            kernel=KERNEL,
            metrics=METRICS,
            source_sha256=sources,
        ),
        profiles=profiles,
        comparison=dict(
            banks_minus_stock={k: banks[k] - v for k, v in stock.items()},
            binary_matches={arm: binaries[0][arm] == binaries[1][arm] for arm in ARMS},
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass the results-ID directory")
    try:
        print(
            json.dumps(
                extract(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")
            )
        )
    except (
        ValueError,
        KeyError,
        IndexError,
        OSError,
        AttributeError,
        TypeError,
        csv.Error,
        OverflowError,
    ):
        sys.exit("SR counter verification failed")
