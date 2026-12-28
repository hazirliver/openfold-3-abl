"""One-H100 synthetic compiler restart diagnostic for --hopper --atoms 4401.

Five serial interpreters share only the job-local Inductor and Triton directories
of the seeded arm. The first process seeds those directories and is excluded
from the two order-balanced comparisons. First and repeat timings include a
synchronized forward and backward. Neither measures a full training restart.
FX lookups can be nested in AOTAutograd lookups, so never add their hit counts.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

GPU, TORCH = "NVIDIA H100 80GB HBM3", "2.10.0+cu128"
ORDER = (("seed", "A"), ("empty", "B"), ("reuse", "A"), ("reuse", "A"), ("empty", "C"))
ATOMS = 4401
ERRORS = ("loss_max_abs", "grad_max_abs", "loss_l2", "grad_l2")
TIMES = ("forward_ms", "backward_ms", "wall_ms", "extra_peak_mib")
COUNTERS = {
    "fx": (
        "inductor",
        "fxgraph_cache_",
        ("hit", "miss", "bypass", "pickle_error", "write_error"),
    ),
    "aot": (
        "aot_autograd",
        "autograd_cache_",
        ("hit", "miss", "bypass", "saved", "guard_miss"),
    ),
}


def require(ok):
    if not ok:
        raise ValueError("Inconsistent compiler restart evidence")


def metadata():
    return dict(
        scope="synthetic private compiler restart",
        version=1,
        device=GPU,
        torch=TORCH,
        atoms=ATOMS,
        samples=32,
        chunk=2,
        seed=42,
        threads=2,
        backend="inductor",
        private_cache=True,
        same_gpu=True,
        same_inputs=True,
        fresh_processes=5,
        fallbacks=True,
        tolerance=1e-5,
    )


def counts(counters):
    return {
        tag + "_" + field: counters.get(group, {}).get(prefix + field, 0)
        for tag, (group, prefix, fields) in COUNTERS.items()
        for field in fields
    }


def difference(before, after):
    return {name: after[name] - value for name, value in before.items()}


def verdict(runs):
    first = [r["first_counts"] for r in runs]
    zero = counts({})
    misses = first[0]["fx_miss"]
    cold = dict(zero, fx_miss=misses, aot_miss=1, aot_saved=1)
    warm = dict(zero, fx_hit=misses, aot_hit=1)
    if (
        misses >= 2
        and all(
            c == (warm if r["arm"] == "reuse" else cold)
            for c, r in zip(first, runs, strict=True)
        )
        and all(r["later_counts"] == zero and r["files_after"] > 0 for r in runs)
    ):
        return "confirmed"
    if any(
        c["fx_hit"] or c["aot_hit"]
        for r in runs
        for c in (r["first_counts"], r["later_counts"])
    ):
        return "mixed"
    if all(c["fx_miss"] or c["aot_miss"] for c in first):
        return "miss"
    return "unsupported"


def summary(runs):
    # Positive deltas mean less elapsed time in a fresh process with reuse.
    pairs = []
    for empty, reused in ((runs[1], runs[2]), (runs[4], runs[3])):
        first = empty["first"]["wall_ms"] - reused["first"]["wall_ms"]
        repeat = empty["repeat"]["wall_ms"] - reused["repeat"]["wall_ms"]
        pairs.append(
            dict(
                first_saved_ms=first,
                repeat_saved_ms=repeat,
                excess_saved_ms=first - repeat,
                process_saved_ms=empty["process_ms"] - reused["process_ms"],
            )
        )
    return dict(
        cache_result=verdict(runs),
        pairs=pairs,
        mean_excess_saved_ms=sum(p["excess_saved_ms"] for p in pairs) / 2,
    )


def same(left, right):
    # Keep booleans distinct from counts, including in derived fields.
    require(
        json.dumps(left, sort_keys=True, allow_nan=False)
        == json.dumps(right, sort_keys=True, allow_nan=False)
    )


def fields(obj, keys):
    require(type(obj) is dict and obj.keys() == set(keys))


def nonnegative(x):
    return type(x) is int and x >= 0


def positive(x):
    return type(x) is float and math.isfinite(x) and x > 0


def validate(row):
    fixed = metadata()
    fields(row, [*fixed, "runs", "summary"])
    same({k: row[k] for k in fixed}, fixed)
    runs = row["runs"]
    require(type(runs) is list and len(runs) == len(ORDER))
    files = {}
    for run, (arm, root) in zip(runs, ORDER, strict=True):
        fields(
            run,
            (
                "arm",
                "root",
                "files_before",
                "files_after",
                "process_ms",
                "setup_ms",
                "bind_ms",
                "first",
                "repeat",
                "first_counts",
                "later_counts",
                "checks",
            ),
        )
        require((run["arm"], run["root"]) == (arm, root))
        require(nonnegative(run["files_before"]) and nonnegative(run["files_after"]))
        require(run["files_before"] == files.get(root, 0))
        files[root] = run["files_after"]
        for group in ("first_counts", "later_counts"):
            fields(run[group], counts({}))
            require(all(nonnegative(v) for v in run[group].values()))
        for name in ("first", "repeat"):
            t = run[name]
            fields(t, TIMES)
            require(all(positive(v) for v in t.values()))
            require(math.isclose(t["wall_ms"], t["forward_ms"] + t["backward_ms"]))
        require(
            all(positive(run[key]) for key in ("setup_ms", "bind_ms", "process_ms"))
        )
        require(
            run["process_ms"]
            >= run["setup_ms"]
            + run["bind_ms"]
            + run["first"]["wall_ms"]
            + run["repeat"]["wall_ms"]
        )
        checks = run["checks"]
        require(type(checks) is list and len(checks) == 4)
        for check, n in zip(checks, (ATOMS, ATOMS, ATOMS - 37, 73), strict=True):
            flags = dict(
                atoms=n,
                masked=n == 73,
                stock_exact=True,
                rng_equal=True,
                calls=32,
                graphs=1,
                within_tolerance=True,
            )
            fields(check, [*flags, *ERRORS])
            same({k: check[k] for k in flags}, flags)
            limit = 0 if n == 73 else fixed["tolerance"]
            require(
                all(type(check[k]) is float and 0 <= check[k] <= limit for k in ERRORS)
            )
    same(row["summary"], summary(runs))
    return row


def environment(work, cache):
    # Start from a narrow runtime allowlist. Do not inherit user cache managers,
    # cache override paths, Python startup hooks, compiler flags or credentials.
    inherit = (
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "CUDA_HOME",
        "LANG",
        "LC_ALL",
    )
    return dict(
        {k: os.environ[k] for k in inherit if k in os.environ},
        HOME=str(work),
        TMPDIR=str(work),
        XDG_CACHE_HOME=str(work / "xdg"),
        TORCH_HOME=str(work / "torch"),
        TORCH_EXTENSIONS_DIR=str(work / "extensions"),
        TRITON_HOME=str(work),
        CUDA_CACHE_PATH=str(work / "driver"),
        CUDA_CACHE_DISABLE="1",
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        TORCHINDUCTOR_COMPILE_THREADS="2",
        TORCHINDUCTOR_FX_GRAPH_CACHE="1",
        TORCHINDUCTOR_AUTOGRAD_CACHE="1",
        TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0",
        TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE="0",
        TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE="0",
        TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE="0",
        TORCH_DYNAMO_AUTOMATIC_DYNAMIC_REMOTE_PGO="0",
        PYTHONPATH=str(Path(__file__).resolve().parents[3]),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONHASHSEED="42",
        OMP_NUM_THREADS="2",
    )


def child():
    start = perf_counter()
    work = Path.cwd()
    cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).parent
    require(work.parent == cache.parent and work != cache)
    require(all(os.environ.get(k) == v for k, v in environment(work, cache).items()))
    from torch._dynamo.utils import counters
    from torch._functorch import config as aot
    from torch._inductor import config

    from openfold3.entry_points.import_utils import _configure_torch_backend
    from scripts.openbind.profiling import check_loss_compile as bench

    torch, replay = bench.torch, bench.replay
    _configure_torch_backend()
    require(torch.__version__ == TORCH and torch.cuda.device_count() == 1)
    require(
        torch.cuda.get_device_capability(0) == (9, 0)
        and torch.cuda.get_device_name(0) == GPU
    )
    require(
        config.compile_threads == 2
        and config.fx_graph_cache
        and aot.enable_autograd_cache
        and not config.force_disable_caches
        and not config.fx_graph_remote_cache
        and not aot.enable_remote_autograd_cache
    )
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    eager = replay.candidate()
    replay.checks(eager, "cuda")
    compiled = replay.candidate()
    require(compiled.__name__ not in sys.modules)
    sys.modules[compiled.__name__] = compiled
    sample = replay.fixture(ATOMS, "cuda")
    # Compare fresh-process fixtures without saving inputs in the receipt.
    x, kwargs = sample
    digest = hashlib.sha256()
    for t in (x, kwargs["batch"]["ground_truth"]["atom_positions"]):
        digest.update(t.detach().cpu().numpy().tobytes())
    start_bind = perf_counter()
    call = bench.Compiled(compiled._reused_lddt_chunk, "inductor")
    compiled._reused_lddt_chunk = call
    end_bind = perf_counter()
    arms = dict(stock2=replay.stock, reuse2=eager, compiled2=compiled)
    checks, timing = [], {}
    before = counts(counters)
    for name, n in (
        ("first", ATOMS),
        ("repeat", ATOMS),
        ("resize", ATOMS - 37),
        ("masked", 73),
    ):
        if n != ATOMS:
            sample = replay.fixture(n, "cuda")
        if n == 73:
            sample[1]["loss_token_mask"].zero_()
        result = bench.triple(arms, arms, call, sample)
        if name == "first":
            after = counts(counters)
        if n == ATOMS:
            timing[name] = {key: result[key]["compiled2"] for key in TIMES}
        checks.append(
            dict(
                atoms=n,
                masked=n == 73,
                **{k: v for k, v in result.items() if not isinstance(v, dict)},
            )
        )
    return dict(
        pid=os.getpid(),
        gpu=str(torch.cuda.get_device_properties(0).uuid),
        fixture=digest.hexdigest(),
        setup_ms=(start_bind - start) * 1000,
        bind_ms=(end_bind - start_bind) * 1000,
        first_counts=difference(before, after),
        later_counts=difference(after, counts(counters)),
        checks=checks,
        **timing,
    )


def file_count(cache):
    return sum(p.is_file() for p in cache.rglob("*"))


def measure():
    runs, identities, pids = [], set(), set()
    command = [
        sys.executable,
        "-B",
        "-m",
        "scripts.openbind.profiling.check_compile_restart",
        "--hopper",
        "--atoms",
        str(ATOMS),
        "--child",
    ]
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        for i, (arm, label) in enumerate(ORDER):
            cache, work = Path(tmp) / label, Path(tmp) / str(i)
            if arm != "reuse":
                cache.mkdir(mode=0o700)
            work.mkdir(mode=0o700)
            before = file_count(cache)
            start = perf_counter()
            output = subprocess.run(
                command,
                env=environment(work, cache),
                cwd=work,
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            elapsed = (perf_counter() - start) * 1000
            result = json.loads(output.stdout)
            pids.add(result.pop("pid"))
            identities.add((result.pop("gpu"), result.pop("fixture")))
            require(len(pids) == i + 1 and len(identities) == 1)
            runs.append(
                dict(
                    arm=arm,
                    root=label,
                    files_before=before,
                    files_after=file_count(cache),
                    process_ms=elapsed,
                    **result,
                )
            )
    return validate(dict(**metadata(), runs=runs, summary=summary(runs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true", required=True)
    parser.add_argument("--atoms", type=int, choices=(ATOMS,), required=True)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    print(json.dumps(child() if args.child else measure(), allow_nan=False))


if __name__ == "__main__":
    main()
