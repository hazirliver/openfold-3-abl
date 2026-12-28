"""Transfer one synthetic, dynamic Inductor program to two clean processes.

The sole artifact is built in this invocation and never exported. Inputs are
the same checkpointed tensor expression and fixtures as check_compile_restart.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from scripts.openbind.profiling import check_compile_restart as base
from scripts.openbind.profiling.check_compile_restart import require

ORDER = ("build", "shared", "empty")
MODULE = "scripts.openbind.profiling.check_compile_handoff"
BACKEND = (
    "fxgraph_lookup_write_file",
    "async_compile_cache_hit",
    "async_compile_cache_miss",
    "triton_bundler_read_and_emit_kernel",
)


def _counts(counters):
    ind = counters.get("inductor", {})
    return {**base.counts(counters), **{key: ind.get(key, 0) for key in BACKEND}}


def _unique(items):
    result = dict(items)
    require(len(items) == len(result))
    return result


def _candidate(replay, root, expected):
    # AOT source inspection needs the original staged file until serialization.
    path = root / "openfold3/core/loss/diffusion.py"
    if expected is None:
        path.parent.mkdir(parents=True)
        shutil.copyfile(replay.stock.__file__, path)
        patch = Path(replay.__file__).with_name("loss-reuse.patch")
        subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
    require(path.resolve(strict=True) == path and path.stat().st_nlink == 1)
    source = hashlib.sha256(path.read_bytes()).hexdigest()
    require(expected is None or source == expected)
    spec = importlib.util.spec_from_file_location("loss_reuse", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, source


def _tensor_digest(outputs):
    h = hashlib.sha256()
    for t in outputs:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def heights(n):
    return n, n, n - 37, 73, n + 53


def _child(mode, n, expected, source):
    import torch
    from torch._dynamo.utils import counters

    from scripts.openbind.profiling import check_loss_compile as suite

    replay = suite.replay
    cuda = n == base.ATOMS
    device = "cuda" if cuda else "cpu"
    require(torch.__version__ == base.TORCH and torch.cuda.device_count() == int(cuda))
    if cuda:
        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        torch.cuda.set_device(0)
        require(torch.cuda.get_device_name(0) == base.GPU)
        require(torch.cuda.get_device_capability(0) == (9, 0))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.enable_aot_compile = True
    root = Path.cwd().parent
    require(root.stat().st_uid == os.getuid() and root.stat().st_mode & 0o077 == 0)
    cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).parent
    require(cache == root / ("new" if mode == "empty" else "seeded"))
    require((mode == "build") == (source is None) == (expected is None))
    eager = replay.candidate()
    compiled, source = _candidate(replay, root, source)
    random.seed(42)
    torch.manual_seed(42)
    x, kwargs = sample = replay.fixture(n, device)
    reference = compiled._prepare_lddt_reuse(x[:, :2], **kwargs)
    target = torch.device("cuda:0" if cuda else "cpu")
    require(all(t.device == target for t in (x, *reference)))
    if cuda:
        torch.cuda.synchronize()
    states = random.getstate(), replay.rng(cuda)

    def captures():
        return counters["stats"]["unique_graphs"]

    before = captures()
    path = root / "private.bin"
    example = x[:, :2]
    initial = _counts(counters)
    start = perf_counter()
    if mode == "build":
        for t in (example, *reference):
            for dim, size in enumerate(t.shape):
                if size == n:
                    torch._dynamo.mark_dynamic(t, dim)
        fn = torch.compile(compiled._reused_lddt_chunk, dynamic=True, fullgraph=True)
        body = fn.aot_compile(
            ((example,), dict(reference=reference, eps=kwargs["eps"]))
        )
        blob = type(body).serialize(body)
        stamp = hashlib.sha256(blob).hexdigest()
        with path.open("xb") as f:
            f.write(blob)
        require(path.read_bytes() == blob)
    else:
        require(path.resolve(strict=True) == path and path.stat().st_nlink == 1)
        blob = path.read_bytes()
        stamp = hashlib.sha256(blob).hexdigest()
        require(expected == stamp)
        body = torch.compiler.load_compiled_function(
            io.BytesIO(blob), f_globals=vars(compiled)
        )
    if cuda:
        torch.cuda.synchronize()
    bind = perf_counter() - start
    require(body._guard_check_enabled)
    params = dict(reference=reference, eps=kwargs["eps"])
    require(body.guard_check(example, **params))
    require(not body.guard_check(example.detach(), **params))
    bound = _counts(counters)
    files_bound = base.file_count(cache)
    require(random.getstate() == states[0])
    for a, b in zip(states[1], replay.rng(cuda), strict=True):
        replay.same(a, b)
    after = captures()
    require(after - before == int(mode == "build"))
    calls = 0

    def dispatch(*args, **kw):
        nonlocal calls
        calls += 1
        return body(*args, **kw)

    def run(module):
        state = random.getstate()
        outputs, stats = replay.run(module, 2, *sample)
        require(random.getstate() == state)
        return outputs, stats

    compiled._reused_lddt_chunk = dispatch
    checks = []
    for i, h in enumerate(heights(n)):
        if i >= 2:
            sample = replay.fixture(h, device)
        if h == 73:
            sample[1]["loss_token_mask"].zero_()
        fixture = _tensor_digest(
            (
                sample[0],
                sample[1]["batch"]["ground_truth"]["atom_positions"],
                sample[1]["loss_token_mask"],
            )
        )
        ref, _ = run(replay.stock)
        old, _ = run(eager)
        for a, b in zip(ref, old, strict=True):
            replay.same(a, b)
        count = calls
        start = perf_counter()
        result, stats = run(compiled)
        elapsed = perf_counter() - start
        if i == 0:
            first = _counts(counters)
            files_first = base.file_count(cache)
        require(all(t.device == target for t in result))
        if h == 73:
            require(bool(result[0].eq(1).all()) and not bool(result[1].ne(0).any()))
        else:
            require(bool(result[1].ne(0).any()))
        errors = suite.errors(ref, result)
        require(errors.pop("within_tolerance") and calls - count == 32)
        require(captures() == after)
        checks.append(
            dict(
                height=h,
                calls=calls - count,
                masked=h == 73,
                seconds=elapsed,
                timing=stats,
                fixture=fixture,
                digest=_tensor_digest(result),
                **errors,
            )
        )
    return dict(
        mode=mode,
        captures=after - before,
        bind_s=bind,
        bind_counts=base.difference(initial, bound),
        first_counts=base.difference(bound, first),
        later_counts=base.difference(first, _counts(counters)),
        files_bound=files_bound,
        files_first=files_first,
        source=source,
        detached_rejected=True,
        checks=checks,
        digest=stamp,
        artifact_bytes=path.stat().st_size,
        pid=os.getpid(),
        gpu=str(torch.cuda.get_device_properties(0).uuid) if cuda else None,
    )


def measure(n):
    """Use only fresh, private child caches. No user-supplied input is loaded."""
    rows, pids, devices = [], set(), set()
    require(n in (117, base.ATOMS))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        stamp = source = None
        for mode in ORDER:
            if mode == "empty":
                # Absolute references in generated wrappers must not silently
                # repopulate the last process from the first two processes.
                for name in ("seeded", "build", "shared"):
                    (root / name).rename(root / ("retired-" + name))
            work = root / mode
            work.mkdir(mode=0o700)
            cache = root / ("new" if mode == "empty" else "seeded")
            if mode != "shared":
                cache.mkdir(mode=0o700)
            files = base.file_count(cache)
            require(bool(files) == (mode == "shared"))
            env = base.environment(work, cache)
            if n == 117:
                env["CUDA_VISIBLE_DEVICES"] = ""
            code = (
                f"from {MODULE} import _child, json\n"
                f"print(json.dumps(_child({mode!r},{n},{stamp!r},{source!r}),allow_nan=False))"
            )
            start = perf_counter()
            raw = subprocess.check_output(
                [sys.executable, "-B", "-c", code],
                env=env,
                cwd=work,
                text=True,
                timeout=300,
            )
            elapsed = perf_counter() - start
            row = json.loads(raw, object_pairs_hook=_unique)
            row.update(
                process_s=elapsed,
                files_before=files,
                files_after=base.file_count(cache),
            )
            pids.add(row.pop("pid"))
            gpu = row.pop("gpu")
            require(gpu not in ("", "None") if n == base.ATOMS else gpu is None)
            devices.add(gpu)
            if mode == "build":
                stamp, source = row["digest"], row["source"]
            if mode == "empty":
                require(
                    not any(
                        (root / name).exists() for name in ("seeded", "build", "shared")
                    )
                )
            rows.append(row)
    require(len(pids) == 3 and len(devices) == 1)
    return validate(
        dict(
            torch=base.TORCH,
            device=base.GPU if n == base.ATOMS else "cpu",
            n=n,
            runs=rows,
        ),
        n,
    )


def validate(data, n):
    require(type(n) is int and n in (117, base.ATOMS))
    device = base.GPU if n == base.ATOMS else "cpu"
    base.fields(data, ("torch", "device", "n", "runs"))
    base.same([data["torch"], data["device"], data["n"]], [base.TORCH, device, n])
    runs = data["runs"]
    require(type(runs) is list and len(runs) == len(ORDER))
    for mode, row in zip(ORDER, runs, strict=True):
        stages = ("bind_counts", "first_counts", "later_counts")
        files = ("files_before", "files_bound", "files_first", "files_after")
        base.fields(
            row,
            (
                "mode",
                "captures",
                "bind_s",
                "digest",
                "artifact_bytes",
                "checks",
                "source",
                "process_s",
                "detached_rejected",
                *files,
                *stages,
            ),
        )
        require(row["detached_rejected"] is True)
        for stage in stages:
            base.fields(row[stage], _counts({}))
            require(all(base.nonnegative(v) for v in row[stage].values()))
        require(all(base.nonnegative(row[k]) for k in files))
        require(
            row["files_before"] == (runs[0]["files_after"] if mode == "shared" else 0)
        )
        require(runs[0]["files_after"] > 0)
        require(_valid_hash(row["source"]) and row["source"] == runs[0]["source"])
        base.same([row["mode"], row["captures"]], [mode, int(mode == "build")])
        require(
            base.positive(row["bind_s"])
            and base.positive(row["process_s"])
            and base.nonnegative(row["artifact_bytes"])
            and row["artifact_bytes"] == runs[0]["artifact_bytes"] > 0
        )
        require(row["digest"] == runs[0]["digest"] and _valid_hash(row["digest"]))
        checks = row["checks"]
        require(type(checks) is list and len(checks) == len(heights(n)))
        for i, (check, h) in enumerate(zip(checks, heights(n), strict=True)):
            base.fields(
                check,
                (
                    "height",
                    "calls",
                    "masked",
                    "seconds",
                    "digest",
                    "fixture",
                    "timing",
                    *base.ERRORS,
                ),
            )
            base.same(
                [check["height"], check["calls"], check["masked"]], [h, 32, h == 73]
            )
            require(base.positive(check["seconds"]) and _valid_hash(check["digest"]))
            require(_valid_hash(check["fixture"]))
            times = check["timing"]
            base.fields(times, base.TIMES if n == base.ATOMS else ())
            if n == base.ATOMS:
                require(all(base.positive(t) for t in times.values()))
                require(
                    math.isclose(
                        times["wall_ms"], times["forward_ms"] + times["backward_ms"]
                    )
                )
                require(check["seconds"] * 1000 >= times["wall_ms"])
            for k in ("digest", "fixture", *base.ERRORS):
                require(check[k] == runs[0]["checks"][i][k])
                if i == 1:
                    require(check[k] == checks[0][k])
            limit = 0 if h == 73 else 1e-5
            require(
                all(
                    type(check[k]) is float and 0 <= check[k] <= limit
                    for k in base.ERRORS
                )
            )
        require(row["process_s"] >= row["bind_s"] + sum(c["seconds"] for c in checks))
    return data


def _valid_hash(s):
    return type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--hopper", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    height = 117 if args.cpu else base.ATOMS
    result = (
        validate(json.load(sys.stdin, object_pairs_hook=_unique), height)
        if args.check
        else measure(height)
    )
    print(json.dumps(result, allow_nan=False))
