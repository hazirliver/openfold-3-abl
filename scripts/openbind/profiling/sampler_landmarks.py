"""Estimate get_atom_reps costs from a single-rank Nsight Systems SQLite export.

Landmarks infer boundaries for the eager FP32 20-step mini-rollout without
Python stack attribution. Host launch spans include intervening CPU work,
copies and waits. GPU durations sum only kernels and overlap those spans.
Use denoise[1:] to model reuse after the first call, including the old gather.
The two plm LayerNorms are separate opportunities outside get_atom_reps.
"""

import argparse
import json
import re
import sqlite3
from bisect import bisect_right
from contextlib import closing
from pathlib import Path
from typing import NamedTuple


class Kernel(NamedTuple):
    begin: int
    end: int
    start_gpu: int
    end_gpu: int
    name: str
    grid: int


def _check(ok, label):
    if not ok:
        raise ValueError(label)


def _gemm(kernel):
    return any(
        part in kernel.name.lower() for part in ("gemm", "cutlass::kernel", "nvjet_")
    )


def _add(kernel):
    return "CUDAFunctor_add<float>" in kernel.name


def _span(rows):
    return rows[-1].end - rows[0].begin


def _gpu(rows):
    return sum(k.end_gpu - k.start_gpu for k in rows)


def _pair_mlp(rows, enc, grid):
    # In 9359 update 236 each projection has two GEMM launches. Keep the
    # split signature specific to that grid and require all three groups.
    split = _gemm(rows[enc - 4])
    width = 3 if split else 2
    if split and grid != 1396736:
        return False
    start = enc - 2 - 3 * width
    if start < 1 or not _add(rows[start - 1]):
        return False
    for j in range(start, enc - 2, width):
        if "launch_clamp_scalar" not in rows[j].name or not _gemm(rows[j + 1]):
            return False
        if split and not (
            _gemm(rows[j + 2])
            and [k.grid for k in rows[j : j + 3]] == [21824, 15, 5441]
        ):
            return False
    return True


def _step(rows):
    charge = 2 if "splitKreduce" in rows[1].name else 1
    _check(_gemm(rows[0]) and _gemm(rows[charge + 1]), "reference projection")
    norms = [i for i, k in enumerate(rows) if "vectorized_layer_norm_kernel" in k.name]
    _check(len(norms) >= 3, "missing normalizations")
    trunk, enc = norms[:2]
    _check(
        3 < trunk < enc - 10
        and any("reciprocal_kernel" in k.name for k in rows[3:trunk]),
        "reference distances",
    )

    # The adjacent additions to cl and plm are followed by exactly
    # linear_r(rl) and an add. Keep that projection and add in the dynamic path.
    pairs = [i for i in range(trunk, enc - 1) if _add(rows[i]) and _add(rows[i + 1])]
    _check(len(pairs) == 1, "ambiguous conditioning adds")
    begin = pairs[0] + 2
    _check(begin < enc - 10 and _gemm(rows[begin]), "noisy position projection")
    stop = begin + (3 if "splitKreduce" in rows[begin + 1].name else 2)
    _check(
        _add(rows[stop - 1]) and rows[stop - 1].grid == rows[begin - 2].grid,
        "noisy position addition",
    )

    # Pair MLP, residual and final mask. In this FP32 path each launch of
    # vectorized addition covers 1024 elements/block at 16 channels per row.
    grid = rows[enc].grid
    _check(
        grid > 0
        and grid % (32 * 128) == 0
        and grid == 64 * rows[begin - 1].grid == 64 * rows[enc - 2].grid
        and _add(rows[enc - 2])
        and "MulFunctor<float>" in rows[enc - 1].name
        and _pair_mlp(rows, enc, grid),
        "pair MLP and mask",
    )
    matches = [i for i in norms if rows[i].grid == grid]
    _check(len(matches) == 2 and matches[0] == enc, "ambiguous atom pair norms")
    dec = matches[1]
    _check(
        "gather" in rows[dec - 3].name
        and "MulFunctor<float>" in rows[dec - 2].name
        and _add(rows[dec - 1])
        and rows[dec - 1].grid == rows[stop - 1].grid,
        "decoder atom broadcast",
    )
    left, dynamic, right = rows[:begin], rows[begin:stop], rows[stop:enc]
    return dict(
        reps_host_ns=_span(rows[:enc]),
        static_kernels=len(left) + len(right),
        static_host_ns=_span(left) + _span(right),
        static_gpu_ns=_gpu(left) + _gpu(right),
        dynamic_kernels=len(dynamic),
        dynamic_host_ns=_span(dynamic),
        dynamic_gpu_ns=_gpu(dynamic),
        encoder_norm_gpu_ns=rows[enc].end_gpu - rows[enc].start_gpu,
        decoder_norm_gpu_ns=rows[dec].end_gpu - rows[dec].start_gpu,
    )


def _window(window, rows):
    start, end, step, _ = window
    rows.sort()
    _check(
        all(
            a.end <= b.begin and a.end_gpu <= b.start_gpu
            for a, b in zip(rows, rows[1:])
        ),
        "overlapping launches or kernels",
    )
    # linear_ref_pos immediately precedes arcsinh(ref_charge), with an
    # optional cuBLAS split-K reduction.
    anchors = [
        i - 1 - int("splitKreduce" in rows[i - 1].name)
        for i, k in enumerate(rows)
        if "asinh_kernel_cuda" in k.name
    ]
    _check(len(anchors) == 20 and anchors[0] >= 0, "expected 20 charge landmarks")
    stops = anchors[1:] + [len(rows)]
    _check(all(b - a >= 20 for a, b in zip(anchors, stops)), "truncated step")
    return dict(
        step=step,
        sampler_kernels=len(rows),
        sampler_host_ns=end - start,
        denoise=[_step(rows[a:b]) for a, b in zip(anchors, stops)],
    )


def extract(db, windows, tid=None):
    """Use (start_ns, end_ns, step, 'sample_diffusion') windows in host order."""
    windows = list(windows)
    starts = [w[0] for w in windows]
    _check(
        windows
        and all(
            name == "sample_diffusion"
            and type(step) is int
            and a < b
            and (i == 0 or (windows[i - 1][1] <= a and windows[i - 1][2] < step))
            for i, (a, b, step, name) in enumerate(windows)
        ),
        "invalid sampler windows",
    )
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    bounds = starts[0], windows[-1][1]
    launches = {}
    for a, b, thread, cid, key, status in db.execute(
        "SELECT start,end,globalTid,correlationId,nameId,returnValue "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND start<?",
        bounds,
    ):
        i = bisect_right(starts, a) - 1
        if a >= windows[i][1] or "Launch" not in names[key]:
            continue
        if tid is None:
            tid = thread
        _check(
            thread == tid
            and status == 0
            and "LaunchKernel" in names[key]
            and a < b <= windows[i][1]
            and cid not in launches,
            "invalid kernel launch",
        )
        launches[cid] = i, a, b
    batches = [[] for _ in windows]
    streams = set()
    seen = set()
    for x, y, pid, stream, cid, key, grid in db.execute(
        "SELECT start,end,globalPid,streamId,correlationId,demangledName,gridX "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND start<?",
        bounds,
    ):
        if cid not in launches:
            continue
        i, a, b = launches[cid]
        _check(cid not in seen, "duplicate kernel correlation")
        seen.add(cid)
        streams.add(stream)
        _check(
            pid == tid & ~0xFFFFFF and a <= x < y <= windows[i][1],
            "invalid kernel owner or time",
        )
        batches[i].append(Kernel(a, b, x, y, names[key], grid))
    _check(
        len(seen) == len(launches) and len(streams) == 1,
        "unmatched launches or multiple streams",
    )
    return [_window(w, rows) for w, rows in zip(windows, batches)]


def read(path, first, last):
    _check(
        path.is_file() and not path.is_symlink() and first <= last,
        "invalid trace or range",
    )
    uri = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        windows = []
        threads = set()
        for a, b, tid, text in db.execute(
            "SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value) "
            "FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id"
        ):
            match = re.fullmatch(
                r"u(\d+)/r\d+/c-?\d+/no_grad/sample_diffusion", text or ""
            )
            if match and first <= int(match[1]) <= last:
                windows.append((a, b, int(match[1]), "sample_diffusion"))
                threads.add(tid)
        _check(
            len(threads) == 1 and len(windows) == last - first + 1,
            "missing sampler windows",
        )
        return extract(db, sorted(windows), threads.pop())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--first", type=int, default=233)
    parser.add_argument("--last", type=int, default=237)
    args = parser.parse_args()
    print(json.dumps(read(args.sqlite, args.first, args.last), separators=(",", ":")))
