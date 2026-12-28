"""Ordered, CPU-only ZIP overlap diagnostic for the 16-rank draw replay.

Both arms derive a read-only plan after the crop, and reconstruct it from the
ordinary parser's maps before any consumption. Only the candidate starts one
helper. Its scope ends on parser return or any exception. Foreground parsing,
sampling, retries, and output order remain the responsibility of the loader.

elapsed_ns covers SamplerDataset.__getitem__. lead_ns spans launch to parser
entry, overlap_before_ns is the helper service inside that span, and zip_ns
includes member consumption. These intervals overlap. CPU includes all worker
threads. RSS is process high-water KiB at the window's end. No timeout is added.
"""

import json
import os
import resource
import zipfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import zip_overlap, zip_replay, zip_stream
else:
    import zip_overlap
    import zip_replay
    import zip_stream

RANKS = range(16)
SIDES = ("baseline", "candidate")
POINTS = (20, 44, 200)
WINDOWS = ((0, 200), (20, 44), (20, 200))
BACKGROUND = {"overlap_" + k for k in zip_overlap.COUNTERS} | {"overlap_before_ns"}
FIELDS = (
    zip_replay.FIELDS
    | BACKGROUND
    | {
        "count",
        "attempts",
        "successes",
        "failures",
        "timeouts",
        "retries",
        "planned",
        "parsed",
        "matched",
        "paths",
        "archives",
        "members",
        "input_bytes",
        "output_bytes",
        "elapsed_ns",
        "cpu_ns",
        "plan_ns",
        "lead_ns",
        "parse_ns",
        "zip_ns",
    }
)
VOLUME = (
    "paths",
    "archives",
    "members",
    "input_bytes",
    "output_bytes",
    "fallback_members",
    "fallback_input_bytes",
    "fallback_output_bytes",
)
VECTORS = dict(
    elapsed_ns="elapsed_ns",
    wait_ns="overlap_wait_ns",
    service_ns="overlap_service_ns",
    peak_kib="peak_kib",
)


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent ZIP overlap replay")


def _paths(parser, maps):
    directory = parser.alignment_array_directory
    _check(isinstance(directory, Path))
    # Same ordered file layout as MsaSampleParserTrain.parse_msas. Do not stat,
    # open or standardize paths on the foreground ahead of the normal reader.
    return tuple(
        directory / key / "alignment.npz"
        if parser.use_roda_monomer_format
        else directory / f"{key}.npz"
        for key in sorted(set(maps.chain_id_to_rep_id.values()))
    )


def _counted(reader, observed, counts):
    class Counted(reader):
        def __init__(self, archive):
            super().__init__(archive)
            observed.append(Path(archive.filename))
            counts["archives"] += 1

        @contextmanager
        def open(self, name, *args, **kwargs):
            start = perf_counter_ns()
            with super().open(name, *args, **kwargs) as member:
                yield member
            counts["zip_ns"] += perf_counter_ns() - start
            info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
            counts["members"] += 1
            counts["input_bytes"] += info.compress_size
            counts["output_bytes"] += info.file_size

    return Counted


def _attempt(base, msa, dataset, key, candidate, counts, run):
    parser = dataset.msa_sample_processor_train.msa_sample_parser
    split, parse = base.separate_cropped_and_gt, parser.parse_msas
    bounded = msa._BoundedArchive
    paths = ctx = None
    launch = deadline = 0
    service = ExitStack()

    @wraps(split)
    def after_crop(*args, **kwargs):
        nonlocal ctx, paths, launch
        result = split(*args, **kwargs)
        start = perf_counter_ns()
        _check(paths is None)
        request = base.MsaSampleProcessorInputTrain.create_from_dataset_cache_entry(
            dataset_cache_entry=dataset.dataset_cache.structure_data[key],
            atom_array=result[0],
            default_moltype=dataset.single_moltype,
            default_alignment_representative_id=None,
        )
        paths = _paths(parser, parser.create_maps(input=request))
        counts["paths"] += len(paths)
        counts["planned"] += 1
        launch = perf_counter_ns()
        counts["plan_ns"] += launch - start
        if candidate:
            ctx = service.enter_context(zip_overlap.Overlap(paths))
        return result

    @wraps(parse)
    def consume(maps):
        nonlocal deadline
        _check(paths is not None and not deadline)
        deadline = perf_counter_ns()
        counts["lead_ns"] += deadline - launch
        match = paths == _paths(parser, maps)
        if not match:
            service.close()
        reader = (
            ctx.wrap(bounded, wide=True)
            if match and ctx is not None
            else zip_stream.wrap(bounded)
        )
        observed = []
        try:
            with patch.object(
                msa, "_BoundedArchive", _counted(reader, observed, counts)
            ):
                result = parse(maps=maps)
        finally:
            service.close()
        counts["parse_ns"] += perf_counter_ns() - deadline
        counts["parsed"] += 1
        counts["matched"] += int(match and paths == tuple(observed))
        return result

    try:
        with (
            service,
            patch.object(base, "separate_cropped_and_gt", after_crop),
            patch.object(parser, "parse_msas", consume),
        ):
            return run()
    finally:
        if ctx is not None:
            counts.update({"overlap_" + k: v for k, v in ctx.stats().items()})
            counts["overlap_before_ns"] += ctx.before(deadline)


def _attach(sampler, base, msa, root, rank, side):
    get = sampler.__getitem__
    dataset = base.BaseOF3Dataset
    method = dataset.create_all_features
    counts = Counter(dict.fromkeys(FIELDS, 0))

    @wraps(method)
    def attempt(obj, *args, **kwargs):
        counts["attempts"] += 1
        try:
            result = _attempt(
                base,
                msa,
                obj,
                args[0] if args else kwargs["pdb_id"],
                side == "candidate",
                counts,
                lambda: method(obj, *args, **kwargs),
            )
        except Exception as exc:
            counts["failures"] += 1
            counts["timeouts"] += int(isinstance(exc, TimeoutError))
            raise
        counts["successes"] += 1
        return result

    @wraps(get)
    def draw(obj, index_tuple):
        start, cpu, before = perf_counter_ns(), process_time_ns(), counts["attempts"]
        try:
            with patch.object(dataset, "create_all_features", attempt):
                result = get(obj, index_tuple)
            counts["cpu_ns"] += process_time_ns() - cpu
            counts["elapsed_ns"] += perf_counter_ns() - start
            counts["retries"] += max(0, counts["attempts"] - before - 1)
            counts["count"] += 1
            count = counts["count"]
            if count in POINTS:
                row = dict(
                    counts,
                    rank=rank,
                    **zip_stream.stats(),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                with (root / f"{side}-{rank}-{count}.json").open("x") as f:
                    json.dump(row, f, allow_nan=False)
        except BaseException:
            sampler.__getitem__ = get
            raise
        if count == POINTS[-1]:
            sampler.__getitem__ = get
        return result

    sampler.__getitem__ = draw


def install(worker_id, *, original, folder, rank, side, stop=200):
    """Picklable initializer for one forkserver worker in each rank."""
    _check(
        type(worker_id) is int
        and worker_id == 0
        and type(rank) is int
        and rank in RANKS
        and side in SIDES
        and type(stop) is int
        and stop == 200
    )
    original(worker_id)
    from openfold3.core.data.framework.single_datasets import base_of3
    from openfold3.core.data.framework.stochastic_sampler_dataset import SamplerDataset
    from openfold3.core.data.io.sequence import msa

    root = Path(folder) / "overlap"
    source = Path(os.environ["PAIR_ROOT"]) / "candidate/src/openfold3/core/data"
    _check(
        root.is_dir()
        and not root.is_symlink()
        and all(not os.path.lexists(root / f"{side}-{rank}-{n}.json") for n in POINTS)
        and Path(msa.__file__).resolve() == source / "io/sequence/msa.py"
        and Path(base_of3.__file__).resolve()
        == source / "framework/single_datasets/base_of3.py"
        and zip_overlap.zs is zip_stream
        and zip_replay.RANKS == RANKS
        and zip_stream.cost.OUTPUT_LIMIT == zip_overlap.LIMIT == 768 << 20
        and zip_stream.cost.INFLATED_LIMIT == 1280 << 20
        and zip_stream.stats() == zip_replay.ZERO
        and all(
            Path(m.__file__).resolve().parent == Path(__file__).resolve().parent
            for m in (zip_overlap, zip_stream, zip_replay, zip_stream.cost)
        )
    )
    _attach(SamplerDataset, base_of3, msa, root, rank, side)


def _verify(c, side, count):
    _check(
        type(c) is dict
        and c.keys() == FIELDS
        and all(type(n) is int and n >= 0 for n in c.values())
        and all(
            c[k] == count
            for k in ("count", "attempts", "successes", "planned", "parsed", "matched")
        )
        and not any(c[k] for k in ("failures", "timeouts", "retries", "overlap_errors"))
        and c["paths"] == c["archives"] <= c["members"]
        and c["cpu_ns"] > 0
        and c["plan_ns"] > 0
        and c["plan_ns"] + c["lead_ns"] + c["parse_ns"] <= c["elapsed_ns"]
        and c["native_ns"] + c["fallback_ns"] <= c["zip_ns"] <= c["parse_ns"]
        and c["overlap_before_ns"] <= min(c["lead_ns"], c["overlap_service_ns"])
        and c["overlap_wait_ns"] <= c["zip_ns"]
        and c["overlap_service_ns"] <= c["lead_ns"] + c["parse_ns"]
        and c["overlap_cleanup_ns"] <= c["parse_ns"]
        and c["overlap_hits"] == c["overlap_staged"]
        and c["overlap_over_budget"] <= count
        and c["overlap_input_bytes"] + c["overlap_output_bytes"]
        <= count * zip_overlap.LIMIT
    )
    for kind in ("native", "fallback", "overlap"):
        members = c["overlap_hits" if kind == "overlap" else kind + "_members"]
        for key in ("input_bytes", "output_bytes"):
            _check(bool(members) == bool(c[f"{kind}_{key}"]))
    _check(
        c["members"] == c["native_members"] + c["fallback_members"] + c["overlap_hits"]
    )
    for key in ("input_bytes", "output_bytes"):
        _check(
            c[key] == c[f"native_{key}"] + c[f"fallback_{key}"] + c[f"overlap_{key}"]
        )
    if side == "baseline":
        _check(not any(c[k] for k in BACKGROUND))
    else:
        _check(c["overlap_hits"] + c["overlap_fallback"] == c["members"])


def _delta(r, prev):
    return {k: r[k] - prev.get(k, 0) for k in sorted(FIELDS)}


def _same(arms):
    _check(all(arms["baseline"][k] == arms["candidate"][k] for k in VOLUME))


def summarize(folder, stop=200):
    """Read only cumulative private receipts, verifying every disjoint interval."""
    root = Path(folder) / "overlap"
    paths = {
        (s, i, n): root / f"{s}-{i}-{n}.json"
        for s in SIDES
        for i in RANKS
        for n in POINTS
    }
    _check(
        type(stop) is int
        and stop == 200
        and root.is_dir()
        and not root.is_symlink()
        and set(root.iterdir()) == set(paths.values())
    )
    rows = {}
    for i in RANKS:
        lo = 0
        for hi in POINTS:
            pair = {}
            for s in SIDES:
                p = paths[s, i, hi]
                _check(p.is_file() and not p.is_symlink())
                r = json.loads(p.read_bytes())
                prev = rows.get((s, i, lo), {})
                _check(
                    type(r) is dict
                    and r.keys() == FIELDS | {"rank", "peak_kib"}
                    and all(type(v) is int and v >= 0 for v in r.values())
                    and r["rank"] == i
                    and r["peak_kib"] >= prev.get("peak_kib", 1)
                )
                rows[s, i, hi] = r
                pair[s] = _delta(r, prev)
                _verify(pair[s], s, hi - lo)
            _same(pair)
            lo = hi
    result = {}
    for lo, hi in WINDOWS:
        window = result[f"{201 + lo}_{200 + hi}"] = {}
        for s in SIDES:
            draws = [_delta(rows[s, i, hi], rows.get((s, i, lo), {})) for i in RANKS]
            window[s] = dict(
                total={k: sum(d[k] for d in draws) for k in sorted(FIELDS)}
            )
            for key, field in VECTORS.items():
                window[s][key + "_by_rank"] = [
                    rows[s, i, hi][field] if field == "peak_kib" else d[field]
                    for i, d in enumerate(draws)
                ]
    return validate(result)


def validate(summary):
    """Reconcile aggregate traffic, timings, windows and anonymous rank vectors."""
    _check(
        type(summary) is dict
        and summary.keys() == {f"{201 + a}_{200 + b}" for a, b in WINDOWS}
    )
    for lo, hi in WINDOWS:
        window = summary[f"{201 + lo}_{200 + hi}"]
        _check(type(window) is dict and window.keys() == set(SIDES))
        for s, arm in window.items():
            _check(
                type(arm) is dict
                and arm.keys() == {"total"} | {k + "_by_rank" for k in VECTORS}
            )
            total = arm["total"]
            _verify(total, s, (hi - lo) * len(RANKS))
            for key, field in VECTORS.items():
                v = arm[key + "_by_rank"]
                _check(
                    type(v) is list
                    and len(v) == len(RANKS)
                    and all(type(x) is int and x >= 0 for x in v)
                    and (min(v) > 0 if field == "peak_kib" else sum(v) == total[field])
                )
            if s == "candidate":
                _check(total["overlap_hits"] > 0 and total["overlap_before_ns"] > 0)
        _same({s: window[s]["total"] for s in SIDES})
    for s in SIDES:
        full, prefix, timed = (summary[k][s] for k in ("201_400", "221_244", "221_400"))
        _verify(_delta(full["total"], timed["total"]), s, 20 * len(RANKS))
        _verify(_delta(timed["total"], prefix["total"]), s, 156 * len(RANKS))
        for k in VECTORS:
            key = k + "_by_rank"
            _check(
                all(
                    a <= b <= c
                    for a, b, c in zip(prefix[key], timed[key], full[key], strict=True)
                )
            )
        _check(full["peak_kib_by_rank"] == timed["peak_kib_by_rank"])
    return summary
