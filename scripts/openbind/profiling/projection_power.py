"""ABBA sustained power check for two fixed BF16 projections and their gate.

One call writes the final output. Logical FLOPs count only the two GEMMs.
Minimum bytes count the shared input, both weights and output once, excluding
temporary buffers. The caller owns the preallocated tensors and parity checks.
"""

import json
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import check_shape_sustain as sustained

base = sustained.base
NAMES = ("control", "fused")
ORDER = base.order(NAMES)
GROUP_GRAPHS = 1


def require(ok):
    if not ok:
        raise ValueError("Inconsistent sustained projection measurement")


def metadata():
    mm = base.cases()["mm_768_128_512"]
    return dict(
        scope="synthetic BF16 dual projection and gate",
        device=base.GPU,
        torch=base.TORCH,
        assignment_verified=True,
        calls_per_graph=base.GRAPH_CALLS,
        preflight_graphs=1,
        graphs_per_group=GROUP_GRAPHS,
        precondition_ms=sustained.WARM_MS,
        target_ms=sustained.TIMED_MS,
        period_ms=sustained.PERIOD_MS,
        event_masks=sustained.MASKS.copy(),
        spec=dict(
            input=mm["a"],
            weights=[mm["b"], mm["b"]],
            out=mm["out"],
            flops=2 * mm["flops"],
            minimum_bytes=mm["minimum_bytes"] + 2 * 512 * 128,
        ),
    )


def totals(spec, windows):
    """Combine windows by work and duration. Each NVML snapshot has equal weight."""
    samples = [s for w in windows for s in w["samples"]]
    row = {
        key: sum(w[key] for w in windows)
        for key in ("calls", "cuda_ms", "wall_ms", "energy_mj", "energy_ms")
    }
    row.update(
        groups=row["calls"] // (GROUP_GRAPHS * base.GRAPH_CALLS),
        logical_flops=row["calls"] * spec["flops"],
        sample_count=len(samples),
        limit_w=samples[0]["limit_w"],
        mean_sm_mhz=fmean(s["sm_mhz"] for s in samples),
        mean_activity_pct=fmean(s["activity_pct"] for s in samples),
        mean_memory_activity_pct=fmean(s["memory_activity_pct"] for s in samples),
        clock_event_counts={
            key: sum(w["clock_event_counts"][key] for w in windows)
            for key in sustained.MASKS
        },
        **base.rates(spec, row),
    )
    return row


def report(windows):
    row = metadata()
    combined = {
        name: totals(row["spec"], [w for w in windows if w["case"] == name])
        for name in NAMES
    }
    ratio = combined["control"]["ms_per_call"] / combined["fused"]["ms_per_call"]
    return dict(row, windows=windows, totals=combined, speedup=ratio)


def validate(row):
    """Rebuild every fixed field, sample-derived statistic and ABBA aggregate."""
    require(type(row) is dict and type(row.get("windows")) is list)
    spec = metadata()["spec"]
    windows = []
    # Use the original timing gates with the same group size as acquisition.
    with patch.object(base, "GROUP_GRAPHS", GROUP_GRAPHS):
        for name, w in zip(ORDER, row["windows"], strict=True):
            timed = base.duration(w, sustained.TIMED_MS)
            warm = base.duration(w.get("precondition"), sustained.WARM_MS)
            samples = w.get("samples")
            sustained.check_samples(samples)
            limit = samples[0]["limit_w"]
            if windows:
                require(limit == windows[0]["samples"][0]["limit_w"])
            rebuilt = sustained.result(name, spec, warm, timed, samples)
            require(0 < rebuilt["watts"] <= 1.2 * limit)
            windows.append(rebuilt)
    require(
        json.dumps(row, sort_keys=True, allow_nan=False)
        == json.dumps(report(windows), sort_keys=True)
    )


def measure(stream, call_control, call_fused):
    """Run after short parity passes, inside no_grad on the current side stream."""
    import pynvml as nv
    import torch

    require(
        not torch.is_grad_enabled()
        and torch.__version__ == base.TORCH
        and torch.cuda.get_device_name() == base.GPU
        and torch.cuda.get_device_capability() == (9, 0)
        and stream == torch.cuda.current_stream()
        and stream != torch.cuda.default_stream()
    )
    nv.nvmlInit()
    try:
        device = base.assigned(
            nv, torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
        )
        graphs = {}
        for name, call in zip(NAMES, (call_control, call_fused), strict=True):
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(base.GRAPH_CALLS):
                    call()
            graph.replay()
            graphs[name] = graph
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for event in events:
            event.record()
        stream.synchronize()
        spec = metadata()["spec"]
        # Isolated one-device probe. A 128-forward group could exceed the
        # 125 ms NVML offset allowance. Restore the original setting on exit.
        with patch.object(base, "GROUP_GRAPHS", GROUP_GRAPHS):
            windows = [
                sustained.window(name, spec, graphs[name], events, nv, device)
                for name in ORDER
            ]
        row = report(windows)
        validate(row)
        return row
    finally:
        nv.nvmlShutdown()
