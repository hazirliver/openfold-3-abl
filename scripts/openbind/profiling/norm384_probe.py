"""Gate the five-update 384 cuEq smoke on the public layouts and all gradients.

Use install(state, model, pair_smoke) instead of the ordinary pair and loop
observer selection. The existing trace callback closes the layout hooks after
batch zero and writes five backward receipts per rank. In the prefix postcheck
call finish(attempt, dispatch) alongside the existing input and schedule checks.

The native backward reference uses the candidate's saved statistics. This
check covers the ordered backward and does not prove stock forward parity.
"""

import json
from pathlib import Path

from scripts.openbind.profiling import graph_depth, pair_layout, rerun, verify_pair_grad

BLOCKS = {"msa": 4, "trunk": 48, "confidence": 4}
GRADS = {"input": 156, "weight": 156, "bias": 156}
LAYOUTS = {
    "dense/dense": 104,
    "dense/transposed": 0,
    "transposed/dense": 52,
    "transposed/transposed": 0,
}
DISPATCH = {
    rerun.NORM_CALL: 492,
    rerun.GRAD_CALL: 468,
    graph_depth.CLIP: 1,
    graph_depth.GRAPH: 20,
    "_cueq_triangle_attn": 376,
    "_cueq_triangle_mult": 328,
}
FIELDS = {
    "rank",
    "step",
    "crop",
    "first_only",
    "calls",
    "compared",
    "layouts",
    "compared_layouts",
    "requested",
    "checked",
    "finite",
    "relative_l2",
    "max_abs",
    "within_tolerance",
}


def require(ok):
    if not ok:
        raise ValueError("Incomplete 384 normalization evidence")


def install(state, model, pair_smoke):
    """Delegate setup to trace_rank without reimporting the launcher."""
    require(
        getattr(state, "update_checks", None) is None
        and not any(
            hasattr(state, k) for k in ("grad_probe", "pair_layout", "loop_checks")
        )
    )
    try:
        pair_smoke(state, model, dict(experiment="pair-grad", crop=384))
        probe = state.grad_probe
        require(
            type(probe.rank) is int
            and probe.rank in range(8)
            and probe.first_only is False
            and state.update_checks == []
            and hasattr(state, "pair_layout") == (probe.rank == 0)
            and (probe.rank != 0 or state.layout_crop == 384)
        )
    except BaseException:
        for k in ("grad_probe", "pair_layout"):
            if hasattr(state, k):
                getattr(state, k).remove()
        raise


def _layout(receipt, dispatch):
    """Check the first recycle, the differentiable pass and checkpoint replay.

    Public normalization calls complete even when a later module exits early.
    Match all 30 observed edges, allowing the storage stride on the singleton
    batch dimension to vary. Ignore unrelated update output layouts.
    """
    require(
        type(dispatch) is dict
        and all(type(v) is int and v >= 0 for v in dispatch.values())
        and all(dispatch.get(k) == v for k, v in DISPATCH.items())
        and not any(
            v
            for k, v in dispatch.items()
            if k not in DISPATCH and k not in ("_attention", "_combine_projections")
        )
    )
    total = pair_layout.validate(receipt, 384)
    require(total == dispatch[rerun.NORM_CALL] and receipt["blocks"] == BLOCKS)
    expected = {}
    for family, n in BLOCKS.items():
        confidence = family == "confidence"
        for grad in (1,) if confidence else (0, 1):
            for site in ("tri_att_start", "tri_att_end", "pair_transition"):
                for edge in ("in", "out"):
                    transposed = site == "tri_att_end" and edge == "in"
                    stride = (128, 384 * 128, 1) if transposed else (384 * 128, 128, 1)
                    expected[family, site + ".layer_norm", edge, grad] = (
                        "float32" if confidence else "bfloat16",
                        stride,
                        n * (1 + grad),
                    )
    bf16 = swapped = 0
    for r in receipt["records"]:
        if not r["site"].endswith(".layer_norm"):
            continue
        key = r["family"], r["site"], r["edge"], r["grad_enabled"]
        require(
            expected.pop(key, None) == (r["dtype"], tuple(r["stride"][1:]), r["count"])
        )
        if r["edge"] == "in" and r["dtype"] == "bfloat16":
            bf16 += r["count"]
            if r["site"] == "tri_att_end.layer_norm":
                swapped += r["count"]
    require(not expected and bf16 == dispatch[rerun.GRAD_CALL] and swapped == 156)
    return dict(
        norm_calls=total,
        ordered_bf16=bf16,
        fp32=total - bf16,
        bf16_dense=bf16 - swapped,
        bf16_transposed=swapped,
        graph_replays=dispatch[graph_depth.GRAPH],
        clip=dispatch[graph_depth.CLIP],
        cueq_attention=dispatch["_cueq_triangle_attn"],
        cueq_multiplication=dispatch["_cueq_triangle_mult"],
    )


def validate(layout, checks, dispatch):
    """Return anonymous maxima and counts from rank-ordered raw receipts."""
    first_batch = _layout(layout, dispatch)
    require(type(checks) is list and len(checks) == 8)
    rows = []
    for rank, group in enumerate(checks):
        require(verify_pair_grad.validate(group, rank) == 5 * 156)
        for r in group:
            require(
                r.keys() == FIELDS
                and r["crop"] == 384
                and r["checked"] == r["requested"] == GRADS
                and r["layouts"] == LAYOUTS
                and r["relative_l2"]["input"] == r["max_abs"]["input"] == 0
            )
        rows.extend(group)
    return dict(
        crop=384,
        ranks=len(checks),
        first=201,
        last=205,
        rank_updates=len(rows),
        calls_per_rank_update=156,
        compared=sum(r["compared"] for r in rows),
        checked={k: sum(r["checked"][k] for r in rows) for k in GRADS},
        layouts={k: sum(r["layouts"][k] for r in rows) for k in LAYOUTS},
        relative_l2={k: max(r["relative_l2"][k] for r in rows) for k in GRADS},
        max_abs={k: max(r["max_abs"][k] for r in rows) for k in GRADS},
        first_batch=first_batch,
    )


def _unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs))
    return data


def finish(attempt, dispatch):
    """Read the existing rank receipts only after every rank has finished."""
    attempt = Path(attempt)

    def read(name, ranks):
        files = [attempt / f"rank-{r}" / name for r in ranks]
        require(
            sorted(attempt.glob("rank-*/" + name)) == files
            and all(
                p.is_file() and not p.is_symlink() and not p.parent.is_symlink()
                for p in files
            )
        )
        return [
            json.loads(path.read_bytes(), object_pairs_hook=_unique) for path in files
        ]

    (layout,) = read("pair-layout.json", range(1))
    return validate(layout, read("update-checks.json", range(8)), dispatch)
