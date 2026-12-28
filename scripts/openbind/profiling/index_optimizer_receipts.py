"""Check the nested optimizer receipts from the indexed and fused 768 smoke."""

import inspect


def validate(data):
    """Validate a compact export against the seed-42 schedule in job 9335."""
    fixed = dict(updates=40, sums=120, ema_fields=195600, resets=40, disabled_steps=7)
    if (
        type(data) is not dict
        or data.keys() != fixed.keys() | {"clipped", "disabled_masks", "clipped_masks"}
        or any(type(data[k]) is not int or data[k] != v for k, v in fixed.items())
    ):
        raise ValueError("Unexpected optimizer totals")
    for key, total in (
        ("disabled_masks", "disabled_steps"),
        ("clipped_masks", "clipped"),
    ):
        masks = data[key]
        if (
            type(masks) is not list
            or len(masks) != 5
            or any(type(m) is not int or not 0 <= m <= 255 for m in masks)
            or type(data[total]) is not int
            or sum(m.bit_count() for m in masks) != data[total]
        ):
            raise ValueError("Inconsistent optimizer rank masks")
    # All ranks contribute on 201. The next four steps each have a mix of
    # active and disabled confidence gradients. Clipping is observed separately.
    disabled = data["disabled_masks"]
    if disabled[0] or not all(0 < m < 255 for m in disabled[1:]):
        raise ValueError("Unexpected optimizer participation schedule")
    return data


def verify(attempt):
    """Read five live optimizer comparisons on each of eight ranks."""
    import json
    from pathlib import Path

    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate optimizer receipt field")
        return obj

    root = Path(attempt).absolute()
    paths = [root / f"rank-{rank}/update-checks.json" for rank in range(8)]
    if (
        sorted(root.glob("rank-*/update-checks.json")) != paths
        or any(root.glob("rank-*/optimizer-checks.json"))
        or any(root.glob("rank-*/receiver.json"))
        or any(not p.is_file() or p.resolve(strict=True) != p for p in paths)
    ):
        raise ValueError("Unexpected optimizer receipt files")

    # Check against the frozen per-update sizes independently of prefix.py.
    fixed = dict(
        exact=1,
        parameters=4147,
        elements=368293788,
        missing=0,
        reset=1,
        samples=8,
        reductions=3,
        zero=0,
        fields=4890,
        updated=4890,
        bytes=2286125420,
    )
    fields = fixed.keys() | {
        "rank",
        "step",
        "active",
        "disabled",
        "clipped",
        "sparse",
        "full",
    }
    result = dict(
        updates=0,
        sums=0,
        ema_fields=0,
        resets=0,
        disabled_steps=0,
        clipped=0,
        disabled_masks=[0] * 5,
        clipped_masks=[0] * 5,
    )
    for rank, path in enumerate(paths):
        pairs = json.loads(path.read_bytes(), object_pairs_hook=unique)
        if type(pairs) is not list or len(pairs) != 5:
            raise ValueError("Incomplete optimizer window")
        for index, pair in enumerate(pairs):
            step = 201 + index
            row = pair.get("optimizer") if type(pair) is dict else None
            sparse = 0 if step == 201 else 243
            if (
                type(row) is not dict
                or row.keys() != fields
                or any(type(v) is not int for v in row.values())
                or any(row[k] != v for k, v in fixed.items())
                or type(pair.get("rank")) is not int
                or type(pair.get("step")) is not int
                or not pair["rank"] == row["rank"] == rank
                or not pair["step"] == row["step"] == step
                or row["disabled"] not in (0, 243)
                or row["clipped"] not in (0, 1)
                or row["active"] + row["disabled"] != 4147
                or row["sparse"] != sparse
                or row["full"] != 4147 - sparse
            ):
                raise ValueError(f"Invalid optimizer receipt on rank {rank} at {step}")
            result["updates"] += row["exact"]
            result["sums"] += row["reductions"]
            result["ema_fields"] += row["updated"]
            result["resets"] += row["reset"]
            if row["disabled"]:
                result["disabled_steps"] += 1
                result["disabled_masks"][index] |= 1 << rank
            if row["clipped"]:
                result["clipped"] += 1
                result["clipped_masks"][index] |= 1 << rank
    return validate(result)


def emit():
    """Embed the same checks in a standalone read-only Python reader."""
    return inspect.getsource(validate) + "\n\n" + inspect.getsource(verify)
