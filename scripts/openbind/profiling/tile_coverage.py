"""Passive, aggregate-only coverage of a two-sample mask. Validation needs no torch."""

TILES = (16, 32, 64, 128)
_ROWS = 512  # Aligned with tile boundaries. Bound temporary storage on tall inputs.


def _possible(n, side, tiles, covered):
    """Can these tiles consist of full squares, edge strips and one corner?"""
    full, rem = divmod(n, side)
    if not rem:
        return tiles <= full**2 and covered == tiles * side**2
    for corner in (0, 1):
        others = tiles - corner
        missing = others * side**2 + corner * rem**2 - covered
        strips, extra = divmod(missing, side * (side - rem))
        if not extra and 0 <= strips <= 2 * full and 0 <= others - strips <= full**2:
            return True
    return False


def validate(row, height):
    """Return the checked row or raise ValueError. Counts refer to unpadded entries."""
    counts = {"height", "active_0", "active_1", "active"}
    for side in TILES:
        counts.update((f"tiles_{side}", f"covered_{side}"))
    if (
        type(height) is not int
        or height <= 0
        or type(row) is not dict
        or row.keys() != counts | {"density"}
        or any(type(row[k]) is not int or row[k] < 0 for k in counts)
        or row["height"] != height
        or type(row["density"]) is not float
    ):
        raise ValueError("Invalid coverage fields")
    a, b, active = row["active_0"], row["active_1"], row["active"]
    if (
        not max(a, b) <= active <= min(a + b, height**2)
        or row["density"] != active / height**2
    ):
        raise ValueError("Invalid active counts or union density")
    prev_side, prev_tiles, prev_area = 1, active, active
    for side in TILES:
        tiles, area = row[f"tiles_{side}"], row[f"covered_{side}"]
        if (
            not tiles <= prev_tiles <= tiles * (side // prev_side) ** 2
            or not prev_area <= area <= height**2
            or not _possible(height, side, tiles, area)
        ):
            raise ValueError("Inconsistent tile geometry")
        prev_side, prev_tiles, prev_area = side, tiles, area
    return row


def _pool(torch, bits, side):
    h, w = bits.shape
    if h % side or w % side:
        bits = torch.nn.functional.pad(bits, (0, -w % side, 0, -h % side))
    return bits.reshape(bits.shape[0] // side, side, -1, side).any(dim=(1, 3))


def _band(torch, coefficient, mask):
    finite = torch.isfinite(coefficient).all().long()
    first, second = mask & coefficient.ne(0)
    union = first | second
    counts = [torch.count_nonzero(t) for t in (first, second, union)]
    return torch.stack([finite, *counts]), _pool(torch, union, TILES[0])


def observe(reference):
    """Count directed entries and occupied tiles in the union of both samples."""
    import torch

    if type(reference) is not tuple or len(reference) != 4:
        raise ValueError("Expected a four-item reference")
    coefficient, mask = reference[1:3]
    if (
        not isinstance(coefficient, torch.Tensor)
        or not isinstance(mask, torch.Tensor)
        or coefficient.ndim != 4
        or coefficient.dtype != torch.float32
        or mask.dtype != torch.bool
        or coefficient.layout != torch.strided
        or mask.layout != torch.strided
        or coefficient.requires_grad
        or coefficient.device != mask.device
        or coefficient.device.type not in ("cpu", "cuda")
    ):
        raise ValueError("Invalid coefficient or mask")
    n = coefficient.shape[-1]
    if n < 1 or coefficient.shape != (1, 1, n, n) or mask.shape != (1, 2, n, n):
        raise ValueError("Invalid coverage shapes")

    with torch.no_grad():
        bands, grids = [], []
        for start in range(0, n, _ROWS):
            rows = slice(start, start + _ROWS)
            counts, grid = _band(torch, coefficient[0, 0, rows], mask[0, :, rows])
            bands.append(counts)
            grids.append(grid)
        stats = [torch.stack(bands).sum(dim=0)]
        occupied = torch.cat(grids)
        for side in TILES:
            if side != TILES[0]:
                occupied = _pool(torch, occupied, 2)
            starts = torch.arange(occupied.shape[0], device=occupied.device) * side
            widths = (n - starts).clamp_max(side)
            covered = (occupied * widths[:, None] * widths).sum()
            stats.append(torch.stack([torch.count_nonzero(occupied), covered]))
        # Transfer only the fixed-size summary, with a single device sync.
        finite, a, b, active, *tiles = torch.cat(stats).tolist()
    if finite != len(bands):
        raise ValueError("Nonfinite coefficient")
    row = dict(height=n, active_0=a, active_1=b, active=active, density=active / n**2)
    for i, side in enumerate(TILES):
        row[f"tiles_{side}"], row[f"covered_{side}"] = tiles[2 * i : 2 * i + 2]
    return validate(row, n)
