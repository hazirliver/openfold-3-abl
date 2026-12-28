"""Report nominal dense pair-block matrix work for archived H100 training suites.

Pass suite directories, comparison.json files or individual run summaries.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

CAVEATS = """
The denominator is end-to-end wall time over updates 221–400, including waits.
The numerator uses padded crop lengths and counts a multiply-add twice. It
includes both triangle orientations, projections, gates and the pair transition.
It excludes checkpoint replay, implementation-specific work, scalar operations,
single and MSA tracks, outer-product mean, diffusion, losses and optimization.
This is a partial model workload. It cannot measure executed FLOPs, Tensor Core
utilization, or how much of a padded crop contributed to the loss.

Only arms with their own verified recycle fingerprint are reported. The older
scaling suites retain the native summary only.
"""

# Frozen draws keep this offline reader independent of NumPy. Reproduce with
# np.random.default_rng(seed).integers(0, 4, 400).tolist()[200:] per the
# synchronized generator in projects/of3_all_atom/model.py:77,652–663.
# Validate the entire 200-update continuation *before* dropping the warmup.
SCHEDULES = {
    42: (
        "13121133131231210013012021322013031221120202203130"
        "01012020023013321122100311130011211302213131223110"
        "13032012102201022233102330000221131331032122313300"
        "20113303023303021103121130221103300003302012230011"
    ),
    43: (
        "31133331221020333331112121020312232321032231020322"
        "11031202332302312010311003103001020030133233201330"
        "32130020322112323332331303012003311320000131003301"
        "10001032230201333120113000102121321312333302302033"
    ),
}


def block_flops(n, c, d):
    """Forward matrix products in core/model/latent/base_blocks.py::PairBlock.

    Each orientation computes two attention products and one multiplication
    contraction. Each projection acts on N² rows. primitives/attention.py
    projects Q, K, V, gate and output, and layers/triangular_attention.py
    projects four bias heads. layers/triangular_multiplicative_update.py uses
    four input and two output projections. layers/transition.py::SwiGLUTransition
    has two C→dC projections and one dC→C projection. All heads together span C.
    """
    attention = 4 * c * n**3 + 2 * n**2 * (5 * c**2 + 4 * c)
    multiply = 2 * c * n**3 + 2 * n**2 * 6 * c**2
    transition = 2 * n**2 * 3 * d * c**2
    return 2 * (attention + multiply) + transition


def pair_flops(crop, recycles):
    """Nominal matrix FLOPs per update on one GPU with one padded crop.

    projects/of3_all_atom/config/model_config.py:238–248,268–304,406–417
    specifies 4 MSA pair blocks, 48 trunk blocks, 2 per template and 4 in
    confidence. Four template slots are present in the archived runs. Only
    the last trunk pass has gradients (model.py:224–235). Count one forward
    and two adjoint products for each differentiated matrix product. Confidence
    runs once outside the recycle loop. Recomputing a forward earns no credit.
    """
    if type(crop) is not int or crop not in (384, 640, 768):
        raise ValueError("Expected a benchmark crop of 384, 640 or 768")
    if type(recycles) is not int or recycles not in range(4):
        raise ValueError("Expected 0–3 recycles")
    pair = block_flops(crop, 128, 4)
    template = block_flops(crop, 64, 2)
    trunk = (4 + 48) * pair + 4 * 2 * template
    return (recycles + 3) * trunk + 3 * 4 * pair


def timed_recycles(summary):
    """Match summarize.py::fingerprint, including update and rank ordering."""
    world = summary["world_size"]
    expected = summary.get("input_hashes", {}).get("recycles")
    if type(world) is not int or world <= 0:
        raise ValueError("Invalid H100 world size")
    for seed, digits in SCHEDULES.items():
        draws = list(map(int, digits))
        encoded = json.dumps([[r] * world for r in draws]).encode()
        if hashlib.sha256(encoded).hexdigest() == expected:
            return seed, draws[20:]
    raise ValueError("Unverified recycle schedule")


def rates(summary):
    """Compute per-GPU and global aggregate rates from a clean run summary."""
    match = re.fullmatch(r"compare-[a-z]+-(384|640|768)-[0-9]+", summary["run"])
    world = summary["world_size"]
    seconds = summary["timed_seconds"]
    if not (
        match
        and summary["complete"] is True
        and summary["finite"] is True
        and summary["distinct_devices"] == world
        and summary["start_step"] == 200
        and summary["end_step"] == 400
        and summary["updates"] == 200
        and summary["timed_updates"] == 180
        and summary["crops"] == 200 * world
        and math.isfinite(seconds)
        and seconds > 0
        and math.isclose(summary["seconds_per_update"], seconds / 180)
    ):
        raise ValueError("Expected a complete 200-update benchmark continuation")
    crop = int(match[1])
    seed, recycles = timed_recycles(summary)
    work = sum(pair_flops(crop, r) for r in recycles) / 1e12
    return dict(
        crop=crop,
        world_size=world,
        seed=seed,
        seconds_per_update=seconds / len(recycles),
        pair_tflop_per_update_per_gpu=work / len(recycles),
        pair_tflops_per_gpu=work / seconds,
        pair_tflops_global=work * world / seconds,
    )


def read(path):
    return json.loads(path.read_bytes())


def load(root):
    """Read a suite or one summary without importing the model or modifying it."""
    root = Path(root)
    if (root / "summary.json").is_file():
        root = root / "summary.json"
    if root.is_file():
        if root.name != "comparison.json":
            summary = read(root)
            return {summary["run"]: rates(summary)}
        root = root.parent
    report = read(root / "comparison.json")
    plan = report["plan"]
    world = plan.get("nodes", 1) * plan.get("per_node", 8)
    ledger = (root / "submission/ids").read_text().splitlines()
    runs = {
        (p.parents[2].name, p.parent.name): p
        for p in root.glob("*/runs/compare-*/summary.json")
    }
    # Older scaling exports have just the native summary. Never impute a
    # schedule for other arms from the native or a similar suite.
    native_only = not runs and "total" not in report["timings"]["native"][0]
    rows = {}
    for i, (side, key, mode) in enumerate(plan["jobs"]):
        if native_only and key != "native-1":
            continue
        arm, index = key.rsplit("-", 1)
        backend = plan["candidate_backend"] if arm == "candidate" else arm
        slot = ledger[i].split()
        if len(slot) != 3 or slot[:2] != [side, key] or mode != "off" or key in rows:
            raise ValueError("Expected one unprofiled job per arm and round")
        run = f"compare-{backend}-{plan['crop']}-{slot[2]}"
        path = root / "native-summary.json" if native_only else runs.get((side, run))
        if not path:
            raise ValueError(f"Missing run summary for {key}")
        summary = read(path)
        row = rates(summary)
        timing = report["timings"][arm][int(index) - 1]
        if not (
            summary["run"] == run
            and row["world_size"] == world
            and row["seed"] == plan.get("train_seed", 42)
            and math.isclose(row["seconds_per_update"], timing["seconds"])
        ):
            raise ValueError(f"Run summary disagrees with comparison for {key}")
        rows[key] = row
    expected = (
        {"native-1"}
        if native_only
        else {
            f"{arm}-{i}"
            for arm, rounds in report["timings"].items()
            for i in range(1, len(rounds) + 1)
        }
    )
    if not rows or set(rows) != expected:
        raise ValueError("Missing training evidence")
    return rows


def render(roots):
    lines = [
        "## Nominal pair-block matrix work · updates 221–400",
        "",
        "| Suite | Arm | Crop | GPUs | Seed | s/update | TFLOP/GPU/update | "
        "TFLOP/s/GPU | Total TFLOP/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for root in roots:
        path = Path(root)
        label = path.parent.name if path.is_file() else path.name
        for arm, row in load(root).items():
            lines.append(
                f"| {label} | {arm} | {row['crop']} | {row['world_size']} | "
                f"{row['seed']} | {row['seconds_per_update']:.4f} | "
                f"{row['pair_tflop_per_update_per_gpu']:.2f} | "
                f"{row['pair_tflops_per_gpu']:.2f} | {row['pair_tflops_global']:.2f} |"
            )
    return "\n".join([*lines, "", CAVEATS.strip(), ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    print(render(parser.parse_args().results), end="")
