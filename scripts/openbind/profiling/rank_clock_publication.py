"""Measure checkpoint storage in fresh private five-step replays."""

import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

ROLES = ("control", "repeat")
WORLD = 8


def require(value):
    if not value:
        raise ValueError("Invalid paired publication evidence")


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs))
    return data


@contextmanager
def observe(path, *, selection):
    """Guard one private save from either the publication or restart wrapper."""
    from scripts.openbind.profiling import rank_clock_publish as probe

    root = Path(os.environ["ROOT"])
    role = os.environ["ROLE"]
    rank = int(os.environ["SLURM_PROCID"])
    trial = role == "repeat"
    job = os.environ["SLURM_JOB_ID"]
    folder = root / "publish" / role
    run_dir = root / role / "runs" / f"replay-cueq-384-{job}"
    require(
        root.is_absolute()
        and root.resolve(strict=True) == root
        and selection in ("publish", "restart", "restart-recheck")
        and (root / "selection").read_text().strip() == selection
        and (role in ROLES or (selection == "restart-recheck" and role == "recheck"))
        and rank in range(WORLD)
        and os.environ["SLURM_NTASKS"] == "8"
        and os.environ["SLURM_JOB_NUM_NODES"] == "1"
        and re.fullmatch(r"[1-9][0-9]*", job)
        and folder.is_dir()
        and folder.resolve(strict=True) == folder
        and path.resolve(strict=True) == run_dir / "runner.yaml"
        and not os.getenv("OF3_CLOCK")
        and not os.getenv("OF3_CLOCK_DETAIL")
    )
    dest = folder / f"rank-{rank}.json"
    require(not os.path.lexists(dest))
    with probe.observe(rank, trial, run_dir) as clock:
        yield
    row = probe.validate(clock.result(), rank, trial)
    with dest.open("x") as f:
        json.dump(row, f, allow_nan=False)


def run(path):
    from scripts.openbind import pilot_rank

    with observe(path, selection="publish"):
        pilot_rank.main(path)


def compare(root, control, repeat, recheck=None):
    from scripts.openbind.profiling import rank_clock_publish as probe

    folder = root / "publish"
    checkpoints = dict(control=control, repeat=repeat)
    if recheck is not None:
        checkpoints["recheck"] = recheck
    require(set(folder.iterdir()) == {folder / role for role in checkpoints})
    seen = set()
    summary = {}
    for role, checkpoint in checkpoints.items():
        arm = folder / role
        paths = [arm / f"rank-{rank}.json" for rank in range(WORLD)]
        require(set(arm.iterdir()) == set(paths) and checkpoint.name == "1-10.ckpt")
        rows = []
        for rank, path in enumerate(paths):
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            require(
                path.is_file()
                and path.resolve(strict=True) == path
                and 0 < stat.st_size <= 4096
                and identity not in seen
            )
            seen.add(identity)
            row = json.loads(path.read_bytes(), object_pairs_hook=unique)
            rows.append(probe.validate(row, rank, role == "repeat"))
        require(rows[0]["bytes"] == checkpoint.stat().st_size)
        summary[role] = rows
    return summary


if __name__ == "__main__":
    require(len(sys.argv) == 2)
    run(Path(sys.argv[1]))
