"""Compare private replays, optionally stabilizing the first input reduction."""

import json
import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path

STATE = ("online", "buffers", "ema", "optimizer", "scheduler", "grad_manager")
DRAW = ("cpu", "device", "rng")
ROLES = ("control", "repeat")
RECHECK_ROLES = (*ROLES, "recheck")
WORLD = 8
STEPS = range(6, 11)


def require(ok):
    if not ok:
        raise ValueError("Invalid replay entry evidence")


def validate(record, rank):
    require(
        type(record) is dict
        and record.keys() == {"rank", "state", "draws"}
        and type(rank) is int
        and rank in range(WORLD)
        and type(record["rank"]) is int
        and record["rank"] == rank
        and type(record["state"]) is dict
        and record["state"].keys() == set(STATE)
        and type(record["draws"]) is list
        and len(record["draws"]) == len(STEPS)
    )

    def fingerprint(value, name):
        require(
            type(value) is dict
            and value.keys() == {"sha256", "tensors", "nbytes"}
            and type(value["sha256"]) is str
            and re.fullmatch(r"[0-9a-f]{64}", value["sha256"])
            and type(value["tensors"]) is int
            and value["tensors"] >= 0
            and type(value["nbytes"]) is int
            and value["nbytes"] >= 0
            and (
                name in ("buffers", "scheduler", "grad_manager")
                or (value["tensors"] > 0 and value["nbytes"] > 0)
            )
        )

    for name in STATE:
        fingerprint(record["state"][name], name)
    for step, row in zip(STEPS, record["draws"], strict=True):
        require(
            type(row) is dict
            and row.keys() == {*DRAW, "step"}
            and type(row["step"]) is int
            and row["step"] == step
        )
        for name in DRAW:
            fingerprint(row[name], name)
    return record


def run(path):
    from scripts.openbind import pilot_rank
    from scripts.openbind.profiling import rank_clock_entry

    root = Path(os.environ["ROOT"])
    rank = int(os.environ["SLURM_PROCID"])
    role = os.environ["ROLE"]
    job = os.environ["SLURM_JOB_ID"]
    folder = root / "entry" / role
    mode = (root / "selection").read_text().strip()
    require(
        root.is_absolute()
        and root.resolve(strict=True) == root
        and role in (RECHECK_ROLES if mode == "restart-recheck" else ROLES)
        and mode
        in (
            "entry",
            "resume",
            "boundary",
            "reduce",
            "stable",
            "restart",
            "restart-recheck",
        )
        and folder.is_dir()
        and folder.resolve(strict=True) == folder
        and re.fullmatch(r"[1-9][0-9]*", job)
        and rank in range(WORLD)
        and os.environ["SLURM_NTASKS"] == str(WORLD)
        and path.resolve(strict=True)
        == root / role / "runs" / f"replay-cueq-384-{job}" / "runner.yaml"
        and not os.getenv("OF3_CLOCK")
        and not os.getenv("OF3_CLOCK_DETAIL")
    )
    reduce = mode == "reduce"
    stable = mode == "stable"
    boundary = mode == "boundary" or reduce or stable
    targets = {}
    for name, enabled in (
        ("boundary", boundary),
        ("reduce", reduce),
        ("stable", stable),
    ):
        if not enabled:
            continue
        target = root / name / role / f"rank-{rank}.json"
        require(
            target.parent.is_dir()
            and target.parent.resolve(strict=True) == target.parent
            and not os.path.lexists(target)
            and not os.path.lexists(folder / target.name)
        )
        targets[name] = target
    restart = None
    if mode in ("resume", "restart", "restart-recheck"):
        from scripts.openbind.profiling import rank_clock_resume

        restart = rank_clock_resume.Restart(root, role, rank)
    publication = nullcontext()
    if mode in ("restart", "restart-recheck"):
        from scripts.openbind.profiling import rank_clock_publication

        publication = rank_clock_publication.observe(path, selection=mode)
    with (
        publication,
        rank_clock_entry.observe(
            rank, restart=restart, boundary=boundary, reduce=reduce, stable=stable
        ) as probe,
    ):
        pilot_rank.main(path)
    result = validate(probe.result(), rank)
    receipts = {}
    if boundary:
        receipts["boundary"] = dict(
            rank=rank, step=STEPS.start, fingerprints=probe.boundary_result()
        )
        captured = _validate_boundary(receipts["boundary"], rank)
        if reduce or stable:
            proof = probe.stable_result() if stable else probe.reduce_result()
            receipts[mode] = dict(rank=rank, proof=proof)
            _link(captured, _validate_reduce(receipts[mode], rank, stable=stable))
    for name, target in targets.items():
        with target.open("x") as stream:
            json.dump(receipts[name], stream, allow_nan=False)
    if restart is not None:
        restart.publish()
    with (folder / f"rank-{rank}.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False)


def _unique(items):
    result = dict(items)
    require(len(items) == len(result))
    return result


def _records(folder, validator, roles=ROLES):
    ranks = range(WORLD)
    paths = [[folder / role / f"rank-{rank}.json" for rank in ranks] for role in roles]
    require(
        set(folder.iterdir()) == {folder / role for role in roles}
        and all(
            set((folder / role).iterdir()) == set(files)
            for role, files in zip(roles, paths, strict=True)
        )
    )
    seen = set()

    def read(path, rank):
        require(path.is_file() and path.resolve(strict=True) == path)
        st = path.stat()
        identity = (st.st_dev, st.st_ino)
        require(0 < st.st_size <= 16384 and identity not in seen)
        seen.add(identity)
        return validator(json.loads(path.read_bytes(), object_pairs_hook=_unique), rank)

    return [[read(path, rank) for rank, path in enumerate(files)] for files in paths]


def _summary(pairs):
    pairs = list(pairs)
    return dict(
        compared=len(pairs),
        mismatches=[where for where, left, right in pairs if left != right],
        tensors=[sum(p[i]["tensors"] for p in pairs) for i in (1, 2)],
        nbytes=[sum(p[i]["nbytes"] for p in pairs) for i in (1, 2)],
    )


def _validate_boundary(row, rank):
    from scripts.openbind.profiling import rank_clock_boundary

    require(
        type(row) is dict
        and row.keys() == {"rank", "step", "fingerprints"}
        and type(row["rank"]) is int
        and row["rank"] == rank
        and type(row["step"]) is int
        and row["step"] == STEPS.start
    )
    return rank_clock_boundary.validate(row["fingerprints"])


def _boundary_summary(first, second):
    """Compare like ranks at the first forward, keeping all digests private."""
    from scripts.openbind.profiling import rank_clock_boundary

    values = {
        key: _summary(
            (rank, first[rank][key], second[rank][key]) for rank in range(WORLD)
        )
        for key in rank_clock_boundary.KEYS
    }
    return dict(
        step=STEPS.start,
        all_equal=all(not group["mismatches"] for group in values.values()),
        values=values,
    )


def compare_boundary(folder):
    return _boundary_summary(*_records(folder, _validate_boundary))


def _validate_reduce(row, rank, *, stable=False):
    if stable:
        from scripts.openbind.profiling import rank_clock_stable as verifier
    else:
        from scripts.openbind.profiling import rank_clock_reduce as verifier

    require(
        type(row) is dict
        and row.keys() == {"rank", "proof"}
        and type(row["rank"]) is int
        and row["rank"] == rank
    )
    return verifier.validate(row["proof"])


def _link(captured, proof):
    require(captured["linear_q"]["nbytes"] == proof["atoms"] * 384 * 4)


def compare_reduce(root, *, stable=False):
    """Check each private reduction against its own first-forward projection.

    Stable mode counts the single live call only. In the detached diagnostic
    each mode has seven comparisons with its first replay and eight with the
    live result per rank. Between compares the first replay of each mode.
    """
    require(type(stable) is bool)
    mode = "stable" if stable else "reduce"
    boundaries = _records(root / "boundary", _validate_boundary)
    proofs = _records(
        root / mode, lambda row, rank: _validate_reduce(row, rank, stable=stable)
    )
    summary = dict(step=STEPS.start, paired_ranks=WORLD)
    groups = ()
    if not stable:
        from scripts.openbind.profiling import rank_clock_reduce as reduction

        summary["repeats"] = reduction.REPEATS
        groups = (*reduction.MODES, "between")
    for a, b in zip(*proofs, strict=True):
        require(a["atoms"] == b["atoms"])
    for role, captures, rows in zip(ROLES, boundaries, proofs, strict=True):
        for captured, row in zip(captures, rows, strict=True):
            _link(captured, row)
        totals = {
            key: sum(row[key] for row in rows)
            for key in ("calls", "atoms", "scatter_calls")
        }
        for group in groups:
            totals[group] = {
                key: sum(row[group][key] for row in rows) for key in rows[0][group]
            }
        summary[role] = totals
    return {"boundary": _boundary_summary(*boundaries), mode: summary}


def compare(folder, *, recheck=False):
    """Expose counts and mismatch locations only. Digests remain on the stage."""
    ranks = range(WORLD)
    first, second, *last = _records(
        folder, validate, RECHECK_ROLES if recheck else ROLES
    )
    if recheck:
        require(first == second == last[0])

    state = {
        key: _summary(
            (rank, first[rank]["state"][key], second[rank]["state"][key])
            for rank in ranks
        )
        for key in STATE
    }
    inputs = {
        key: _summary(
            (
                dict(rank=rank, step=step),
                first[rank]["draws"][i][key],
                second[rank]["draws"][i][key],
            )
            for i, step in enumerate(STEPS)
            for rank in ranks
        )
        for key in DRAW
    }
    return dict(
        state=state,
        draws=inputs,
        **({"recheck_equal": True} if recheck else {}),
        all_equal=all(not d["mismatches"] for d in (*state.values(), *inputs.values())),
    )


if __name__ == "__main__":
    require(len(sys.argv) == 2)
    run(Path(sys.argv[1]))
