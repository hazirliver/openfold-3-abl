"""Check the five live ordered-addition updates on sixteen ranks.

Run with ATTEMPT for a numeric summary or --check to validate one on stdin.
The caller separately binds the attempt to the staged job and training prefix.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

_FIXED = dict(
    proofs=80,
    eligible=80,
    positions=24,
    sampled=160,
    bf16_hooks=320,
    rng_checks=160,
    forward=1920,
    recompute=1920,
    exact_tensors=3360,  # Three primary pairs, seven tensors, 160 samples.
)
_MISSES = ("disabled_output_mismatches", "disabled_q_mismatches")


def positions(rank, step):
    """Observe the first call and rotate over the other 23 across both nodes."""
    if not (
        type(rank) is int
        and rank in range(16)
        and type(step) is int
        and step in range(201, 206)
    ):
        raise ValueError("Invalid ordered addition rank or step")
    return 1, 2 + ((step - 201) * 16 + rank) % 23


def _unique(items):
    row = dict(items)
    if len(row) != len(items):
        raise ValueError("Duplicate ordered addition receipt field")
    return row


def validate(summary):
    """Reject incomplete primary comparisons. The disabled control may match."""
    if not (
        type(summary) is dict
        and summary.keys()
        == _FIXED.keys()
        | {*_MISSES, "disabled_q_max_relative_l2", "peak_allocated_bytes"}
        and all(type(summary[k]) is int and summary[k] == v for k, v in _FIXED.items())
        and all(type(summary[k]) is int and 0 <= summary[k] <= 160 for k in _MISSES)
        and type(summary["peak_allocated_bytes"]) is int
        and 0 < summary["peak_allocated_bytes"] <= 80 * 2**30
        and type(summary["disabled_q_max_relative_l2"]) is float
        and math.isfinite(summary["disabled_q_max_relative_l2"])
        and summary["disabled_q_max_relative_l2"] >= 0
        and (
            summary["disabled_q_mismatches"]
            or not summary["disabled_q_max_relative_l2"]
        )
    ):
        raise ValueError("Inconsistent ordered addition totals")
    return summary


def _files(attempt):
    root = Path(attempt).absolute()
    ranks = [root / f"rank-{r}" for r in range(16)]
    paths = [folder / "adds-checks.json" for folder in ranks]
    prefixes = (
        "adds-",
        "bmm-",
        "residual-",
        "gate-",
        "head-",
        "slot-",
        "joint-",
        "overlap-",
    )
    if (
        any(p.is_symlink() for p in (root, *root.parents))
        or set(root.glob("rank-*")) != set(ranks)
        or any(p.is_symlink() or not p.is_dir() for p in ranks)
        or {
            p
            for folder in ranks
            for p in folder.iterdir()
            if p.name.startswith(prefixes)
            or (p.name.endswith("-checks.json") and p.name != "update-checks.json")
        }
        != set(paths)
        or any(
            p.is_symlink()
            or not p.is_file()
            or p.stat().st_nlink != 1
            or p.stat().st_size > 1 << 20
            for p in paths
        )
    ):
        raise ValueError("Expected one independent addition receipt per rank")
    return paths


def collect(attempt):
    """Read rank files in numeric order and export only the checked totals."""
    from scripts.openbind.profiling import rerun

    rerun.adds_files(Path(rerun.__file__).parent, control=True)
    from scripts.openbind.profiling import verify_adds_control as control
    from scripts.openbind.profiling import verify_bias_adds

    proofs = []
    with patch.object(verify_bias_adds, "positions", positions):
        for rank, path in enumerate(_files(attempt)):
            rows = json.loads(path.read_bytes(), object_pairs_hook=_unique)
            if type(rows) is not list or len(rows) != 5:
                raise ValueError("Incomplete ordered addition window")
            for step, row in enumerate(rows, 201):
                if not (
                    type(row) is dict
                    and row.keys() == {"rank", "step", "proof"}
                    and type(row["rank"]) is type(row["step"]) is int
                    and (row["rank"], row["step"]) == (rank, step)
                ):
                    raise ValueError("Unexpected ordered addition rank or step")
                proof = control.validate(row["proof"], crop=768, rank=rank, step=step)
                if proof["eligible"] != 1 or not proof["peak_allocated_bytes"]:
                    raise ValueError("Missing live H100 parity")
                proofs.append(proof)

    disabled = [p["comparisons"]["disabled_live"] for p in proofs]
    totals = {
        key: sum(p[key] for p in proofs)
        for key in ("eligible", "sampled", "rng_checks", "forward", "recompute")
    }
    return validate(
        dict(
            **totals,
            proofs=len(proofs),
            positions=len({p[k] for p in proofs for k in ("first", "rotating")}),
            bf16_hooks=sum(
                (h["enabled"], h["dtype"]) == (1, 2)
                for p in proofs
                for rows in p["hooks"].values()
                for h in rows
            ),
            exact_tensors=sum(
                metric["exact"]
                for p in proofs
                for pair in control.PAIRS[:3]
                for metric in p["comparisons"][pair].values()
            ),
            disabled_output_mismatches=sum(2 - d["output"]["exact"] for d in disabled),
            disabled_q_mismatches=sum(2 - d["q"]["exact"] for d in disabled),
            disabled_q_max_relative_l2=max(d["q"]["relative_l2"] for d in disabled),
            peak_allocated_bytes=max(p["peak_allocated_bytes"] for p in proofs),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("attempt", nargs="?", type=Path)
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        summary = validate(json.load(sys.stdin, object_pairs_hook=_unique))
    else:
        summary = collect(args.attempt)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError):
        sys.exit("Invalid ordered addition proof")
