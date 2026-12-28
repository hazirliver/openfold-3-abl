"""Reconcile two-node ordered-addition activity against the 768 timing receipts.

After saving the timing and block receipts, pipe --emit repeat-XXXXXXXX into
PYTHONPATH=candidate/src python3 -BS - in that private campaign. Review the
export with --candidate-digest before binding MATRIX. Use --check and --report
with the same JSON on stdin after binding it.
"""

import argparse
import json
import re
import sys
from unittest.mock import patch

from scripts.openbind.profiling import adds16_pair_launch as launch
from scripts.openbind.profiling import index16_pair_power as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

STEM = "stack16-adds-768"
ROLES = ("original", "fused")
PLAN = "332c83eec97525a2825c0bcd4388a9e615eb3de59b750d3aa9f171696552cb39"
READER = "443928a2f3b2d459ebce4b3e45aa1859f1db8646c6f0a909e89318c8ec2a9393"
HELPERS, LAUNCHER = launch.HELPERS, launch.prep.PAIR_OUT
MATRIX = "13b2a38ea598b2358d059cacb617c8d7423254ee44efe3543b098282219db8f7"


def _receipts():
    from scripts.openbind.profiling import adds16_pair_check as timing

    paths = [base.card.ROOT / f"{STEM}-pair{s}.json" for s in ("", "-blocks")]
    require(all(p.resolve(strict=True) == p and p.is_file() for p in paths))
    pair, blocks = map(base.card.read, paths)
    jobs = tuple(pair[role]["job"] for role in ROLES)
    require(
        timing.ROLES == ROLES
        and pair["trial_first"] is True
        and pair["additions_smoke_job"] == 9953
        and all(type(job) is int for job in jobs)
        and 9953 < jobs[1] < jobs[0]
    )
    timing.validate(pair, jobs)
    base.paired_blocks.verify(blocks, pair)
    return pair, blocks


def _scope():
    """Reuse the seed-42, 16-rank board and timing checks in logical arm order."""
    pair, blocks = _receipts()
    return patch.multiple(
        base,
        STEM=STEM,
        JOBS=tuple(pair[role]["job"] for role in ROLES),
        ROLES=ROLES,
        PLAN=PLAN,
        READER=READER,
        MATRIX=MATRIX,
        _receipts=lambda: (pair, blocks),
    )


def emit(campaign):
    """Check both source snapshots, then read both arms from the same candidate."""
    require(re.fullmatch(r"repeat-[A-Za-z0-9]{8}", campaign))
    with _scope(), patch.object(base, "CAMPAIGN", campaign):
        code = base.emit()
    for old, new in (
        ("profiling/index16_pair.py", "profiling/adds16_pair.py"),
        ("import index16_pair as pair", "import adds16_pair as pair"),
        ("pair.side(key)", '"candidate"'),
        (
            '    verify(root / "plan.json", PLAN)',
            '    verify(root / "plan.json", PLAN)\n'
            f'    verify(root / "run_pair.sh", {LAUNCHER!r})',
        ),
        (
            '        verify(manifest, plan["manifests"][side + "/helpers"])',
            f'        require(plan["manifests"][side + "/helpers"] == {HELPERS!r})\n'
            '        verify(manifest, plan["manifests"][side + "/helpers"])',
        ),
    ):
        code = replace_once(code, old, new)
    return code


def check(data, *, candidate=False):
    with _scope():
        return base.check(data, candidate=candidate is True)


def report(data):
    with _scope():
        original, fused = base.JOBS
        text = base.report(data)
    for old, new in (
        ("two-node indexing", "ordered FP32 additions on two nodes"),
        (
            f"[Control {original} → indexed {fused}]({STEM}-pair.json) with",
            f"[Fused job {fused} ran before original {original}]({STEM}-pair.json). "
            "Columns read original → fused. Both ran with",
        ),
        ("Positive savings favor indexing.", "Positive savings favor fusion."),
    ):
        text = replace_once(text, old, new)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit", metavar="CAMPAIGN")
    for name in ("candidate-digest", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.emit is not None:
        print(emit(args.emit))
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.report:
        print(report(data))
    elif args.candidate_digest:
        print(check(data, candidate=True))
    else:
        check(data)
        print(json.dumps(data, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
