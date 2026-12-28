"""Compare clipping for the trial-first seed-42 batched indexing repeat.

Save the verified pair and block receipts locally. Pipe --emit to
PYTHONPATH=candidate/src python3 -BS - in the completed campaign. Feed the
anonymous output to --check and then --report on the original checkout.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_batch_reverse as reverse
from scripts.openbind.profiling import stack_clip_check as clips
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

SPEC = card.REVERSE_INDEX
CAMPAIGN = "repeat-gPt0JyV5"


def emit():
    # Validate the actual plan and staged reader before binding the clip
    # collector. The reader restores logical arm order after checking the ledger.
    require(SPEC.jobs == (9874, 9873) and SPEC.roles == ("control", "indexed"))
    with tempfile.TemporaryDirectory() as tmp:
        folder = reverse.stage(Path(tmp).resolve() / "trial")
        reverse.launch(folder, "worker-6")
    script = clips.emit(SPEC)
    for old, new in (
        (reverse.original.PLAN, reverse.PLAN),
        (reverse.trial.HELPERS, reverse.HELPERS),
        (reverse.trial.REPORT, reverse.REPORT),
    ):
        script = replace_once(script, old, new)
    reader = "candidate/src/scripts/openbind/profiling/" + reverse.trial.READER
    guard = f"verified('plan.json', {reverse.PLAN!r})"
    script = replace_once(
        script,
        guard,
        f"require(Path.cwd().name == {CAMPAIGN!r}, 'Wrong campaign')\n"
        f"{guard}\nverified('baseline/preflight/helpers', {reverse.HELPERS!r})",
    )
    entry = "from scripts.openbind.profiling import stack_index_pair as pair"
    script = replace_once(
        script,
        entry,
        entry
        + f"\nrequire(Path(pair.__file__).resolve() == Path({reader!r}).absolute(), "
        "'Wrong indexing reader')",
    )
    compile(script, "index-reverse-clip", "exec")
    return script


def check(row):
    record = clips.timing(SPEC)
    require(
        all(
            record[k]["preclip"]["threshold"] == clips.variation.CAP for k in SPEC.roles
        )
    )
    return clips.check(SPEC, row)


def report(row):
    check(row)
    first = card.INDEX_BATCH
    prior = clips.check(first, card.read(card.ROOT / f"{first.panel}-clip.json"))
    base = clips.report(SPEC, row)
    title, body = base.split("\n\n", 1)
    control, indexed = SPEC.jobs
    return (
        f"{title} · indexed trial first\n\n"
        f"Job {indexed} ran before control {control}. Both seed-42 comparisons "
        "read control → indexed. The "
        f"[control-first pair]({first.panel}-clip.md) had "
        f"{prior['clip_disagreements']} clipping disagreements and this repeat had "
        f"{row['clip_disagreements']}. The two comparisons alone cannot isolate "
        "the effect of run order.\n\n" + body
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("emit", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.emit:
        print(emit())
        return
    row = json.load(sys.stdin, object_pairs_hook=unique)
    print(
        report(row)
        if args.report
        else json.dumps(check(row), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
