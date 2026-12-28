"""Reconcile the control-first seed-43 overlap pair and its allocation clocks.

Stream --emit CAMPAIGN ORIGINAL_JOB TILES_JOB to PYTHONPATH=candidate/src
python3 -BS - inside the campaign. After saving tpf-overlap-seed43-768-pair.json,
pass those rows to --check or --report with the same arguments. Save the
checked rows as tpf-overlap-seed43-768-clock.json.
"""

import argparse
import json
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.openbind.profiling import tpf_dual_clock as dual
from scripts.openbind.profiling import tpf_overlap_clock as prior
from scripts.openbind.profiling import tpf_overlap_pair as pair
from scripts.openbind.profiling import tpf_overlap_seed_stage as stage
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

STEM = "tpf-overlap-seed43-768"
ROOT = dual.clock.ROOT


def snapshot():
    """Reconstruct the independent audited checkout without either job's files."""
    with TemporaryDirectory() as tmp:
        plan = stage.build(Path(tmp).resolve())
    require(
        plan["train_seed"] == 43
        and plan["parent_job"] == stage.PARENT == 9662
        and plan["audit384_job"] == 9634
        and plan["audit_job"] == 9635
        and plan["seed_receipt_sha256"] == stage.DIGEST
        and plan["manifests"]["candidate/helpers"] == stage.HELPERS
        and plan["jobs"] == [["candidate", key, "off"] for key in stage.KEYS]
    )
    return dict(
        plan=stage.PLAN,
        helpers=stage.HELPERS,
        text=plan["tpf_joint_text"],
        prebuild=stage.PREBUILD,
    )


def _binding(campaign, ids):
    dual._request(campaign, ids, seed43=True)
    require(10059 < ids[0] < ids[1] < 10**9)
    pins = snapshot()
    return pins, dual._calibration(pins["text"])


def emit(campaign, ids):
    # Reverse the ledger, attempt lookup and allocation window together. The
    # shared collector already reports rows in logical control/trial order.
    with patch.object(prior, "_binding", _binding):
        source = dual._control_first(prior.emit(campaign, ids))
    compile(source, "overlap-seed-clock", "exec")
    return source


@contextmanager
def _reader(ids):
    """Keep the concurrent clock checks and use the seed-specific timing proof."""
    from scripts.openbind.profiling import tpf_overlap_seed as training

    def timing(record, jobs):
        return training.validate(record, *jobs)

    check = partial(dual.clock.validate_rows, reference_job=ids[0], tokens=820614)
    with (
        patch.multiple(prior, _binding=_binding, STEM=STEM),
        patch.object(pair, "validate", timing),
        patch.object(dual.clock, "validate_rows", check),
    ):
        yield


def validate(data, campaign, ids, root=ROOT):
    with _reader(ids):
        return prior.validate(data, campaign, ids, root)


def report(data, campaign, ids, root=ROOT):
    with _reader(ids):
        text = prior.report(data, campaign, ids, root)
    return replace_once(
        text,
        "The trial ran first on eight H100s with training seed 42.",
        "The installed control ran first on eight H100s with training seed 43 "
        "from parent 9662.",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("emit", "check", "report"):
        mode.add_argument("--" + action, action="store_true")
    cli.add_argument("campaign")
    cli.add_argument("jobs", type=int, nargs=2)
    args = cli.parse_args()
    if args.emit:
        print(emit(args.campaign, args.jobs))
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.report:
        print(report(data, args.campaign, args.jobs, ROOT))
    else:
        checked = validate(data, args.campaign, args.jobs, ROOT)
        print(json.dumps(checked, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
