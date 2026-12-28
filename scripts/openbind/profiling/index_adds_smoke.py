"""Rehearse a five-update fused-addition check on the 9721 indexing prefix.

Use worker-N for a private dry rehearsal. The existing indexing launcher owns
the one-host checks and 15-minute cap. Pipe --emit to the staged reader with
PYTHONPATH=candidate/src python3 -BS - JOB, then use --validate JOB locally.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_smoke_probe as probe
from scripts.openbind.profiling import index_batch_clock, rerun, stack_adds_pair
from scripts.openbind.profiling import index_batch_live as live
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

RUNNER = "1cf4604e82b8ca6d2cd93fe67fa040b73844f3cf9f4ffb842fb1ece001fdf386"
PREFIX = "d6962ac6c359a9eb45658a318739c7ae834c90168edba8c0118da82fb43507c4"
PROBE = "afd9a917ef8a8437e4468512762af66e26febda16a95e8f4196ef9ae6737610d"
HELPERS = "8e427df252f43daf835a88f23b66e46c164816c0931426d35dab9dfd2e55021a"
EXTRA = {"adds_fast.py": stack_adds_pair.FAST, "index_adds_smoke_probe.py": PROBE}
FIELDS = dict(
    index_adds_sha256=PROBE,
    adds_fast_sha256=stack_adds_pair.FAST,
    **{k + "_sha256": pin for k, (_, pin) in rerun.adds_helpers(True).items()},
)
command = live.command


def prior():
    index_batch_clock.prior()
    archive = rerun.ROOT / "docs/research/profiling/hopper-20261225"
    control = archive / "bias-adds-768-control.json"
    require(control.resolve(strict=True) == control)
    receipt = json.loads(control.read_bytes(), object_pairs_hook=unique)
    require(
        receipt["job"] == 9513
        and probe.digest(receipt["proofs"]) == stack_adds_pair.PROOF
    )
    probe.parity(receipt["proofs"])


def stage(root):
    folder = live.stage(root)
    for source in [
        *rerun.adds_files(rerun.HERE, control=True),
        *(rerun.HERE / name for name in EXTRA),
    ]:
        target = folder / source.name
        require(
            source.resolve(strict=True) == source
            and not target.exists()
            and not target.is_symlink()
        )
        shutil.copyfile(source, target)
    require(all(rerun.sha(folder / name) == pin for name, pin in EXTRA.items()))
    # Require the complete 9721 source and 9513 helper sets together. Retain
    # the original single diagnostic flag, source manifest and optimizer.
    expected = '            expected["expected_calls"].append(INDEX_CALL)'
    prepare = "            validate_stack_index(plan)\n        elif bmm_probe:"
    helpers = "        if adds_check:\n            helpers.extend(adds_files"
    replace(
        folder / "rerun.py",
        RUNNER,
        [
            (
                "loop=False, adds_check=True)",
                "loop=False, adds_check=True, index=True)",
                1,
            ),
            (expected, expected + f"\n            expected.update({FIELDS!r})", 1),
            (prepare, f"            plan.update({FIELDS!r})\n" + prepare, 1),
            (
                helpers,
                "        if stack_index_check:\n"
                "            helpers.extend(adds_files(HERE, True))\n"
                "            helpers.extend(HERE / name for name in "
                f"{tuple(EXTRA)!r})\n" + helpers,
                1,
            ),
        ],
    )
    start = "                self.inner_ranges(attention, mult)"
    control = "                        self.kernel_trial = verify_adds_control"
    boundary = '            if step == int(os.getenv("STOP", "400")) + 1:'
    cleanup = "                self.kernel_tracker.remove()"
    replace(
        folder / "trace_rank.py",
        live.smoke.PINS["trace_rank.py"],
        [
            (
                start,
                "                from scripts.openbind.profiling.index_adds_smoke_probe"
                " import Fusion\n\n"
                '                if mode != "markers" or os.getenv("RUN_KEY")'
                ' != "candidate-smoke":\n'
                '                    raise ValueError("Expected indexing smoke only")\n'
                '                plan = json.loads((Path(os.environ["PAIR_ROOT"])'
                ' / "plan.json").read_bytes())\n'
                "                self.fusion = Fusion(pl_module.model, plan)\n" + start,
                1,
            ),
            (control, control + "\n                        self.fusion.bind()", 1),
            (
                boundary,
                "            self.fusion.advance(step, rank, out)\n" + boundary,
                1,
            ),
            (
                cleanup,
                cleanup + '\n            if hasattr(self, "fusion"):\n'
                "                self.fusion.remove()",
                1,
            ),
        ],
    )
    replace(
        folder / "prefix.py",
        PREFIX,
        [
            (
                "            suite.adds_proofs(plan, attempt)",
                "            from scripts.openbind.profiling import "
                "index_adds_smoke_probe\n"
                "            index_adds_smoke_probe.verify(plan, attempt)",
                1,
            ),
        ],
    )
    return folder


def launch(folder, node, action="dry"):
    with patch.object(live, "HELPERS", HELPERS):
        live.launch(folder, node, action)


def emit():
    with patch.object(live, "HELPERS", HELPERS):
        script = live.emit()
    anchor = (
        "    print(json.dumps(extract(Path.cwd(),int(sys.argv[1])),allow_nan=False))"
    )
    require(script.count(anchor) == 1)
    script = script.replace(
        anchor,
        """    root = Path.cwd()
    data = extract(root, int(sys.argv[1]))
    from scripts.openbind.profiling import index_adds_smoke_probe as probe
    attempt = Path((root / "candidate/plan/candidate-smoke").read_text().strip())
    plan = json.loads((root / "plan.json").read_bytes())
    data["additions"] = probe.verify(plan, attempt)
    print(json.dumps(data, allow_nan=False))""",
    )
    compile(script, "index-adds-smoke", "exec")
    return script


def validate(data, job):
    require(
        type(job) is int and job > 9955 and type(data) is dict and "additions" in data
    )
    live.validate({k: v for k, v in data.items() if k != "additions"}, job)
    totals = data["additions"]
    require(
        probe.digest(data["per_rank"]) == probe.INDEX
        and type(totals) is dict
        and totals.keys() == probe.TOTALS.keys() | {"peak_allocated_bytes"}
        and all(type(v) is int for v in totals.values())
        and all(totals[k] == v for k, v in probe.TOTALS.items())
        and 0 < totals["peak_allocated_bytes"] <= 80 * 2**30
    )
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for key in ("check", "submit", "emit"):
        mode.add_argument("--" + key, action="store_true")
    mode.add_argument("--validate", type=int)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if args.emit or args.validate is not None:
        require(args.node is None)
        if args.emit:
            print(emit())
        else:
            data = validate(
                json.load(sys.stdin, object_pairs_hook=unique), args.validate
            )
            print(json.dumps(data, indent=2, allow_nan=False))
        return
    if not args.node:
        cli.error("Expected worker-N")
    prior()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        launch(
            folder,
            args.node,
            "submit" if args.submit else "check" if args.check else "dry",
        )


if __name__ == "__main__":
    main()
