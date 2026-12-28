"""Stage the 44-step batched index clock on the 9310 receiver schedule.

worker-N rehearses locally. --check and --submit use the placement guard.
Pipe --emit to PYTHONPATH=candidate/src python3 -BS - JOB in the campaign.
Verify the anonymous result locally with --validate JOB.
"""

import argparse
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import bias_norm_prefix as smoke
from scripts.openbind.profiling import index_batch_live as live
from scripts.openbind.profiling import index_batch_probe as probe
from scripts.openbind.profiling import index_clock_probe as stock
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

TRACE = "f837102199c5f8f8e9b4452a3c33c4d94ffac9a0a4417519ba0feb03498bc4e4"
ENERGY = "f7507c948e6028c51e6dc4248fbe7e12c72037407597942e021e9d437caf702f"
HELPERS = "f4add92ab550fb591ac62acf7cb5dca8abdb26a41f08ce3341a5409c19dd96c1"
PATCH = live.PATCH
command = stock.command
RECEIPT = "651feebc7c62c470446770298954507ec420b21201f6441a705578ac50cb9ace"


def prior():
    path = (
        rerun.ROOT
        / "docs/research/profiling/hopper-20261225/group-index-batch-768-live.json"
    )
    require(path.resolve(strict=True) == path and rerun.sha(path) == RECEIPT)
    live.prior()
    receipt = live.validate(
        json.loads(path.read_bytes(), object_pairs_hook=unique), 9721
    )
    require(receipt["index"]["batch_groups"] > 0)


def _watch(module, rank, current):
    """Count Python decisions and successful returns without reading a tensor."""
    rows = [
        dict(
            rank=rank,
            step=n,
            calls=0,
            helpers=0,
            batch_calls=0,
            batch_fallbacks=0,
            batch_groups=0,
            batch_tables=0,
        )
        for n in range(221, 245)
    ]
    index = module.get_final_atom_permutation_index
    split = module._split_ordered_groups
    batch = module._checked_index_batch

    def count(fn, name):
        def wrapped(*args, **kwargs):
            result = fn(*args, **kwargs)
            n = current()
            if 221 <= n <= 244:
                rows[n - 221][name] += 1
            return result

        return wrapped

    def decision(keys, choices, targets):
        result = batch(keys, choices, targets)
        n = current()
        if 221 <= n <= 244:
            row = rows[n - 221]
            row["batch_tables"] += len(keys)
            if result is True:
                row["batch_calls"] += 1
                row["batch_groups"] += len(keys)
            elif result is False:
                row["batch_fallbacks"] += 1
            # Any other result fails the split/decision count at readback.
        return result

    module.get_final_atom_permutation_index = count(index, "calls")
    module._split_ordered_groups = count(split, "helpers")
    module._checked_index_batch = decision
    return rows


def coverage(rows):
    """Check every rank-update and retain failed fast-path decisions."""
    names = (
        "calls",
        "helpers",
        "batch_calls",
        "batch_fallbacks",
        "batch_groups",
        "batch_tables",
    )
    totals = dict.fromkeys(names, 0)
    if type(rows) is not list or len(rows) != 8:
        raise ValueError("Incomplete index ranks")
    for rank, ledger in enumerate(rows):
        if type(ledger) is not list or len(ledger) != 24:
            raise ValueError("Incomplete index window")
        for step, row in enumerate(ledger, 221):
            if not (
                type(row) is dict
                and row.keys() == {"step", "rank", *names}
                and all(type(v) is int and v >= 0 for v in row.values())
                and row["rank"] == rank
                and row["step"] == step
                and row["calls"] == 1
                and row["helpers"]
                == 2 * (row["batch_calls"] + row["batch_fallbacks"])
                > 0
                and row["batch_calls"] <= row["batch_groups"] <= row["batch_tables"]
                and (row["batch_calls"] or not row["batch_groups"])
                and (
                    row["batch_fallbacks"] or row["batch_groups"] == row["batch_tables"]
                )
            ):
                raise ValueError("Invalid index dispatch")
            for key in names:
                totals[key] += row[key]
    if not totals["batch_calls"]:
        raise ValueError("No batched validation observed")
    return dict(**totals, per_rank=rows)


def _batch_receipts(attempt):
    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Duplicate index receipt field")
        return result

    paths = [attempt / f"rank-{r}/index-batch.json" for r in range(8)]
    if (
        attempt.resolve(strict=True) != attempt
        or sorted(attempt.glob("rank-*/index-*.json")) != paths
        or not all(p.is_file() and p.resolve() == p for p in paths)
    ):
        raise ValueError("Wrong index receipt set")
    return coverage(
        [json.loads(p.read_bytes(), object_pairs_hook=pairs) for p in paths]
    )


def stage(root):
    """Modify only a new disposable copy of the original nested clock."""
    folder = stock.stage(Path(root))
    require(
        rerun.sha(folder / probe.NEW) == probe.BATCH
        and rerun.sha(folder / probe.PATCH) == rerun.INDEX_PATCH
    )
    before = "        if args.turbo_runtime:\n            setup += "
    apply = '        if (zip_index_pair or stack_index_check) and side == "candidate":'
    schema = "        expected.update(aux_queue_sha256=AUX_QUEUE_SHA256)"
    guard = "    _validate_stack_probe(plan, loop=False)\n"
    replace(
        folder / "rerun.py",
        smoke.PINS["rerun.py"],
        [
            (before, smoke.PLACEMENT + before, 1),
            (
                guard,
                """    if "aux_queue_sha256" not in plan:
        raise ValueError("Expected receiver and nested clock")
"""
                + guard,
                1,
            ),
            (
                apply,
                f'''        if aux_queue and side == "candidate":
            if sha(HERE / "{probe.NEW}") != "{probe.BATCH}":
                raise ValueError("Unexpected batch overlay")
            tree = apply_experiment(
                src, tree, "group-index", overlay="group-index-batch"
            )
'''
                + apply,
                1,
            ),
            (
                schema,
                schema
                + f'''
        core = "{live.CORE}"
        expected.update(patch_sha256="{live.PATCH}")
        expected["changes"][EXPERIMENTS["group-index"]] = [
            INDEX_FILES[0], "{live.TARGET}"
        ]
        if plan.get("manifests", {{}}).get("baseline/core") != STACK_CONTROL_CORE:
            raise ValueError("Unexpected control source")''',
                1,
            ),
        ],
    )
    # Dispatch still has exactly the same keys and counts as 9310. The normal
    # smoke-only routing rule would consume any change to the index file.
    branch = 'or rerun.EXPERIMENTS["group-index"] in plan.get("changes", {})'
    anchor = "def stack_index_proofs("
    replace(
        folder / "suite.py",
        smoke.PINS["suite.py"],
        [
            (
                branch,
                'or (plan.get("case") != "candidate-phases" and ' + branch[3:] + ")",
                1,
            ),
            (
                anchor,
                inspect.getsource(coverage)
                + "\n\n"
                + inspect.getsource(_batch_receipts)
                + "\n\n"
                + anchor,
                1,
            ),
        ],
    )
    # Keep the reference immutable. Compare each manifest to its own pin.
    replace(
        folder / "prefix.py",
        smoke.PINS["prefix.py"],
        [
            (
                """and all(
                rerun.sha(path.parents[1] / "preflight/core") == rerun.PHASE_CORE
                for path in (run, reference)
            )""",
                """and rerun.sha(reference.parents[1] / "preflight/core")
            == rerun.PHASE_CORE
            and rerun.sha(run.parents[1] / "preflight/core")
            == plan["manifests"]["candidate/core"]
            and rerun.sha(Path(os.environ["PAIR_ROOT"]) / "candidate.patch")
            == plan["patch_sha256"]""",
                1,
            ),
            (
                "    return folder\n",
                "    suite._batch_receipts(attempt)\n    return folder\n",
                1,
            ),
        ],
    )
    replace(
        folder / "phase_energy.py",
        ENERGY,
        [
            (
                "core_sha256=rerun.PHASE_CORE,",
                'core_sha256=plan["manifests"]["candidate/core"],',
                1,
            )
        ],
    )
    mark = 'instrument(index_ops, "get_final_atom_permutation_index", "index_call")'
    finish = "        aux_queue_clock.validate(state.phase_receipt)"
    replace(
        folder / "trace_rank.py",
        TRACE,
        [
            (
                "def finish_phases(",
                inspect.getsource(_watch) + "\n\ndef finish_phases(",
                1,
            ),
            (
                mark,
                mark + "\n                self.index_window = "
                "_watch(index_ops, rank, lambda: step)",
                1,
            ),
            (
                finish,
                finish
                + """
        with (out / "index-batch.json").open("x") as f:
            json.dump(state.index_window, f, allow_nan=False)""",
                1,
            ),
        ],
    )
    return folder


def rehearsal(folder, node):
    dry = subprocess.check_output(
        command(folder, node), cwd=folder.parents[2], text=True
    )
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    require(
        plan["jobs"] == [["candidate", "candidate-phases", "markers"]]
        and plan["launcher_sha256"] == stock.LAUNCH
        and plan["manifests"]
        == {
            "candidate/core": live.CORE,
            "baseline/core": rerun.STACK_CONTROL_CORE,
            "candidate/helpers": HELPERS,
            "baseline/helpers": HELPERS,
        }
        and plan["patch_sha256"] == live.PATCH
        and plan["changes"][rerun.EXPERIMENTS["group-index"]]
        == [rerun.INDEX_FILES[0], live.TARGET]
        and plan["receiver_sha256"] == rerun.RECEIVER_SHA256
        and plan["aux_queue_sha256"] == rerun.AUX_QUEUE_SHA256
        and plan["stop"] == 244
        and "candidate candidate-phases 100" in dry
    )
    return dry


def _read(root, job, collect, extract):
    from scripts.openbind.profiling import rerun, suite

    data = extract(root, job, collect)
    patch = root / "candidate.patch"
    attempt = Path((root / "candidate/plan/candidate-phases").read_text().strip())
    require(
        Path(suite.__file__).resolve()
        == root / "candidate/src/scripts/openbind/profiling/suite.py"
        and patch.resolve(strict=True) == patch
        and rerun.sha(patch) == PATCH
    )
    return dict(**data, coverage=suite._batch_receipts(attempt))


def emit():
    script = stock.emit()
    pin = f"HELPERS={stock.HELPERS!r}"
    call = "extract(Path.cwd(), int(sys.argv[1]), collect)"
    require(script.count(pin) == script.count(call) == 1)
    script = script.replace(
        pin, f"HELPERS={HELPERS!r}\nPATCH={live.PATCH!r}\n" + inspect.getsource(_read)
    )
    script = script.replace(
        call, "_read(Path.cwd(), int(sys.argv[1]), collect, extract)"
    )
    compile(script, "batch_clock", "exec")
    return script


def validate(data, job):
    require(type(job) is int and job > 9720 and type(data) is dict)
    stock.validate({k: v for k, v in data.items() if k != "coverage"}, job)
    counts = data.get("coverage")
    require(type(counts) is dict and "per_rank" in counts)
    expected = coverage(counts["per_rank"])
    require(
        counts == expected
        and all(type(counts[k]) is int for k in counts if k != "per_rank")
    )
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    for name in ("check", "submit", "emit"):
        action.add_argument("--" + name, action="store_true")
    action.add_argument("--validate", type=int)
    cli.add_argument("node", nargs="?")
    args = cli.parse_args()
    if args.emit or args.validate is not None:
        if args.node:
            cli.error("Offline extraction does not require a node")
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
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        dry = rehearsal(folder, args.node)
        if args.check or args.submit:
            prior()
            subprocess.run(
                [*command(folder, args.node), "--submit" if args.submit else "--check"],
                cwd=folder.parents[2],
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
