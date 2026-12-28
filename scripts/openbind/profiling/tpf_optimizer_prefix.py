"""Check both concurrent Hopper shadows on the indexed, fused optimizer prefix.

Rehearse with tpf_optimizer_prefix_stage before --check WORKER and --submit
WORKER. Use --emit in the main checkout and pipe the result into the reader.
Use --collect JOB for a fresh export or --validate JOB for a saved receipt.
"""

import argparse
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_smoke as indexed
from scripts.openbind.profiling import tpf_concurrent_prefix as cold
from scripts.openbind.profiling import tpf_optimizer_prefix_stage as stage
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once


def prior():
    """Recheck the original prefixes and the two independent training pairs."""
    from scripts.openbind.profiling import hopper_scorecard as card
    from scripts.openbind.profiling import index_optimizer_pair, tpf_concurrent_report
    from scripts.openbind.profiling import tpf_overlap_seed as seed
    from scripts.openbind.profiling import tpf_overlap_transfer as transfer

    index_optimizer_pair.evidence()
    shadow = card.read(card.ROOT / "tpf-concurrent-768-concurrent.json")
    require(shadow["job"] == 10038)
    tpf_concurrent_report.checked(shadow, "concurrent")
    seed.qualify()
    for order, spec in ((42, card.OVERLAP), (43, card.SEED_OVERLAP)):
        _, seconds, blocks = transfer.read_pair(spec, order, card.ROOT)
        baseline = card.allocations(card.ROOT)[spec.jobs[0]]["elapsed_s"]
        require(
            blocks["faster_blocks"] == 12
            and 100 * (baseline - 1) >= 101 * (seconds + 1)
        )


def launch(worker, mode):
    require(mode in ("check", "submit"))
    prior()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage.stage(Path(tmp).resolve() / "pilot")
        stage.dry(folder, worker)
        subprocess.run(
            [*stage.command(folder, worker), "--" + mode],
            cwd=folder.parents[2],
            check=True,
        )


def kernel_checks(plan, attempt, indexed, bundle, text, calibration, stamp):
    """Export the kernel comparisons only after the indexed checks passed."""
    from scripts.openbind.profiling import index_adds_smoke_probe, rerun, suite
    from scripts.openbind.profiling import tpf_concurrent_gate as gate

    job = indexed["job"]
    require(
        index_adds_smoke_probe.digest(plan) == stamp
        and plan["tpf_joint_sha256"] == rerun.TPF_JOINT_BUNDLE == bundle
        and plan["tpf_joint_text"] == text
        and plan["stack_loop"] is True
        and "receiver_loop" not in plan
    )
    for validate in (
        rerun.validate_adds,
        rerun.validate_stack_loop,
        rerun.validate_tpf_joint,
    ):
        validate(plan)
    startup = gate.export(attempt, job)
    gate.build.validate(startup["builder"], text, job)
    require(startup["master"]["mode"] == "concurrent")
    return dict(
        job=job,
        build_job=calibration,
        bundle_sha256=bundle,
        helpers_sha256=plan["manifests"]["candidate/helpers"],
        native_gradient_checks=indexed["native_gradient_checks"],
        compiled_calls=indexed["compiled_calls"],
        per_rank_update=suite.tpf_joint_proofs(plan, attempt),
        build=gate.build._read(attempt / "joint-build.json"),
        startup=startup,
    )


def emit():
    require(
        stage.CORE == indexed.CORE
        and stage.PATCH == indexed.PATCH
        and stage.BUNDLE == cold.BUNDLE
        and stage.LAUNCH == indexed.base.live.LAUNCH
    )
    with patch.object(indexed, "HELPERS", stage.HELPERS):
        reader = indexed.emit()
    reader = inspect.getsource(kernel_checks) + "\n\n" + reader
    constants = (stage.BUNDLE, cold.prior.pins(), cold.prior.CAL, stage.PLAN)
    reader = replace_once(
        reader,
        '    data["optimizer"] = verify(attempt)',
        '    data["optimizer"] = verify(attempt)\n'
        f"    kernels = kernel_checks(plan, attempt, data, *{constants!r})\n"
        "    data = dict(indexed=data, kernels=kernels)",
    )
    compile(reader, "tpf-optimizer-proof", "exec")
    return reader


def collect(data, job):
    require(
        type(job) is int
        and 10086 < job < 10**9
        and type(data) is dict
        and data.keys() == {"indexed", "kernels"}
    )
    base = indexed.validate(data["indexed"], job)
    with patch.dict(cold.HELPERS, concurrent=stage.HELPERS):
        result = cold.collect(data["kernels"], job, "concurrent")
    require(
        result["matched_draws"] == base["matches"] == 40
        and result["steps"] == list(range(201, 206))
        and result["compiled_calls"] == base["compiled_calls"]
        and result["native_gradient_checks"] == base["native_gradient_checks"]
    )
    return dict(indexed=base, kernels=result)


def validate(data, job):
    require(type(data) is dict and data.keys() == {"indexed", "kernels"})
    derived = {"steps", "world_size", "matched_draws", "crop", "totals", "timing"}
    kernels = {k: v for k, v in data["kernels"].items() if k not in derived}
    expected = collect(dict(indexed=data["indexed"], kernels=kernels), job)
    require(
        json.dumps(expected, sort_keys=True, allow_nan=False)
        == json.dumps(data, sort_keys=True, allow_nan=False)
    )
    return expected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", metavar="WORKER")
    mode.add_argument("--submit", metavar="WORKER")
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--collect", type=int)
    mode.add_argument("--validate", type=int)
    args = cli.parse_args()
    if args.check is not None or args.submit is not None:
        launch(
            args.check or args.submit, "check" if args.check is not None else "submit"
        )
        return
    if args.emit:
        print(emit())
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.collect is not None:
        data = collect(data, args.collect)
    else:
        data = validate(data, args.validate)
    print(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
