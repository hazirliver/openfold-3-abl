"""Evaluate the incremental 768-token softmax comparison.

Original uses ordered fused FP32 additions followed by native softmax.
Fused uses the strided softmax forward and backward. Each checkpoint is
evaluated on the baseline tree with the same five seeds. Deltas are
fused minus original, within one delivery and optimizer configuration.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs
from scripts.openbind.profiling import stack_adds_pair as pair
from scripts.openbind.profiling import stack_receive_quality as shared
from scripts.openbind.summarize import require

panel = shared.panel
QUEUE = [slot for slot in panel.QUEUE if slot[0] == 1]
TOOLS = Path("scripts/openbind/profiling")
REFERENCE = Path("profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310")
MODES = dict(original="ordered", fused="softmax")
MARKER = dict(
    stack_softmax_pair=True,
    original_mode=MODES["original"],
    fused_mode=MODES["fused"],
)
# SHA-256 of the two canonical helper maps emitted by stack_softmax_prepare.
PIN_SHA = (
    "4e1f00f0d9068e1fa923ee1d3c48f64eaa0dcb1c71f86d576e6204858e7d3f62",
    "9ce663698169fb52dfad3ef8d4d5c7555d3c3bfff097321eca60305ecd82dd16",
)


def helper_pins(loop):
    """Local launcher only. The worker has the sealed pins and the staged code."""
    from scripts.openbind.profiling import stack_softmax_prepare as prep

    value = json.dumps(prep.pins(loop), sort_keys=True, separators=(",", ":"))
    require(
        prep.ROLES == MODES
        and panel.graph.digest(prep.PROOF)
        and hashlib.sha256((value + "\n").encode()).hexdigest() == PIN_SHA[loop],
        "Changed softmax timing helpers",
    )
    return value


def verify_arm(arm, mode, job, loop):
    direct = mode == MODES["fused"]
    coverage = dict(
        ranks=8,
        updates=200,
        rank_updates=1600,
        forward=38400,
        recompute=38400,
        ordered=0 if direct else 76800,
        softmax=76800 if direct else 0,
        strided_launches=76800 if direct else 0,
        backwards=38400 if direct else 0,
    )
    require(
        mode in MODES.values()
        and arm["job"] == job
        and panel.zip_results.matches(arm["coverage"], coverage)
        and arm["receiver"]["warmup"]["deliveries"] == 160
        and arm["receiver"]["timed"]["deliveries"] == 1440
        and (
            type(arm["first_clip_calls"]) is int and arm["first_clip_calls"] == 1
            if loop
            else "first_clip_calls" not in arm
        ),
        "Wrong delivery, optimizer or softmax coverage",
    )


class Selection:
    def __init__(self, out):
        config = out / "config"
        pins = out / "pins.json"
        name, a, b, option = config.read_text().split()
        require(
            config.resolve() == config
            and pins.resolve() == pins
            and all(re.fullmatch("[1-9][0-9]{0,9}", s) for s in (a, b))
            and 9608 < int(a) < int(b)
            and option in ("0", "1"),
            "Wrong softmax selection",
        )
        self.loop = loop = option == "1"
        self.jobs = int(a), int(b)
        self.root = root = panel.campaign(out, name)
        require(panel.digest(pins) == PIN_SHA[loop], "Changed helper selection")
        helpers = panel.graph.read(pins)
        self.entry = helpers[pair.ENTRY]
        src = root / "baseline/src"
        plan = panel.graph.read(root / "plan.json")
        require(
            not (root / "plan.json").is_symlink()
            and all(
                plan.get(k) == v and type(plan[k]) is type(v) for k, v in MARKER.items()
            )
            and (
                plan.get("receiver_loop") is True
                if loop
                else "receiver_loop" not in plan
            )
            and plan["phase_probe_reference"] == str(REFERENCE)
            and plan["turbo_runtime"] == 8399
            and plan["adds_smoke_job"] == 9608
            and plan["adds_rank_sha256"] == self.entry
            and plan["adds_fast_sha256"] == helpers["adds_fast.py"]
            and plan["softmax_kernel_sha256"] == helpers["bias_softmax.py"]
            and plan["manifests"]["baseline/core"] == shared.CORE
            and panel.digest(src.parent / "preflight/core") == shared.CORE
            and Path(panel.quality.__file__).resolve() == src / TOOLS / "quality.py"
            and panel.digest(panel.quality.__file__) == panel.EVALUATOR
            and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG
            and Path(pair.__file__).resolve() == src / TOOLS / "stack_adds_pair.py"
            and Path(shared.receiver_pair.__file__).resolve()
            == src / TOOLS / "receiver_pair.py",
            "Wrong softmax plan or archived evaluator",
        )
        for side in ("baseline", "candidate"):
            tools = root / side / "src" / TOOLS
            require(
                all(
                    (tools / file).resolve() == tools / file
                    and panel.digest(tools / file) == pin
                    for file, pin in helpers.items()
                ),
                "Changed campaign helpers",
            )
        self.sources = dict(
            config=panel.digest(config),
            pins=PIN_SHA[loop],
            softmax_driver=panel.digest(__file__),
            softmax_reader=helpers["stack_adds_pair.py"],
            driver=panel.digest(shared.__file__),
            comparison=helpers["receiver_pair.py"],
            runner=panel.digest(panel.__file__),
            reader=panel.digest(panel.zip_results.__file__),
        )

    def endpoint(self, root, index, side, job):
        slot = tuple(panel.ARMS).index(side)
        attempt = compare_runs.attempt(root, "candidate", pair.KEYS[slot])
        run = root / "candidate" / f"runs/compare-turbo-768-{job}"
        ckpt = run / "checkpoints/last.ckpt"
        verified = run / "verified.json"
        script = attempt / "job"
        require(
            root == self.root
            and index == 1
            and job == self.jobs[slot]
            and (attempt / "id").read_text().strip() == str(job)
            and (attempt / "verified").is_file()
            and attempt.resolve() == attempt
            and compare_runs.run_path(attempt) == run == run.resolve()
            and script.resolve() == script
            and script.read_text().count(f"exec python {TOOLS}/{pair.ENTRY}") == 1
            and panel.digest(attempt / "tools" / pair.ENTRY) == self.entry
            and verified.resolve() == verified
            and ckpt.is_file()
            and ckpt.resolve().parent == ckpt.parent,
            "Wrong softmax checkpoint",
        )
        return run, dict(
            job=job,
            checkpoint=panel.graph.read(verified)["sha256"],
            script=panel.digest(script),
        )

    def manifest(self, out, first, campaign):
        root = self.root
        require(
            first == campaign == root.name and root.parent == out.parent,
            "Wrong campaign",
        )
        stage = root.parents[1]
        ref = stage / REFERENCE
        # Revalidates all 40 proofs from 9608, the 9310 draws, the two
        # checkpoint replay sets and every measured per-update counter.
        report = pair.extract(root, *self.jobs)
        checks = report["comparison"]
        require(
            report["smoke_job"] == 9608
            and report["reference_job"] == 9310
            and (report["crop"], report["depth"], report["world_size"]) == (768, 8, 8)
            and (report["updates"], report["timed_updates"]) == (200, 180)
            and all(report[k + "_mode"] == v for k, v in MODES.items())
            and (
                report.get("receiver_loop") is True
                if self.loop
                else "receiver_loop" not in report
            )
            and checks["matched_samples"] == checks["matched_rank_heights"] == 1600
            and checks["matched_replay_ranks"] == 8
            and checks["compiled_calls_per_run"] == 51200
            and checks["graphs_per_rank"] == 1
            and checks["lr_updates"] == 200,
            "Wrong incremental softmax comparison",
        )
        endpoints, files = {}, []
        for side, role, job in zip(panel.ARMS, MODES, self.jobs, strict=True):
            verify_arm(report[role], MODES[role], job, self.loop)
            run, endpoints[side] = self.endpoint(root, 1, side, job)
            file = run / "checkpoints/last.ckpt"
            with file.open("rb") as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == endpoints[side]["checkpoint"],
                    "Changed checkpoint",
                )
            files.append(file)
        require(not files[0].samefile(files[1]), "Aliased checkpoints")
        return dict(
            first=first,
            campaign=campaign,
            analysis_job=self.jobs[-1],
            plans=[panel.digest(root / "plan.json")],
            anchors=[
                panel.digest(stage / pair.SMOKE / "plan.json"),
                panel.digest(ref.parents[2] / "plan.json"),
                panel.digest(ref / "verified.json"),
                panel.digest(stage / "runs/parent-cueq-384-8051/verified.json"),
                panel.digest(stage / "env/runtime-8399.sha256"),
            ],
            pairs=[endpoints],
            training=[report],
            **self.sources,
        )


def summarize(out, index, endpoints):
    result = panel.summarize(out / "round-1", index, endpoints)
    for old, role in zip(("bounded", "decoder"), MODES, strict=True):
        result[role + "_job"] = result.pop(old + "_job")
        for row in (result["selection"], result["rmsd"], *result["per_seed"]):
            row[role] = row.pop(old)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("pins").add_argument("loop", choices=("0", "1"))
    commands.add_parser("prepare").add_argument("root", type=Path)
    one = commands.add_parser("score")
    one.add_argument("round", type=int, choices=(1,))
    one.add_argument("side", choices=tuple(panel.ARMS))
    one.add_argument("seed", type=int, choices=panel.SEEDS)
    commands.add_parser("export")
    args = parser.parse_args()
    if args.action == "pins":
        print(helper_pins(args.loop == "1"))
        return
    os.umask(0o077)
    out = Path.cwd()
    trial = Selection(out)
    path = out / "manifest.json"
    if args.action == "prepare":
        require(args.root == trial.root, "Expected a sibling campaign")
        record = trial.manifest(out, args.root.name, args.root.name)
        (out / "round-1").mkdir()
        with path.open("x") as stream:
            json.dump(record, stream, sort_keys=True, allow_nan=False)
        for slot in QUEUE:
            print(*slot)
        return
    record = panel.graph.read(path)
    require(
        not path.is_symlink()
        and record["first"] == record["campaign"] == trial.root.name
        and all(record[k] == v for k, v in trial.sources.items()),
        "Changed runner or selection",
    )
    with patch.multiple(
        shared,
        JOBS=(trial.jobs,),
        LAST=trial.jobs[-1],
        QUEUE=QUEUE,
        manifest=trial.manifest,
        endpoint=trial.endpoint,
        summarize=summarize,
    ):
        if args.action == "score":
            shared.score(out, args.round, args.side, args.seed)
        else:
            result = shared.export(out)
            result.update(
                checkpoints=2, background_delivery=True, smoke_job=9608, **MARKER
            )
            if trial.loop:
                result.update(receiver_loop=True)
            print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Softmax panel verification failed")
