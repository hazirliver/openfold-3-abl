"""Score the verified 768 ordered-index and BF16 gate pairs on the fixed 9310 panel.

Use the second baseline first on PYTHONPATH, then the first candidate for
the indexing smoke verifier. Four endpoints, five seeds each. Each delta
is the second endpoint minus the first in the same timing comparison.
"""

import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import (
    gate_fast,
    gate_pair,
    gate_rank,
    receiver_pair,
)
from scripts.openbind.profiling import stack_index_pair as index_pair
from scripts.openbind.profiling import stack_index_pair_rank as index_rank
from scripts.openbind.profiling import stack_receive_quality as shared
from scripts.openbind.summarize import require

panel = shared.panel
QUEUE = shared.QUEUE
JOBS = ((9459, 9460), (9472, 9473))
KEYS = (
    ("candidate-control", "candidate-index"),
    ("candidate-unfused", "candidate-gated"),
)
SIDES = (("baseline", "candidate"), ("candidate", "candidate"))
ROLES = (("control", "indexed"), ("unfused", "gated"))
READERS = (index_pair, gate_pair)
ENTRIES = (index_rank, gate_rank)
TOOLS = Path("scripts/openbind/profiling")
REFERENCE = Path("profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310")
SMOKE = Path("profiling/repeat-uYiwwCXy/candidate/runs/compare-turbo-768-9452")
INDEX_CONTROL = "5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925"
PINS = {
    receiver_pair: "5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14",
    index_pair: "cbc7f8c480c0bfdc883dfbb21d130247fe3573194eac23e30efd53023a7c37c8",
    index_rank: "e7711fb52b642092e66f4dd38656efadcdfd5378f98826b81b54b43cf8e87484",
    gate_pair: "63b8d244b36f720f222e2f2983e5164a9d75da2218ac817318648ded2476d2e6",
    gate_rank: "1f07edf1d8e669765121fc32803c8ea3a4d8605c45861e31739ddeaf720932cd",
    gate_fast: "f17d2ad952c916132f04fd9480129254ef45a69dcd08a66df0f3e33bf11bceb5",
}


def sources():
    for module, expected in PINS.items():
        require(panel.digest(module.__file__) == expected, "Changed index/gate reader")
    return dict(
        driver=panel.digest(__file__),
        shared=panel.digest(shared.__file__),
        runner=panel.digest(panel.__file__),
        reader=panel.digest(panel.zip_results.__file__),
        comparisons=[PINS[m] for m in READERS],
        launchers=[PINS[m] for m in ENTRIES],
    )


def endpoint(root, i, side, job):
    slot = tuple(panel.ARMS).index(side)
    tree = SIDES[i][slot]
    folder = receiver_pair.compare_runs.attempt(root, tree, KEYS[i][slot])
    run = root / tree / f"runs/compare-turbo-768-{job}"
    ckpt = run / "checkpoints/last.ckpt"
    entry = Path(ENTRIES[i].__file__).name
    script = folder / "job"
    text = script.read_text()
    require(
        job == JOBS[i][slot]
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "verified").is_file()
        and not folder.is_symlink()
        and not script.is_symlink()
        and text.count(f"exec python {TOOLS}/{entry}") == 1
        and "exec python scripts/openbind/pilot_rank.py" not in text
        and panel.digest(folder / "tools" / entry) == PINS[ENTRIES[i]]
        and panel.digest(root / tree / "src" / TOOLS / entry) == PINS[ENTRIES[i]]
        and receiver_pair.compare_runs.run_path(folder) == run == run.resolve()
        and not (run / "verified.json").is_symlink()
        and ckpt.is_file()
        and ckpt.resolve().parent == ckpt.parent,
        "Unexpected evaluation endpoint or launcher",
    )
    return run, dict(
        job=job,
        checkpoint=panel.graph.read(run / "verified.json")["sha256"],
        script=panel.digest(script),
    )


def check_coverage(report, i):
    comparison = report["comparison"]
    require(
        report["reference_job"] == 9310
        and (report["crop"], report["depth"], report["world_size"]) == (768, 8, 8)
        and comparison["matched_samples"] == comparison["matched_rank_heights"] == 1600
        and comparison["compiled_calls_per_run"] == 51200
        and comparison["graphs_per_rank"] == 1
        and comparison["matched_replay_ranks"] == 8
        and comparison["lr_updates"] == 200,
        "Unexpected 9310 comparison",
    )
    for arm, role in enumerate(ROLES[i]):
        row = report[role]
        require(row["job"] == JOBS[i][arm], "Wrong comparison role")
        if i == 0:
            require(
                report["smoke_job"] == 9452
                and row["first_index_calls"] == 8 * arm
                and row["receiver"]["timed"]["deliveries"] == 1440,
                "Incomplete ordered-index coverage",
            )
        else:
            counts = row["coverage"]
            require(
                (counts["ranks"], counts["updates"], counts["snapshots"])
                == (8, 200, 24)
                and counts["rank_updates"] == 1600 * arm
                and counts["fused_calls"] == 285792 * arm
                and counts["grad_dense"] == 83200 * arm,
                "Incomplete gate coverage",
            )


def manifest(out, first, second):
    require(first != second, "Expected the index and gate campaigns")
    stage = out.parents[1]
    archive = stage / REFERENCE
    paths = [
        archive.parents[2] / "plan.json",
        archive / "verified.json",
        (stage / SMOKE).parents[2] / "plan.json",
        stage / "runs/parent-cueq-384-8051/verified.json",
        stage / "env/runtime-8399.sha256",
    ]
    record = dict(
        first=first,
        campaign=second,
        analysis_job=9473,
        anchors=[panel.digest(p) for p in paths],
        pairs=[],
        plans=[],
        training=[],
        **sources(),
    )
    for i, name in enumerate((first, second)):
        root = panel.campaign(out, name)
        plan = panel.graph.read(root / "plan.json")
        src = root / "baseline/src"
        require(
            plan["case"] == ("stack-index-pair", "gate-pair")[i]
            and plan["phase_probe_reference"] == str(REFERENCE)
            and plan["turbo_runtime"] == 8399
            and (i == 1 or plan["stack_index_reference"] == str(SMOKE))
            and plan["manifests"]["baseline/core"] == (INDEX_CONTROL, shared.CORE)[i]
            and panel.digest(src / TOOLS / "quality.py") == panel.EVALUATOR
            and panel.digest(src / "docs/research/baseline.py") == panel.CONFIG,
            "Wrong configuration or evaluator",
        )
        report = READERS[i].extract(root, *JOBS[i])
        check_coverage(report, i)
        pair = {}
        for side, job in zip(panel.ARMS, JOBS[i], strict=True):
            run, pair[side] = endpoint(root, i, side, job)
            with (run / "checkpoints/last.ckpt").open("rb") as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == pair[side]["checkpoint"],
                    "Changed checkpoint",
                )
        record["pairs"].append(pair)
        record["training"].append(report)
        record["plans"].append(panel.digest(root / "plan.json"))
    return record


def score(out, i, side, seed):
    record = panel.graph.read(out / "manifest.json")
    require(
        type(i) is type(seed) is int
        and (i, side, seed) in QUEUE
        and record["analysis_job"] == 9473
        and all(record[k] == v for k, v in sources().items())
        and Path(os.environ["STAGE"]) == out.parents[1],
        "Unexpected evaluation",
    )
    root = panel.campaign(out, record["first" if i == 1 else "campaign"])
    require(
        panel.digest(root / "plan.json") == record["plans"][i - 1], "Changed campaign"
    )

    def lookup(_, index, arm, job):
        require((index, arm) == (i, side), "Wrong panel slot")
        return endpoint(root, i - 1, arm, job)

    with patch.object(panel, "endpoint", lookup):
        panel.score(out, i, side, seed)


def summarize(out, i, pair):
    result = panel.summarize(out / f"round-{i}", i, pair)
    for field, role in zip(("bounded", "decoder"), ROLES[i - 1], strict=True):
        result[role + "_job"] = result.pop(field + "_job")
        for row in (result["selection"], result["rmsd"], *result["per_seed"]):
            row[role] = row.pop(field)
    return result


def main():
    # Adapt only the campaign-specific callbacks for one invocation. Retain
    # the original queue, scoring checks, receipt reconciliation and export.
    with patch.multiple(
        shared, manifest=manifest, score=score, summarize=summarize, LAST=9473
    ):
        shared.main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Index/gate panel verification failed")
