"""Score the verified 768 BMM and residual pairs on the fixed 9310 panel.

Use the second baseline first on PYTHONPATH, then the first candidate for
the packed coverage reader. Four endpoints, five seeds each. Each delta
is the second endpoint minus the first in the same timing comparison.
"""

import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import (
    bmm_pack_fast,
    bmm_rank,
    receiver_pair,
    residual_fast,
    residual_pair,
)
from scripts.openbind.profiling import stack_receive_quality as shared
from scripts.openbind.summarize import require

panel = shared.panel
QUEUE = shared.QUEUE
JOBS = ((9409, 9410), (9421, 9422))
KEYS = (("candidate-stock", "candidate-pack"), ("candidate-plain", "candidate-fused"))
ROLES = (("stock", "packed"), ("plain", "fused"))
READERS = (receiver_pair, residual_pair)
ENTRIES = (bmm_rank, residual_fast)
TOOLS = Path("scripts/openbind/profiling")
REFERENCE = Path("profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310")
PINS = {
    receiver_pair: "5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14",
    residual_pair: "5e1fc471c005e3920161014d3750ce9511291da8b911ec58364ccf1b6223f2ce",
    bmm_rank: "38b910823e7430ae3557bcc1e4ebf5f5c56edee913d08122cb057a1e30d1a06a",
    bmm_pack_fast: "6ec71783afd70ceca5e606ac634a3b3af33db891e49c26fa8707d45d814e76e4",
    residual_fast: "bb00ba4e0cbd5e0704df12921b252ac2e97de859ca4f1033e329e4a42f03f6a1",
}


def sources():
    for module, expected in PINS.items():
        require(panel.digest(module.__file__) == expected, "Changed kernel reader")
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
    folder = receiver_pair.compare_runs.attempt(root, "candidate", KEYS[i][slot])
    run = root / f"candidate/runs/compare-turbo-768-{job}"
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
        and panel.digest(root / "candidate/src" / TOOLS / entry) == PINS[ENTRIES[i]]
        and receiver_pair.compare_runs.run_path(folder) == run == run.resolve()
        and not (run / "verified.json").is_symlink()
        and ckpt.is_file()
        and ckpt.resolve().parent == ckpt.parent,
        "Unexpected kernel endpoint or launcher",
    )
    return run, dict(
        job=job,
        checkpoint=panel.graph.read(run / "verified.json")["sha256"],
        script=panel.digest(script),
    )


def check_coverage(report, i):
    expected = (
        dict(packed_products=51200, packed_operands=102400),
        dict(fused_calls=1143168, transposed=285792),
    )[i]
    comparison = report["comparison"]
    require(
        report["reference_job"] == 9310
        and (report["crop"], report["depth"], report["world_size"]) == (768, 8, 8)
        and comparison["matched_samples"] == comparison["matched_rank_heights"] == 1600
        and comparison["compiled_calls_per_run"] == 51200
        and comparison["graphs_per_rank"] == 1,
        "Unexpected 9310 comparison",
    )
    for arm, role in enumerate(ROLES[i]):
        row = report[role]
        counts = row["coverage"]
        require(
            row["job"] == JOBS[i][arm]
            and (counts["ranks"], counts["updates"], counts["snapshots"])
            == (8, 200, 24)
            and counts["rank_updates"] == 1600 * arm
            and all(counts[k] == n * arm for k, n in expected.items()),
            "Insufficient kernel coverage",
        )


def manifest(out, first, second):
    require(first != second, "Expected the two kernel campaigns")
    stage = out.parents[1]
    archive = stage / REFERENCE
    paths = [
        archive.parents[2] / "plan.json",
        archive / "verified.json",
        stage / "runs/parent-cueq-384-8051/verified.json",
        stage / "env/runtime-8399.sha256",
    ]
    record = dict(
        first=first,
        campaign=second,
        analysis_job=9422,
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
            plan["case"] == ("bmm-pair", "residual-pair")[i]
            and plan["phase_probe_reference"] == str(REFERENCE)
            and plan["turbo_runtime"] == 8399
            and plan["manifests"]["baseline/core"] == shared.CORE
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
        and record["analysis_job"] == 9422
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
        shared, manifest=manifest, score=score, summarize=summarize, LAST=9422
    ):
        shared.main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("Kernel panel verification failed")
