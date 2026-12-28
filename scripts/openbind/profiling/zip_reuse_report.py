"""Verify a completed, isolated 384-token candidate smoke on stdin."""

import json
import re
import sys
from pathlib import Path

from scripts.openbind.profiling import compare_runs, graph_depth, suite
from scripts.openbind.profiling import zip_reuse_check as check
from scripts.openbind.profiling import zip_reuse_prepare as prepare

require = graph_depth.require


def report(job, rows):
    require(
        type(job) is int and job > 9594 and type(rows) is list and len(rows) == 40,
        "Wrong smoke coverage",
    )
    for i, row in enumerate(rows):
        check.validate(row, rank=i // 5, step=201 + i % 5)
    return dict(
        job=job,
        crop=384,
        matched=len(rows),
        core=graph_depth.CORE["candidate"],
        original=prepare.STOCK,
        patch=prepare.PATCH,
        helpers=prepare.pins(),
        totals={
            key: sum(row[key] for row in rows)
            for key in (
                "preparations",
                "chunks",
                "recomputations",
                "live_gradients",
                "loss_elements",
                "gradient_elements",
                "rng_equal",
                "exact",
            )
        },
        rows=rows,
    )


def extract(root, job):
    folder = compare_runs.attempt(root, "candidate", "candidate-smoke")
    run = root / f"candidate/runs/compare-cueq-384-{job}"
    require(
        (root / "submission/ids").read_text().splitlines()
        == [f"candidate candidate-smoke {job}"]
        and re.fullmatch(r"cueq-384-markers\.[a-zA-Z0-9]+", folder.name)
        and folder.resolve() == folder
        and compare_runs.run_path(folder) == run == run.resolve()
        and run.is_dir()
        and (folder / "partial-verified").is_file()
        and (folder / "id").read_text().strip() == str(job)
        and (folder / "config").read_text().split()
        == ["cueq", "384", "markers", "202", "204", "205", "0"]
        and graph_depth.read(folder / "prefix.json")
        == dict(first=201, last=205, ranks=8, matched=40),
        "Unverified graph-loop smoke",
    )
    plan = graph_depth.read(root / "plan.json")
    suite.check_graph_loop(plan, "candidate", graph_depth.read(run / "dispatch.json"))
    return report(job, prepare.finish(root, folder))


def validate(data, job):
    require(
        json.dumps(data, sort_keys=True, allow_nan=False)
        == json.dumps(report(job, data["rows"]), sort_keys=True, allow_nan=False),
        "Incorrect report",
    )
    return data


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2, "Expected job number")
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Reuse proof failed in {name} at line {tb.tb_lineno}")
