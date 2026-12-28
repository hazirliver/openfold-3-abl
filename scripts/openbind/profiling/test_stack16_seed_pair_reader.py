"""Exercise both synthetic prefixes and the complete independent 16-rank pair."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind import check_audit
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_stack16 as base
from scripts.openbind.profiling import test_stack16_optimizer as full
from scripts.openbind.profiling import test_stack16_seed_optimizer as opt
from scripts.openbind.profiling import test_stack16_seed_pair as builder
from scripts.openbind.profiling import test_stack16_seed_reader as smoke
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced, write

JOBS = (9753, 9754)


def update(folder, run, *, prefix):
    config = run / "runner.yaml"
    old = rerun.sha(config)
    smoke.rewrite(config, {"8433": "8529", "seed: 42": "seed: 43"})
    smoke.rewrite(
        run / "inputs.sha256",
        {
            old: rerun.sha(config),
            "a" * 64: smoke.adapter.PARENT,
            "8433": "8529",
        },
    )
    write(run / "dispatch.json", smoke.smoke.PROJECTED)
    if prefix:
        path = folder / "rank-0/pair-layout.json"
        tree = read(path)
        for row in tree["records"]:
            if row["family"] != "confidence":
                row["count"] = 5 * tree["blocks"][row["family"]]
        write(path, tree)
    else:
        smoke.rewrite(folder / "audit.json", {"audit-8432": "audit-9673"})
        path = run / "verified.json"
        write(path, read(path) | dict(lr=0.0003))
    for r in range(16):
        chunk = run / f"chunk-{r:05d}.json"
        write(
            chunk, [dict(row, height=row["height"] + r * 1000) for row in read(chunk)]
        )
        path = (
            run / "metrics" / (f"rank-{r:05d}.jsonl" + (".partial" if prefix else ""))
        )
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        for row in rows:
            if row["event"] == "update":
                row["lr"] = 0.0003
                row["microbatches"][0]["recycles"] = int(
                    smoke.seed.SCHEDULE[row["step"] - 1]
                )
        base.lines(path, rows)


def receipt(stage):
    with patch.object(check_audit, "RANKS", 16):
        narrow, old = check_audit.load_audit(stage / "audit-8502", 2)
        wide, new = check_audit.load_audit(stage / "audit-9673", 2)
    heights = [[r["height"] for r in rank[200:]] for rank in wide]
    digest = smoke.seed._hash
    report = builder.synthetic()
    del report["receipt_sha256"]
    report.update(
        audit384_sha256=digest(old, canonical=True),
        audit768_sha256=digest(new, canonical=True),
        ordered_draws_sha256=digest([narrow, wide], canonical=True),
        heights_sha256=digest(heights),
        prefix_heights_sha256=digest([r[:5] for r in heights]),
        maximum_height=max(map(max, heights)),
    )
    report["receipt_sha256"] = digest(report, canonical=True)
    return report


def paired(tmp):
    stage = tmp / "private"
    base.stage_fixture(stage)
    first, folder, plain = base.campaign_fixture(stage, smoke.JOB)
    smoke.install(first)
    mock, ref, control = base.campaign_fixture(stage, 9749, plain)
    update(folder, plain, prefix=True)
    update(ref, control, prefix=False)
    tools = opt.optimizer.stage(tmp / "smoke")
    with patch.object(base, "stage_fixture"):
        _, _, prefix, _ = opt.campaign(stage, tools)
    data = receipt(stage)
    a, b = [str(p.relative_to(stage)) for p in (plain, prefix)]
    # The fake narrow input stream is never matched against the live 8502 hash.
    with patch.dict(smoke.seed.REFERENCES, {8502: data["audit384_sha256"]}):
        tools = builder.pair.stage(tmp / "builder", a, b, data)
    root = stage / "profiling/repeat-test4321"
    root.mkdir()
    builder.fresh(root, tools, a, b)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    (root / "submission/ids").write_text(
        "".join(
            f"{side} {key} {job}\n"
            for side, key, job in zip(
                ("baseline", "candidate"), builder.ROLES, JOBS, strict=True
            )
        )
    )
    arms = [
        full.arm(root, control, key, j)
        for key, j in zip(builder.ROLES, JOBS, strict=True)
    ]
    # No non-pair 200-step reference exists at verification time.
    shutil.rmtree(mock)
    return root, arms


class SeedPairReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.arms = paired(tmp)
        cls.stage = cls.root.parents[1]
        cls.script = cls.root / "candidate/src" / builder.TOOLS / "stack16_optimizer.py"

    def extract(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, JOBS)],
            cwd=self.root,
            env={"PYTHONPATH": "candidate/src"},
            text=True,
            input=self.script.read_text(),
            capture_output=True,
        )

    def test_complete(self):
        result = self.extract()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        for key, value in dict(
            train_seed=43,
            smoke_job=smoke.JOB,
            optimizer_smoke_job=opt.JOB,
            parent_job=8529,
            schedule_job=9130,
            audit_job=9673,
            matched_samples=3200,
            matched_chunk_heights=3200,
            same_pair_placement=True,
        ).items():
            self.assertEqual(data[key], value, key)
        self.assertEqual(data["comparison"]["matched_replay_ranks"], 16)
        self.assertNotIn("reference_job", data)
        self.assertNotIn("same_reference_placement", data)

    def test_both_completion_checks(self):
        for (folder, _), role in zip(self.arms, builder.ROLES, strict=True):
            side = folder.parent.name
            result = subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    "-m",
                    "scripts.openbind.profiling.stack16_optimizer",
                    self.root,
                    folder,
                    role,
                ],
                cwd=self.root,
                env={"PYTHONPATH": f"{side}/src"},
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_last_rank_and_last_step(self):
        _, run = self.arms[1]
        for path, old, new in (
            (
                self.stage / "audit-9673/rank-00015.jsonl",
                '"height": 16200',
                '"height": 16199',
            ),
            (run / "chunk-00015.json", '"height": 16200', '"height": 16199'),
            (run / "replay/epoch-00002/rank-00015.pt", "replay 15", "changed"),
            (run / "dispatch.json", '"turbo_trimul": 600', '"turbo_trimul": 360'),
            (self.arms[1][0] / "node", "one,two", "two,one"),
            (
                run / "metrics/rank-00015.jsonl",
                '"recycles": 3',
                '"recycles": 2',
            ),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.assertNotEqual(self.extract().returncode, 0)
