"""Bind the single-arm panel to the exact training job, digest and seeds."""

import unittest

from scripts.openbind.profiling import latency_quality as report


class Quality(unittest.TestCase):
    def test_no_other_campaign_path_or_digest(self):
        name = "repeat-01234567"
        digest = "0" * 64
        self.assertEqual(report.binding(name, digest)["job"], 10397)
        self.assertEqual(report.binding(name, digest, 10615)["plan"], report.GATE_PLAN)
        for job in (10320, True, 10615.0):
            with self.assertRaises(ValueError):
                report.binding(name, digest, job)
        for trial, fingerprint in ((name, digest[:-1]), ("../" + name, digest)):
            with self.assertRaises(ValueError):
                report.binding(trial, fingerprint)

    def test_seed_integrity_and_means(self):
        digest = "1" * 64
        job = 10400
        rows = [dict(seed=i, selection=(i + 5) / 10, rmsd=1.5) for i in range(5)]
        result = dict(
            training_job=10397,
            quality_job=job,
            checkpoint_sha256=digest,
            train_seed=42,
            checkpoint_step=400,
            evaluations=5,
            targets=4,
            rollouts=5,
            selection=0.7,
            rmsd=1.5,
            per_seed=rows,
        )
        self.assertEqual(report.validate(result, job, digest), result)
        other = dict(result, training_job=10615, quality_job=10616)
        self.assertEqual(report.validate(other, 10616, digest, 10615), other)
        with self.assertRaises(ValueError):
            report.validate(other, 10616, digest)
        with self.assertRaises(ValueError):
            report.validate(result, job, digest, 10615)
        for changes in (
            dict(checkpoint_sha256="2" * 64),
            dict(quality_job=10397),
            dict(training_job=10320),
            dict(selection=0.75),
            dict(rmsd=float("nan")),
            dict(per_seed=list(reversed(rows))),
            dict(per_seed=rows[:-1]),
            dict(per_seed=[dict(rows[0], seed=False)] + rows[1:]),
        ):
            with self.assertRaises(ValueError):
                report.validate(result | changes, job, digest)

    def test_complete_archive_and_recheck(self):
        import hashlib
        import json
        import os
        import tempfile
        from contextlib import chdir
        from pathlib import Path
        from unittest.mock import patch

        from scripts.openbind.profiling import zip_quality as panel

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp).resolve()
            out = stage / "profiling/zip-eval-01234567"
            trial = out.parent / "repeat-01234567"
            clean = out.parent / "repeat-12345678"
            run = trial / "candidate/runs/compare-turbo-768-10397"
            attempt = trial / "candidate/attempt"
            runtime = "runtime-8399.sha256"
            digest = hashlib.sha256(b"test").hexdigest()

            def save(path, text="test"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)

            save(trial / "plan.json")
            save(run / "checkpoints/end.ckpt")
            (run / "checkpoints/last.ckpt").symlink_to("end.ckpt")
            save(run / "verified.json", json.dumps(dict(sha256=digest)))
            save(trial / "candidate/plan/candidate-joint-tiles", str(attempt))
            save(attempt / "verified")
            save(attempt / "id", "10397")
            save(attempt / "run", str(run))
            save(
                out / "endpoint.json",
                json.dumps(report.binding(trial.name, digest) | dict(plan=digest)),
            )
            for path in (
                run / runtime,
                stage / "env" / runtime,
                stage / "pilot/train_pdb_subset.yaml",
                clean / "baseline/src/docs/research/baseline.py",
                trial / "candidate/src/docs/research/baseline.py",
            ):
                save(path)
            evaluator = clean / "baseline/src/scripts/openbind/profiling/quality.py"
            save(evaluator)
            keys = {t: ["gdt_ts", "rmsd"] for t in panel.quality.PANEL}
            meta = dict(dataset="d", torch="t", weights=dict(gdt_ts=1.0))
            signature = hashlib.sha256(
                json.dumps(dict(meta, keys=keys), sort_keys=True).encode()
            ).hexdigest()

            def evaluate(root, arm, seed):
                self.assertEqual(panel.quality.endpoint(root, arm), run)
                data = dict(
                    **meta,
                    arm=arm,
                    seed=seed,
                    checkpoint=digest,
                    targets={k: dict(gdt_ts=0.9, rmsd=1.3) for k in keys},
                )
                save(
                    root / "quality" / arm / str(seed) / "scores.json", json.dumps(data)
                )

            env = dict(
                STAGE=str(stage),
                SLURM_JOB_ID="10400",
                PYTHONHASHSEED="42",
                RUNTIME="8399",
                OF3_TRIANGLE_BACKEND="native",
                WANDB_MODE="disabled",
            )
            with (
                chdir(out),
                patch.dict(os.environ, env),
                patch.object(report, "PLAN", digest),
                patch.multiple(
                    panel,
                    SIGNATURE=signature,
                    CONFIG=digest,
                    EVALUATOR=digest,
                    DATASET=digest,
                ),
                patch.multiple(
                    panel.quality, __file__=str(evaluator), evaluate=evaluate
                ),
            ):
                report.evaluate("prepare", None, clean)
                for seed in range(5):
                    report.evaluate("score", seed, clean)
                self.assertAlmostEqual(
                    report.evaluate("export", None, clean)["selection"], 0.9
                )
                save(run / "checkpoints/end.ckpt", "changed")
                with self.assertRaises(ValueError):
                    report.evaluate("export", None, clean)
