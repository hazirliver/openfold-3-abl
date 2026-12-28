"""Offline ordered draw fixtures and synthetic protocol-2 Torch ZIP metadata."""

import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from scripts.openbind.profiling import stack_seed_audit as reader

JOBS = (9700, 9701, 9702)
STATE = dict(
    bit_generator="PCG64", state=dict(state=2**100, inc=7), has_uint32=0, uinteger=44
)


def write(path, row):
    path.write_text(json.dumps(row))


def lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@contextmanager
def replaced(path, before, after):
    original = path.read_text()
    assert before in original
    try:
        path.write_text(original.replace(before, after, 1))
        yield
    finally:
        path.write_text(original)


def metadata(path, **keys):
    with ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(keys, protocol=2))


def sidecar(path, rank, *, seed=43, state=STATE):
    metadata(
        path,
        identity=dict(
            format=1,
            rank=rank,
            world_size=8,
            epoch=1,
            step=200,
            data_seed=seed,
            workers=1,
            batch_size=1,
            epoch_len=1600,
            device="cuda",
        ),
        python=(3, tuple(range(624))),
        numpy=("MT19937", [1] * 624),
        recycles=state,
        cpu="cpu data",
        cuda="cuda data",
        loader="loader data",
    )


def row(job, rank, i):
    old = job in (8047, 8050)
    size = 768 if job in (8050, 9701) else 384
    epoch, batch = divmod(i, 200)
    # Only the 8-rank schedule has a seed + epoch bridge.
    index = epoch * 1000 + batch * 8 + rank + (0 if old else 1000)
    if job == 8502:
        index = epoch * 1000 + batch * 16 + rank + 500
    record = dict(
        rank=rank,
        epoch=epoch,
        batch_idx=batch,
        datapoint_index=index,
        pdb_id=[f"private-{index}"],
        preferred_chain_or_interface=["A"],
        tokens=size,
        valid_tokens=size - 1,
        crop_sha256=hashlib.sha256(f"{job}-{index}".encode()).hexdigest(),
    )
    if job in JOBS:
        record["height"] = size * 10 + rank * 100 + i
    return record


def audits(stage):
    refs = {}
    for job in [8047, 8050, 8502, *JOBS[:2]]:
        folder = stage / f"audit-{job}"
        folder.mkdir()
        ranks = 16 if job == 8502 else 8
        for rank in range(ranks):
            lines(
                folder / f"rank-{rank:05d}.jsonl",
                [row(job, rank, i) for i in range(400)],
            )
        if job not in JOBS:
            with patch.object(reader.audit, "RANKS", ranks):
                _, epochs = reader.audit.load_audit(folder, 2)
            refs[job] = reader._hash(epochs, canonical=True)
    return refs


def parent(stage):
    run = stage / "runs/parent-cueq-384-9702"
    metrics = run / "metrics"
    replay = run / "replay/epoch-00001"
    for path in (metrics, replay, run / "checkpoints"):
        path.mkdir(parents=True)
    config = run / "runner.yaml"
    config.write_text(
        f"experiment_settings:\n  seed: 43\n  output_dir: {run}\n"
        f"  restart_checkpoint_path: {stage / reader.MODEL}\n"
        "  fp32_matmul_precision: high\n  ckpt_load_settings:\n"
        "    manual_checkpoint_loading: true\n    strict_loading: true\n"
        "    init_from_ema_weights: false\n    restore_lr_scheduler: false\n"
        "    restore_time_step: false\ndata_module_args:\n  batch_size: 1\n"
        "  data_seed: 43\n  num_workers: 1\n  persistent_workers: false\n"
        "  epoch_len: 1600\npl_trainer_args:\n  devices: 8\n  num_nodes: 1\n"
        "  precision: bf16-mixed\n  accumulate_grad_batches: 1\n  max_epochs: 1\n"
        "model_update:\n  learning_rate: 0.0003\n  warmup_no_steps: 100\n"
        "dataset_configs:\n  token_budget: 384\n"
    )
    inputs = [
        f"{reader._digest(path)}  {path}" for path in (config, stage / "pilot.sha256")
    ]
    for name in ("metrics", "dispatch", "pilot_rank", "replay", "turbo"):
        path = Path(reader.audit.__file__).parent / f"{name}.py"
        inputs.append(f"{reader._digest(path)}  scripts/openbind/{name}.py")
    (run / "inputs.sha256").write_text(
        "\n".join(inputs) + "\n" + (stage / "weights.sha256").read_text()
    )
    (run / "runtime-8399.sha256").write_bytes(
        (stage / "env/runtime-8399.sha256").read_bytes()
    )
    write(
        run / "dispatch.json",
        dict(
            _cueq_triangle_attn=496,
            _cueq_triangle_mult=432,
            _attention=866,
            _combine_projections=64,
        ),
    )
    for rank in range(8):
        events = [
            dict(
                event="start",
                rank=rank,
                epoch=0,
                step=0,
                world_size=8,
                precision="bf16-mixed",
                matmul_precision="high",
                device="H100",
                device_assignment=f"{rank:064x}",
                diffusion_samples=32,
                torch_version="2.10.0+cu128",
                requested_backends=dict(
                    use_cueq_triangle_kernels=True,
                    use_triton_triangle_kernels=False,
                    use_deepspeed_evo_attention=False,
                ),
            )
        ]
        for i in range(200):
            draw = row(9700, rank, i)
            sample = {k: draw[k] for k in (*reader.audit.FIELDS, "batch_idx")}
            sample.update(
                grad_norm=2.0,
                components=dict(loss=1.0),
                recycles=int(reader.SCHEDULE[i]),
            )
            events.append(
                dict(
                    event="update",
                    rank=rank,
                    step=i + 1,
                    local_step=i + 1,
                    epoch=0,
                    seconds=1.0,
                    finite=True,
                    grad_norm=2.0,
                    loss=1.0,
                    lr=min(i, 100) / 100 * 0.0003,
                    microbatches=[sample],
                )
            )
        events.extend(
            [
                dict(
                    event="epoch_end",
                    rank=rank,
                    step=200,
                    epoch=0,
                    timed_updates=180,
                    timed_seconds=180.0,
                ),
                dict(event="end", rank=rank, step=200),
            ]
        )
        lines(metrics / f"rank-{rank:05d}.jsonl", events)
        sidecar(replay / f"rank-{rank:05d}.pt", rank)
    write(run / "summary.json", reader.load_run(run)[0])
    write(
        run / "verified.json",
        dict(
            global_step=200,
            next_epoch=1,
            model_entries=4890,
            ema_entries=4890,
            adam_slots=4147,
            lr=0.0003,
            online_delta=dict(trunk_max_abs=1),
            ema_delta=dict(trunk_max_abs=1),
        ),
    )
    (run / "checkpoints/last.ckpt").symlink_to("epoch.ckpt")
    checkpoint(run)
    return run


def checkpoint(run):
    hashes = [
        reader._digest(path)
        for path in sorted((run / "replay/epoch-00001").glob("*.pt"))
    ]
    path = run / "checkpoints/epoch.ckpt"
    metadata(
        path, other=[f"field{i}" for i in range(300)], openbind_replay_sha256=hashes
    )
    verified = run / "verified.json"
    write(verified, dict(reader._load(verified), sha256=reader._digest(path)))


class SeedAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        (root / "pilot").mkdir()
        (root / "env").mkdir()
        (root / "env/runtime-8399.sha256").write_text(
            f"{reader.RUNTIME}  runtime-8399.tar\n"
        )
        model = root / reader.MODEL
        model.write_text("starting weights")
        (root / "weights.sha256").write_text(f"{reader._digest(model)}  {model.name}\n")
        subset = root / "pilot/train_pdb_subset.yaml"
        subset.write_text("private subset")
        manifest = root / "pilot.sha256"
        manifest.write_text(f"{reader._digest(subset)}  pilot/{subset.name}\n")
        (root / "pilot.verified").write_text(
            f"{reader._digest(manifest)}  pilot.sha256\n"
        )
        cls.enterClassContext(
            patch.multiple(
                reader,
                REFERENCES=audits(root),
                PILOT=reader._digest(manifest),
                WEIGHTS=reader._digest(model),
                RECYCLE_STATE=reader._hash(STATE, canonical=True),
            )
        )
        cls.run_path = parent(root)

    def test_bridge_and_parent(self):
        with patch.object(reader.audit, "RANKS", 16):
            result = reader.extract(self.stage, *JOBS[:2])
            self.assertEqual(reader.audit.RANKS, 16)
            full = reader.extract(self.stage, *JOBS)
            self.assertEqual(reader.audit.RANKS, 16)
        self.assertNotIn("parent_job", result)
        self.assertEqual(result, {k: full[k] for k in result})
        self.assertEqual(full["matched_seed_bridge"], 1600)
        self.assertEqual(full["matched_across_crops"], 3200)
        self.assertEqual(full["changed_vs_42"], [1600, 1600])
        self.assertEqual(full["matched_parent_samples"], 1600)
        self.assertEqual(full["replay_ranks"], 8)
        self.assertGreater(full["shared_indices_8502"], 0)
        heights = [
            [7680 + rank * 100 + i for i in range(200, 400)] for rank in range(8)
        ]
        self.assertEqual(
            full["heights_sha256"],
            hashlib.sha256(json.dumps(heights).encode()).hexdigest(),
        )
        self.assertEqual(
            full["parent_recycles_sha256"],
            "893ba4dbf193d597a8c91e7d1240fbf4ff390694e24823b471e760adbc4c427b",
        )
        self.assertNotRegex(json.dumps(full), "private|rank-|/|pdb|cuda|device|loader")

    def test_height_binding_across_checks(self):
        expected = reader.extract(self.stage, *JOBS[:2])
        for job in JOBS[:2]:
            path = self.stage / f"audit-{job}/rank-00000.jsonl"
            first = row(job, 0, 0)["height"]
            with replaced(path, f'"height": {first}', f'"height": {first + 1}'):
                actual = reader.extract(self.stage, *JOBS)
            self.assertNotEqual(
                expected["ordered_draws_sha256"], actual["ordered_draws_sha256"]
            )
            self.assertEqual(expected["heights_sha256"], actual["heights_sha256"])

    def test_bad_audits(self):
        for job, before, after in (
            (9700, '"height": 3840', '"height": true'),
            (9701, '"height": 7680', '"height": 0'),
            (9701, '"height": 7680', '"height": 7680, "height": 123'),
            (9701, '"tokens": 768', '"tokens": 384'),
            (9701, '"batch_idx": 1,', '"batch_idx": 2,'),
            (9700, '"datapoint_index": 1000', '"datapoint_index": 30000'),
            (8502, '"valid_tokens": 383', '"valid_tokens": 101'),
            (8047, '"valid_tokens": 383', '"valid_tokens": 383.0'),
            (8050, '"valid_tokens": 767', '"valid_tokens": 384'),
        ):
            with (
                self.subTest(job=job, before=before),
                replaced(self.stage / f"audit-{job}/rank-00000.jsonl", before, after),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.stage, *JOBS[:2])
        with self.assertRaises(ValueError):
            reader.extract(self.stage, 9700, 9700)
        with self.assertRaises(ValueError):
            reader.extract(self.stage, 9701, 9700)

    def test_wrong_bridge_even_when_crops_agree(self):
        with (
            replaced(
                self.stage / "audit-9700/rank-00000.jsonl",
                '"datapoint_index": 1000',
                '"datapoint_index": 30000',
            ),
            replaced(
                self.stage / "audit-9701/rank-00000.jsonl",
                '"datapoint_index": 1000',
                '"datapoint_index": 30000',
            ),
            self.assertRaises(ValueError),
        ):
            reader.extract(self.stage, *JOBS[:2])

    def test_wrong_parent(self):
        for name, before, after in (
            ("runner.yaml", "seed: 43", "seed: 42"),
            ("runner.yaml", "strict_loading: true", "strict_loading: false"),
            ("metrics/rank-00000.jsonl", '"seconds": 1.0', '"seconds": -1.0'),
            ("verified.json", '"adam_slots": 4147', '"adam_slots": 4000'),
            ("runtime-8399.sha256", reader.RUNTIME, "a" * 64),
            ("dispatch.json", '"_attention": 866', '"_attention": 818'),
            ("metrics/rank-00000.jsonl", '"recycles": 2', '"recycles": 3'),
            (
                "metrics/rank-00000.jsonl",
                '"pdb_id": ["private-1000"]',
                '"pdb_id": ["private-z"]',
            ),
            ("metrics/rank-00007.jsonl", '"lr": 0.0,', '"lr": 1.0,'),
        ):
            with (
                self.subTest(name=name),
                replaced(self.run_path / name, before, after),
                self.assertRaises(ValueError),
            ):
                reader.extract(self.stage, *JOBS)

    def test_bad_replay_and_checkpoint(self):
        replay = self.run_path / "replay/epoch-00001/rank-00007.pt"
        ckpt = self.run_path / "checkpoints/epoch.ckpt"
        original = replay.read_bytes()
        try:
            replay.write_bytes(original + b"bad")
            with self.assertRaises(ValueError):
                reader.extract(self.stage, *JOBS)
            for kwargs in (dict(seed=42), dict(state=STATE | dict(uinteger=9))):
                sidecar(replay, 7, **kwargs)
                checkpoint(self.run_path)
                with self.assertRaises(ValueError):
                    reader.extract(self.stage, *JOBS)
            ckpt.write_bytes(ckpt.read_bytes() + b"bad")
            with self.assertRaises(ValueError):
                reader.extract(self.stage, *JOBS)
        finally:
            replay.write_bytes(original)
            checkpoint(self.run_path)

    def test_cli_rejection_is_anonymous(self):
        process = subprocess.run(
            [sys.executable, "-BS", "-m", reader.__name__, "9700", "9701"],
            cwd=self.stage,
            env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[3])),
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertEqual(process.stdout, "")
        self.assertEqual(process.stderr.strip(), "Seed-43 audit verification failed")


if __name__ == "__main__":
    unittest.main()
