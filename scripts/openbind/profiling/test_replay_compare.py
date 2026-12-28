"""Synthetic endpoint receipts, without model or CUDA dependencies."""

import hashlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import replay_compare as audit

HAVE_TORCH = importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")
COMPONENTS = ("python", "numpy", "recycles", "cpu", "cuda", "loader")
JOBS = (9360, 9361)


def replay(rank, extra=0):
    import numpy as np
    import torch

    seed = 42 + rank + extra
    alg, keys, pos, flag, val = np.random.RandomState(seed).get_state()
    g = torch.Generator().manual_seed(seed)
    torch.randn(rank, generator=g)
    return dict(
        identity=dict(
            format=1,
            rank=rank,
            world_size=8,
            epoch=2,
            step=400,
            data_seed=42,
            workers=1,
            batch_size=1,
            epoch_len=1600,
            device="cuda",
        ),
        python=random.Random(seed).getstate(),
        numpy=(alg, keys.tolist(), pos, flag, val),
        recycles=np.random.default_rng(seed).bit_generator.state,
        cpu=g.get_state(),
        cuda=torch.tensor([seed, 4 * seed], dtype=torch.int64).view(torch.uint8),
        loader=torch.Generator().manual_seed(seed + 1).get_state(),
    )


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def checkpoint(run, hashes):
    import torch

    params = list(range(4147))
    lr = 0.0001
    weights = dict.fromkeys(range(4890), torch.zeros(1))
    cp = dict(
        global_step=400,
        epoch=1,
        DataModule=dict(next_epoch=2, next_dataset_indices={}),
        loops={
            "fit_loop": {
                "epoch_loop.manual_optimization.optim_step_progress": {
                    "total": {"completed": 400}
                }
            }
        },
        lr_schedulers=[dict(last_epoch=400, _last_lr=[lr])],
        optimizer_states=[
            dict(
                param_groups=[dict(params=params, lr=lr)],
                state=dict.fromkeys(params, dict(step=400)),
            )
        ],
        state_dict=weights,
        ema={"params": weights},
        openbind_replay_sha256=hashes,
    )
    path = run / "checkpoints/epoch=1.ckpt"
    path.parent.mkdir(exist_ok=True)
    torch.save(cp, path)
    last = path.with_name("last.ckpt")
    if not last.exists():
        last.symlink_to(path.name)
    write(
        run / "verified.json",
        dict(
            global_step=400,
            next_epoch=2,
            lr=lr,
            model_entries=4890,
            ema_entries=4890,
            adam_slots=4147,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )


def campaign(root, crop=384, modify=None):
    import torch

    if crop == 384:
        plan = dict(
            case="S01",
            experiment="zip-wide-12",
            backend="cueq",
            receiver_pair_384=True,
            shared_graph_loop=True,
        )
        keys, jobs = ("clean-1", "clean-2"), JOBS
    else:
        plan = dict(
            case="receiver-pair",
            experiment="stack-compile",
            backend="turbo",
            shared_prefetch=8,
        )
        keys, jobs = ("candidate-sync", "candidate-receive"), (9357, 9358)
    plan.update(
        crop=crop,
        nodes=1,
        per_node=8,
        train_seed=42,
        turbo_runtime=8399,
        jobs=[["candidate", k, "off"] for k in keys],
        receiver_sha256="d" * 64,
    )
    write(root / "plan.json", plan)
    write(
        root / "submission/ids",
        "".join(f"candidate {k} {j}\n" for k, j in zip(keys, jobs, strict=True)),
    )
    candidate = root / "candidate"
    for key, job in zip(keys, jobs, strict=True):
        backend = plan["backend"]
        run = candidate / f"runs/compare-{backend}-{crop}-{job}"
        attempt = candidate / f"{backend}-{crop}-off.abc{job}"
        write(candidate / "plan" / key, str(attempt))
        write(attempt / "id", str(job))
        write(attempt / "run", str(run))
        write(attempt / "config", f"{backend} {crop} off 232 238 400 0")
        write(attempt / "verified", "")
        write(
            run / "summary.json",
            dict(
                run=run.name,
                complete=True,
                finite=True,
                world_size=8,
                start_step=200,
                end_step=400,
                updates=200,
                crops=1600,
                distinct_devices=8,
                torch_version="2.10.0+cu128",
                provenance=dict(
                    dispatch_observed=True,
                    **dict.fromkeys(
                        ("source", "data", "runtime", "instrumentation", "placement"),
                        "a" * 64,
                    ),
                ),
                input_hashes=dict.fromkeys(
                    (
                        "pdb_id",
                        "tokens",
                        "crop_sha256",
                        "preferred_chain_or_interface",
                        "recycles",
                    ),
                    "b" * 64,
                ),
            ),
        )
        folder = run / "replay/epoch-00002"
        folder.mkdir(parents=True)
        hashes = []
        for rank in range(8):
            row = replay(rank)
            if key == keys[1] and modify:
                modify(row, rank)
            buf = io.BytesIO()
            torch.save(row, buf)
            payload = buf.getvalue()
            (folder / f"rank-{rank:05d}.pt").write_bytes(payload)
            hashes.append(hashlib.sha256(payload).hexdigest())
        checkpoint(run, hashes)
    return run, hashes


@unittest.skipUnless(HAVE_TORCH, "CPU PyTorch and NumPy required")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="PRIVATE-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def invalid(self, jobs=JOBS):
        with self.assertRaisesRegex(ValueError, "^Invalid receiver endpoint$"):
            audit.compare(self.root, *jobs)

    def test_cpu_only_384(self):
        import torch

        campaign(self.root)
        with (
            patch.object(torch, "load", wraps=torch.load) as load,
            patch.object(torch.cuda, "get_rng_state", side_effect=AssertionError),
        ):
            report = audit.compare(self.root, *JOBS)
        self.assertEqual(load.call_count, 18)
        for call in load.call_args_list:
            self.assertEqual(
                call.kwargs, dict(weights_only=True, map_location="cpu", mmap=True)
            )
        self.assertTrue(report["digest_equal"])
        self.assertTrue(report["all_equal"])
        self.assertEqual(report["equal_ranks"], dict.fromkeys(COMPONENTS, 8))
        self.assertEqual(
            report["ranks"],
            [
                dict(rank=i, digest_equal=True, equal=dict.fromkeys(COMPONENTS, True))
                for i in range(8)
            ],
        )

    def test_decoded_768(self):
        def change(row, rank):
            if rank < len(COMPONENTS):
                key = COMPONENTS[rank]
                row[key] = replay(rank, 100)[key]

        campaign(self.root, 768, change)
        report = audit.compare(self.root, 9357, 9358)
        self.assertEqual(report["crop"], 768)
        self.assertFalse(report["all_equal"])
        self.assertFalse(report["digest_equal"])
        self.assertEqual(report["equal_ranks"], dict.fromkeys(COMPONENTS, 7))
        self.assertEqual(report["equal"], dict.fromkeys(COMPONENTS, False))
        for i, row in enumerate(report["ranks"]):
            self.assertEqual(
                row["equal"], {k: j != i for j, k in enumerate(COMPONENTS)}
            )

    def test_representation_only(self):
        def reorder(row, rank):
            if rank == 0:
                row["python"] = row.pop("python")

        campaign(self.root, modify=reorder)
        report = audit.compare(self.root, *JOBS)
        self.assertTrue(report["all_equal"])
        self.assertFalse(report["digest_equal"])
        self.assertFalse(report["ranks"][0]["digest_equal"])

    def test_digest_chain(self):
        run, hashes = campaign(self.root)
        with (run / "checkpoints/last.ckpt").open("ab") as stream:
            stream.write(b"x")
        self.invalid()
        for bad in [hashes[:-1], hashes[::-1], [hashes[0]] * 8]:
            checkpoint(run, bad)
            self.invalid()
        checkpoint(run, hashes)
        file = run / "replay/epoch-00002/rank-00000.pt"
        file.write_bytes(file.read_bytes() + b"x")
        self.invalid()

    def test_rank_files_and_ledger(self):
        run, _ = campaign(self.root)
        self.invalid(JOBS[::-1])
        self.invalid((9360, 9360))
        folder = run / "replay/epoch-00002"
        extra = folder / "rank-00008.pt"
        extra.touch()
        self.invalid()
        extra.unlink()
        (folder / "rank-00001.pt").unlink()
        self.invalid()

    def test_bound_identity(self):
        def wrong(row, rank):
            if rank == 4:
                row["identity"]["world_size"] = 16

        campaign(self.root, modify=wrong)
        self.invalid()

    def test_bad_state(self):
        import torch

        for fn in (
            lambda x: x.update(extra=True),
            lambda x: x["identity"].update(rank=False),
            lambda x: x.update(python=(3, (0,) * 625, None)),
            lambda x: x.update(numpy=(*x["numpy"][:-1], float("nan"))),
            lambda x: x["recycles"]["state"].update(inc=0),
            lambda x: x.update(cpu=torch.zeros_like(x["cpu"])),
            lambda x: x.update(loader=x["loader"].int()),
            lambda x: x.update(cuda=x["cuda"][1:]),
            lambda x: x["cuda"].fill_(1),
        ):
            with self.subTest(mutation=fn):
                state = replay(0)
                fn(state)
                with self.assertRaises((ValueError, RuntimeError)):
                    audit.check_state(state, 0)

    def test_stdin_and_redacted_failure(self):
        def cli():
            return subprocess.run(
                [sys.executable, "-B", "-", str(self.root), *map(str, JOBS)],
                input=Path(audit.__file__).read_bytes(),
                capture_output=True,
                cwd=self.root,
                timeout=60,
                env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
            )

        run, hashes = campaign(self.root)
        result = cli()
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, b"")
        self.assertNotIn(b"PRIVATE", result.stdout)
        self.assertEqual(json.loads(result.stdout), audit.compare(self.root, *JOBS))
        payload = b"PRIVATE malformed sidecar"
        (run / "replay/epoch-00002/rank-00000.pt").write_bytes(payload)
        hashes[0] = hashlib.sha256(payload).hexdigest()
        checkpoint(run, hashes)
        result = cli()
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertEqual(result.stderr, b"Endpoint replay verification failed\n")


if __name__ == "__main__":
    unittest.main()
