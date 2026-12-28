"""CPU-only endpoint audit for an already verified eight-rank receiver pair.

Use runtime 8399 with PYTHONPATH pointing to the trusted candidate/src.
Run python -B replay_compare.py REPEAT SYNC_JOB RECEIVE_JOB or feed the file
on stdin to python -B - with the same three arguments. A valid comparison
exits zero even when saved states differ. Invalid evidence exits two.

Each checkpoint must match its own verify_checkpoint.py digest. Compare the
six decoded EpochReplay components independently of serialization equality.
Equal final states cannot prove equal intermediate draws or worker RNGs.
"""

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

COMPONENTS = ("python", "numpy", "recycles", "cpu", "cuda", "loader")
RANKS = range(8)
PROFILES = {
    384: ("S01", "zip-wide-12", "cueq", ("clean-1", "clean-2")),
    768: (
        "receiver-pair",
        "stack-compile",
        "turbo",
        ("candidate-sync", "candidate-receive"),
    ),
}


def require(ok):
    if not ok:
        raise ValueError("Invalid receiver endpoint")


def digest(s):
    return type(s) is str and re.fullmatch("[a-f0-9]{64}", s)


def file(path, limit=1 << 20):
    require(
        path.resolve(strict=True) == path
        and path.is_file()
        and path.stat().st_size <= limit
    )
    return path


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs))
        return obj

    return json.loads(file(path).read_bytes(), object_pairs_hook=unique)


def matches(row, **expected):
    require(all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items()))


def runs(root, jobs):
    plan = read(root / "plan.json")
    crop = plan["crop"]
    case, experiment, backend, keys = PROFILES[crop]
    matches(
        plan,
        case=case,
        experiment=experiment,
        backend=backend,
        nodes=1,
        per_node=8,
        train_seed=42,
        turbo_runtime=8399,
        jobs=[["candidate", k, "off"] for k in keys],
    )
    require(type(crop) is int and digest(plan["receiver_sha256"]))
    if crop == 384:
        matches(plan, receiver_pair_384=True, shared_graph_loop=True)
    else:
        matches(plan, shared_prefetch=8)
    ledger = file(root / "submission/ids").read_text().splitlines()
    require(
        [line.split() for line in ledger]
        == [["candidate", k, str(j)] for k, j in zip(keys, jobs, strict=True)]
    )
    candidate = root / "candidate"
    paths, identities = [], []
    for key, job in zip(keys, jobs, strict=True):
        pointer = file(candidate / "plan" / key).read_text().splitlines()[-1]
        attempt = Path(pointer)
        run = candidate / "runs" / f"compare-{backend}-{crop}-{job}"
        require(
            attempt.parent == candidate
            and re.fullmatch(rf"{backend}-{crop}-off\.[a-zA-Z0-9]+", attempt.name)
            and file(attempt / "verified").is_file()
            and file(attempt / "id").read_text().strip() == str(job)
            and file(attempt / "run").read_text().strip() == str(run)
            and file(attempt / "config").read_text().split()
            == [backend, str(crop), "off", "232", "238", "400", "0"]
        )
        summary = read(run / "summary.json")
        matches(
            summary,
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
        )
        source, draws = summary["provenance"], summary["input_hashes"]
        require(
            source["dispatch_observed"] is True
            and all(
                digest(source[k])
                for k in ("source", "data", "runtime", "instrumentation", "placement")
            )
            and draws.keys()
            == {
                "pdb_id",
                "tokens",
                "crop_sha256",
                "preferred_chain_or_interface",
                "recycles",
            }
            and all(map(digest, draws.values()))
        )
        identities.append((source, draws))
        paths.append(run)
    require(identities[0] == identities[1])
    return crop, paths


def load(path, expected, *, checkpoint=False):
    import torch

    require(digest(expected))
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected)
    if checkpoint and torch.serialization.get_unsafe_globals_in_checkpoint(path):
        # Same fixed registrations as scripts/openbind/check_replay.py.
        # Never derive an allowlist from the input file.
        from openfold3.projects.of3_all_atom import safe_globals  # noqa: F401
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def checkpoint(run):
    receipt = read(run / "verified.json")
    matches(
        receipt,
        global_step=400,
        next_epoch=2,
        model_entries=4890,
        ema_entries=4890,
        adam_slots=4147,
    )
    lr = receipt["lr"]
    require(type(lr) is float and math.isfinite(lr) and lr > 0)
    folder = run / "checkpoints"
    # Lightning can publish last.ckpt as a link to the local epoch checkpoint.
    path = (folder / "last.ckpt").resolve(strict=True)
    require(path.parent == folder and path.suffix == ".ckpt")
    ckpt = load(file(path, 16 << 30), receipt["sha256"], checkpoint=True)
    matches(ckpt, global_step=400, epoch=1)
    matches(ckpt["DataModule"], next_epoch=2, next_dataset_indices={})
    loops = ckpt["loops"]["fit_loop"]
    matches(
        loops["epoch_loop.manual_optimization.optim_step_progress"]["total"],
        completed=400,
    )
    (scheduler,) = ckpt["lr_schedulers"]
    (optimizer,) = ckpt["optimizer_states"]
    (group,) = optimizer["param_groups"]
    matches(scheduler, last_epoch=400, _last_lr=[lr])
    matches(group, lr=lr)
    require(
        len(ckpt["state_dict"])
        == len(ckpt["ema"]["params"])
        == receipt["model_entries"]
        and len(optimizer["state"]) == receipt["adam_slots"]
        and group["params"] == list(range(receipt["adam_slots"]))
        and set(group["params"]) == optimizer["state"].keys()
    )
    hashes = ckpt["openbind_replay_sha256"]
    require(
        type(hashes) is list
        and len(hashes) == len(RANKS)
        and all(map(digest, hashes))
        and len(set(hashes)) == len(RANKS)
    )
    return path, lr, hashes


def uint(value, bits=32):
    return type(value) is int and 0 <= value < 1 << bits


def check_state(state, rank):
    """Check the versioned Python, NumPy and PyTorch 2.10 replay formats."""
    import torch

    require(type(state) is dict and state.keys() == {"identity", *COMPONENTS})
    identity = dict(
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
    )
    require(state["identity"] == identity)
    matches(state["identity"], **identity)
    py, np, recycles = state["python"], state["numpy"], state["recycles"]
    require(type(py) is type(np) is tuple and len(py) == 3 and len(np) == 5)
    require(
        uint(py[0])
        and py[0] == 3
        and type(py[1]) is tuple
        and len(py[1]) == 625
        and (py[2] is None or type(py[2]) is float and math.isfinite(py[2]))
        and np[0] == "MT19937"
        and type(np[1]) is list
        and uint(np[3])
        and np[3] in (0, 1)
        and type(np[4]) is float
        and math.isfinite(np[4])
    )
    for keys, pos in ((py[1][:-1], py[1][-1]), (np[1], np[2])):
        require(
            len(keys) == 624
            and all(map(uint, keys))
            and any(keys)
            and uint(pos)
            and pos <= 624
        )
    require(
        type(recycles) is dict
        and recycles.keys() == {"bit_generator", "state", "has_uint32", "uinteger"}
        and recycles["bit_generator"] == "PCG64"
        and uint(recycles["has_uint32"])
        and recycles["has_uint32"] <= 1
        and uint(recycles["uinteger"])
    )
    pcg = recycles["state"]
    require(
        pcg.keys() == {"state", "inc"}
        and uint(pcg["state"], 128)
        and uint(pcg["inc"], 128)
        and pcg["inc"] % 2 == 1
    )
    generator = torch.Generator(device="cpu")
    length = generator.get_state().numel()
    for key in ("cpu", "loader", "cuda"):
        t = state[key]
        require(
            type(t) is torch.Tensor
            and t.device.type == "cpu"
            and t.dtype == torch.uint8
            and t.layout == torch.strided
            and t.shape == (16 if key == "cuda" else length,)
            and t.stride() == (1,)
            and t.storage_offset() == 0
            and t.untyped_storage().nbytes() == t.numel()
        )
        if key == "cuda":
            # Philox seed and four-aligned offset. No CUDA context needed.
            require(t[8].item() % 4 == 0)
        else:
            require(torch.equal(generator.set_state(t).get_state(), t))


def compare(root, sync_job, receive_job):
    """Redact filesystem, pickle and tensor diagnostics for importers too."""
    try:
        return _compare(root, sync_job, receive_job)
    except Exception:
        raise ValueError("Invalid receiver endpoint") from None


def _compare(root, sync_job, receive_job):
    import torch

    jobs = [sync_job, receive_job]
    require(
        all(type(j) is int and 0 < j < 2**63 for j in jobs) and sync_job != receive_job
    )
    crop, paths = runs(Path(root).resolve(strict=True), jobs)
    first, second = map(checkpoint, paths)
    require(not first[0].samefile(second[0]) and first[1] == second[1])
    folders = [run / "replay/epoch-00002" for run in paths]
    files = [f"rank-{r:05d}.pt" for r in RANKS]
    require(
        all(sorted(p.name for p in folder.iterdir()) == files for folder in folders)
    )
    rows = []
    for rank, name in enumerate(files):
        left = load(file(folders[0] / name), first[2][rank])
        right = load(file(folders[1] / name), second[2][rank])
        check_state(left, rank)
        check_state(right, rank)
        equal = {
            key: torch.equal(left[key], right[key])
            if key in ("cpu", "cuda", "loader")
            else left[key] == right[key]
            for key in COMPONENTS
        }
        rows.append(
            dict(rank=rank, digest_equal=first[2][rank] == second[2][rank], equal=equal)
        )
    matches_by_component = {k: sum(r["equal"][k] for r in rows) for k in COMPONENTS}
    return dict(
        jobs=jobs,
        crop=crop,
        world_size=8,
        global_step=400,
        next_epoch=2,
        digest_equal=first[2] == second[2],
        equal_ranks=matches_by_component,
        equal={k: n == len(rows) for k, n in matches_by_component.items()},
        all_equal=all(n == len(rows) for n in matches_by_component.values()),
        ranks=rows,
    )


def main():
    # Keep import diagnostics, native warnings, and malformed payloads private.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    output, error = os.dup(1), os.dup(2)
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    try:
        require(
            len(sys.argv) == 4
            and all(re.fullmatch("[1-9][0-9]*", s) for s in sys.argv[2:])
        )
        import torch

        torch.set_num_threads(1)
        data = compare(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
        payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
        with os.fdopen(output, "w") as stream:
            print(payload, file=stream)
    except Exception:
        os.write(error, b"Endpoint replay verification failed\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
