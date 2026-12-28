"""Verify the independent eight-rank pilot draw and optional step-200 parent.

In the private stage root, with the trusted pilot source on PYTHONPATH, run
python3 -BS -m scripts.openbind.profiling.stack_seed_audit AUDIT384 AUDIT768 [PARENT].
Read only. The parent check streams the checkpoint once for verification and
inspects primitive metadata in Torch ZIPs without loading pickle objects.
"""

import hashlib
import json
import math
import pickletools
import re
import sys
from pathlib import Path
from zipfile import ZipFile

from scripts.openbind import check_audit as audit
from scripts.openbind.summarize import load_run, require

# SHA256 of canonical check_audit epoch summaries in the published archives.
REFERENCES = {
    8047: "6ae2b64364dd1f99fd0f9f660e3d386b58898655e656a1eff357a9f6d416fc59",
    8050: "96fd1fac8a204dd40ceefef851d1f151bfe3f5df41b91e7f0ed475a376ba44df",
    8502: "e48afc5f27508cd59fc5cd7063355d84f203acb8137795a46b1c5f7222948a46",
}
PILOT = "b39f0815854ba03cc816a21540b023f2adfff83aa0df47223c3c7282858132e8"
RUNTIME = "520646b08e56c68b5fffa8027d7a9bdb8f1065d80b8b02a9068df18fa216cc9e"
WEIGHTS = "bd43301c011d5f87580d3e8b548658869433e4488399feb03035ba248f8e29e4"
MODEL = "of3-ob-2025-06-30-174k.pt"
# PCG64 default_rng(43), one scalar integers(0, 4) call per update.
# The second epoch agrees with the seed-43 schedule in hopper_flops.py.
SCHEDULE = (
    "22102013123033111121031301313110112303121133322333"
    "00203300013122202102202132012111102220223012030110"
    "01012230200311322323031100001132323333210032330312"
    "12133212012131330233123222322013301221213312212223"
    "31133331221020333331112121020312232321032231020322"
    "11031202332302312010311003103001020030133233201330"
    "32130020322112323332331303012003311320000131003301"
    "10001032230201333120113000102121321312333302302033"
)
RECYCLE_STATE = "877ce54d3c15d500e9f0ea1d369dca25dce3740d8fd4bbd0fb4646bcb49ebd5e"


def _hash(obj, *, canonical=False):
    options = dict(sort_keys=True, separators=(",", ":")) if canonical else {}
    return hashlib.sha256(
        json.dumps(obj, allow_nan=False, **options).encode()
    ).hexdigest()


def _file(path):
    require(
        path.resolve(strict=True) == path
        and path.is_file()
        and path.stat().st_size > 0,
        "Missing or linked input",
    )
    return path


def _digest(path):
    digest = hashlib.sha256()
    with _file(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate field")
    return result


def _load(path):
    return json.loads(_file(path).read_bytes(), object_pairs_hook=_unique)


def _traces(path, ranks):
    files = [path / f"rank-{r:05d}.jsonl" for r in range(ranks)]
    require(sorted(path.glob("rank-*")) == files, "Incomplete ranks")
    for file in files:
        for line in _file(file).read_text().splitlines():
            row = json.loads(line, object_pairs_hook=_unique)
            if row.get("event") == "update":
                (draw,) = row["microbatches"]
                require(
                    row["finite"] is True
                    and 0 < row["seconds"] < math.inf
                    and row["loss"] == draw["components"]["loss"]
                    and row["grad_norm"] == draw["grad_norm"],
                    "Invalid parent update",
                )


def _audit(stage, job, crop, ranks=8):
    folder = stage / f"audit-{job}"
    _traces(folder, ranks)
    rows, epochs = audit.load_audit(folder, 2)
    if job in REFERENCES:
        require(_hash(epochs, canonical=True) == REFERENCES[job], "Wrong reference")
    fields = {*audit.FIELDS, "rank", "epoch", "batch_idx", "datapoint_index"}
    if job not in REFERENCES:
        fields.add("height")
    for rank in rows:
        for row in rank:
            require(
                row.keys() == fields
                and row["tokens"] == crop
                and all(
                    type(row[k]) is int
                    for k in (
                        "rank",
                        "epoch",
                        "batch_idx",
                        "datapoint_index",
                        "tokens",
                        "valid_tokens",
                    )
                )
                and type(row.get("height", 1)) is int
                and row.get("height", 1) > 0,
                "Unexpected audit fields or shape",
            )
    return rows, epochs


def _identity(row):
    return (
        row["datapoint_index"],
        row["pdb_id"][0],
        row["preferred_chain_or_interface"][0],
    )


def _draws(stage, small, large):
    audit.RANKS = 16
    reference, _ = _audit(stage, 8502, 384, 16)
    table = {r["datapoint_index"]: _identity(r) for rank in reference for r in rank}
    audit.RANKS = 8
    old, _ = _audit(stage, 8047, 384)
    old_768, _ = _audit(stage, 8050, 768)
    current, a = _audit(stage, small, 384)
    target, b = _audit(stage, large, 768)
    shared = set(table)
    overlap = set()
    changed = [0, 0]
    for rank in range(8):
        for i, row in enumerate(current[rank]):
            key = _identity(row)
            index = key[0]
            require(
                key == _identity(target[rank][i])
                and table.setdefault(index, key) == key
                and _identity(old[rank][i]) == _identity(old_768[rank][i]),
                "Unmatched ordered draws",
            )
            prior = _identity(old[rank][i])
            require(
                table.setdefault(prior[0], prior) == prior, "Inconsistent shared index"
            )
            if index in shared:
                overlap.add(index)
            changed[i // 200] += key != prior
            # OF3DistributedSampler seeds with seed+epoch before drawing
            # epoch_len items. The bridge holds only at equal world sizes,
            # and applies to sampler identities, never to worker-generated crops.
            if i < 200:
                require(key == _identity(old[rank][i + 200]), "Seed bridge failed")
    require(
        overlap
        and min(changed) > 0
        and all(
            [_identity(r) for r in x[200:]] != [_identity(r) for r in y[:200]]
            for x, y in zip(current, old, strict=True)
        ),
        "Repeated draw stream",
    )
    heights = [[r["height"] for r in rank[200:]] for rank in target]
    result = dict(
        seed=43,
        ranks=8,
        audit384=small,
        audit768=large,
        epochs=2,
        samples_per_epoch=1600,
        matched_across_crops=3200,
        matched_seed_bridge=1600,
        changed_vs_42=changed,
        shared_indices_8502=len(overlap),
        audit384_sha256=_hash(a, canonical=True),
        audit768_sha256=_hash(b, canonical=True),
        # The standard epoch summaries exclude indices and heights. Also
        # bind every field of both traces across the two verification calls.
        ordered_draws_sha256=_hash([current, target], canonical=True),
        heights_sha256=_hash(heights),
        prefix_heights_sha256=_hash([r[:5] for r in heights]),
        recycles_sha256=_hash([[int(r)] * 8 for r in SCHEDULE[200:]]),
    )
    return result, current, target


def _tokens(payload):
    """Inspect protocol-2 scalar operands. Never execute a pickle instruction."""
    memo = {}
    previous = None
    for op, arg, _ in pickletools.genops(payload):
        name = op.name
        if name in ("BINPUT", "LONG_BINPUT"):
            if previous is not None:
                memo[arg] = previous
            continue
        if name in ("BINGET", "LONG_BINGET") and arg in memo:
            name, arg = "BINUNICODE", memo[arg]
        previous = arg if name == "BINUNICODE" else None
        yield name, arg


def _primitive(tokens, depth=0):
    require(depth < 4, "Unexpected metadata depth")
    name, arg = next(tokens)
    if name in ("BINUNICODE", "BININT", "BININT1", "BININT2", "LONG1"):
        return arg
    require(
        name in ("EMPTY_DICT", "EMPTY_LIST") and next(tokens)[0] == "MARK",
        "Unexpected replay metadata type",
    )
    values = {} if name == "EMPTY_DICT" else []
    for op, key in tokens:
        if (
            name == "EMPTY_DICT"
            and op == "SETITEMS"
            or name == "EMPTY_LIST"
            and op == "APPENDS"
        ):
            return values
        require(op == "BINUNICODE" and len(values) < 16, "Bad metadata item")
        if name == "EMPTY_DICT":
            require(key not in values, "Duplicate metadata item")
            values[key] = _primitive(tokens, depth + 1)
        else:
            values.append(key)
    raise ValueError("Incomplete metadata")


def _metadata(path, names):
    with ZipFile(_file(path)) as archive:
        (meta,) = [m for m in archive.infolist() if m.filename.endswith("/data.pkl")]
        require(meta.file_size < (64 << 20), "Oversized metadata")
        tokens = _tokens(archive.read(meta))
    result = {}
    for op, key in tokens:
        if op == "BINUNICODE" and key in names:
            require(key not in result, "Duplicate metadata key")
            result[key] = _primitive(tokens)
    require(result.keys() == names, "Missing metadata")
    return result


def _replay(parent, verified):
    ckpt = parent / "checkpoints/last.ckpt"
    require(ckpt.resolve().parent == ckpt.parent, "External checkpoint link")
    target = ckpt.resolve(strict=True)
    require(_digest(target) == verified["sha256"], "Checkpoint changed")
    key = "openbind_replay_sha256"
    hashes = _metadata(target, {key})[key]
    folder = parent / "replay/epoch-00001"
    paths = [folder / f"rank-{r:05d}.pt" for r in range(8)]
    require(
        sorted(folder.iterdir()) == paths and len(hashes) == 8, "Wrong replay ranks"
    )
    for rank, path in enumerate(paths):
        require(
            _file(path).stat().st_size < 1 << 20 and _digest(path) == hashes[rank],
            "Changed replay sidecar",
        )
        state = _metadata(path, {"identity", "recycles"})
        require(
            state["identity"]
            == dict(
                format=1,
                rank=rank,
                world_size=8,
                epoch=1,
                step=200,
                data_seed=43,
                workers=1,
                batch_size=1,
                epoch_len=1600,
                device="cuda",
            )
            and _hash(state["recycles"], canonical=True) == RECYCLE_STATE,
            "Incompatible replay or RNG",
        )
    return len(paths)


def _pilot(stage):
    manifest = stage / "pilot.sha256"
    subset = stage / "pilot/train_pdb_subset.yaml"
    runtime = stage / "env/runtime-8399.sha256"
    require(
        _digest(manifest) == PILOT
        and _file(stage / "pilot.verified").read_text().split()
        == [PILOT, manifest.name]
        and f"{_digest(subset)}  pilot/{subset.name}"
        in manifest.read_text().splitlines()
        and _file(runtime).read_text().split() == [RUNTIME, "runtime-8399.tar"],
        "Unrecognized pilot or runtime manifest",
    )


def _configuration(stage, parent):
    weights = stage / MODEL
    config = _file(parent / "runner.yaml")
    text = config.read_text()
    for name, value in dict(
        seed=43,
        data_seed=43,
        devices=8,
        num_nodes=1,
        batch_size=1,
        persistent_workers="false",
        num_workers=1,
        epoch_len=1600,
        max_epochs=1,
        precision="bf16-mixed",
        fp32_matmul_precision="high",
        output_dir=parent,
        restart_checkpoint_path=weights,
        accumulate_grad_batches=1,
    ).items():
        require(
            re.findall(rf"(?m)^  {name}: (.*)$", text) == [str(value)],
            "Wrong configuration",
        )
    for key, value in dict(
        token_budget=384,
        warmup_no_steps=100,
        learning_rate="0.0003",
        manual_checkpoint_loading="true",
        strict_loading="true",
        restore_lr_scheduler="false",
        restore_time_step="false",
        init_from_ema_weights="false",
    ).items():
        require(
            re.findall(rf"(?m)^ +{key}: (.*)$", text) == [str(value)],
            "Unexpected parent initialization",
        )
    require(
        _file(stage / "weights.sha256").read_text().split() == [WEIGHTS, MODEL]
        and _digest(weights) == WEIGHTS,
        "Unexpected starting checkpoint",
    )
    expected = [f"{_digest(path)}  {path}" for path in (config, stage / "pilot.sha256")]
    for name in ("metrics", "dispatch", "pilot_rank", "replay", "turbo"):
        path = Path(audit.__file__).parent / f"{name}.py"
        expected.append(f"{_digest(path)}  scripts/openbind/{name}.py")
    expected.append(f"{WEIGHTS}  {MODEL}")
    require(
        _file(parent / "inputs.sha256").read_text().splitlines() == expected
        and _file(parent / "runtime-8399.sha256").read_bytes()
        == (stage / "env/runtime-8399.sha256").read_bytes(),
        "Changed parent inputs",
    )


def _parent(stage, job, original, target):
    parent = stage / "runs" / f"parent-cueq-384-{job}"
    _configuration(stage, parent)
    _traces(parent / "metrics", 8)
    verified = _load(parent / "verified.json")
    saved = _load(parent / "summary.json")
    audit.preflight(parent, original, 384, 43)
    audit.preflight(parent, target, 768, 43)
    matched = audit.compare(original, parent, 0)
    summary, draws, _, timed, lr = load_run(parent)
    require(
        all(
            math.isclose(saved[k], v, rel_tol=1e-12)
            if type(v) is float
            else saved[k] == v
            for k, v in summary.items()
        )
        and summary["distinct_devices"] == 8
        and summary["precision"] == "bf16-mixed"
        and summary["matmul_precision"] == "high"
        and summary["torch_version"] == "2.10.0+cu128"
        and "H100" in summary["device"]
        and summary["turbo_backend"] is None
        and summary["diffusion_samples"] == 32
        and summary["requested_backends"]
        == dict(
            use_cueq_triangle_kernels=True,
            use_triton_triangle_kernels=False,
            use_deepspeed_evo_attention=False,
        )
        and summary["provenance"]["dispatch_observed"] is True
        and timed == list(range(21, 201))
        and all(
            math.isclose(lr[s], min(s - 1, 100) / 100 * 0.0003, rel_tol=1e-12)
            for s in draws
        )
        and all(
            type(m["recycles"]) is int
            and m["recycles"] == int(SCHEDULE[s - 1])
            and math.isfinite(m["grad_norm"])
            and m["grad_norm"] >= 0
            and all(math.isfinite(v) for v in m["components"].values())
            for s, batch in draws.items()
            for m in batch
        ),
        "Unverified parent progress",
    )
    calls = _load(parent / "dispatch.json")
    require(
        calls
        == dict(
            _attention=866,
            _combine_projections=64,
            _cueq_triangle_attn=496,
            _cueq_triangle_mult=432,
        )
        and all(type(n) is int for n in calls.values())
        and verified["lr"] == lr[200]
        and verified["model_entries"] == verified["ema_entries"] == 4890
        and verified["adam_slots"] == 4147
        and all(
            0 < verified[key]["trunk_max_abs"] < math.inf
            for key in ("online_delta", "ema_delta")
        ),
        "Unexpected dispatch or checkpoint",
    )
    return dict(
        parent_job=job,
        matched_parent_samples=matched["matched_samples"],
        replay_ranks=_replay(parent, verified),
        checkpoint_sha256=verified["sha256"],
        parent_recycles_sha256=summary["input_hashes"]["recycles"],
    )


def extract(stage: Path, audit384: int, audit768: int, parent: int | None = None):
    previous = audit.RANKS
    try:
        jobs = [audit384, audit768] + ([] if parent is None else [parent])
        require(
            all(type(j) is int and j > 8502 for j in jobs)
            and len(set(jobs)) == len(jobs),
            "Unexpected job ID",
        )
        root = Path(stage).resolve(strict=True)
        _pilot(root)
        result, original, target = _draws(root, audit384, audit768)
        if parent is not None:
            result.update(_parent(root, parent, original, target))
        return result
    except Exception:
        raise ValueError("Invalid seed-43 pilot evidence") from None
    finally:
        audit.RANKS = previous


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        require(
            len(args) in (2, 3) and all(re.fullmatch("[1-9][0-9]*", j) for j in args),
            "Expected audit jobs and optional parent",
        )
        print(
            json.dumps(
                extract(Path.cwd(), *map(int, args)), allow_nan=False, sort_keys=True
            )
        )
    except Exception:
        sys.exit("Seed-43 audit verification failed")
