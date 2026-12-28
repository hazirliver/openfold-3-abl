"""Read the 16-rank seed-43 CPU audit. No training or timing credit.

Pipe --emit to PYTHONPATH="$CAMPAIGN/src" python3 -BS - JOB in the pilot stage
root. Pipe its anonymous JSON back to --validate JOB for local verification.
The archive alone can verify the report schema, reference hashes and checksum.
Rechecking individual draws and replay states requires the private inputs.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

from scripts.openbind.summarize import require

if "_load_seed" in globals():
    seed = globals()["_load_seed"]()
else:
    from scripts.openbind.profiling import stack_seed_audit as seed

PARENT = "runs/parent-native-384-8529"
REFERENCE = "profiling/repeat-m9t3M1OV/candidate/runs/compare-cueq-384-9130"
MANIFEST = "564907067f976815c3190a92c62f4f6e7f199253cf7ca8bb69d21658c8025465"
BRIDGE = {
    8431: "38baa66ced545f27a85b4c594d6f41615f80b725b6d4e1e6ccdfac9313d6fd3e",
    8432: "40e3c726da9988633099473630918dcfbe4d9d93f5e5daf1eb1e4e0bdb3ecc93",
}
# Checkpoint bytes, then canonical JSON digests for summary, verified and
# dispatch. Only the parent is needed as a restore source. 9130 supplies
# the second epoch's 384-token observations, never 768-token crop hashes.
PINS = (
    (
        "86ac041daba125ab3b948744f5313e136e6dc960011754d71d58b611c54d1e20",
        "f81e9f2a11db0564582004d1f2b33ff455eae7c0f087fa70e46cb94497bc606f",
        "5c1960d7bef4e593ac9a962ce432ca05ce5c89d6e28e66509cc2c26b2da43ad1",
        "99b15770d48a369de510343f4ff2bea499689d93ba746cad6728d49c3a1dd8de",
    ),
    (
        "7a8e959fcaab12ea24a504d47a2e7230b26ea602dfb7040377f5ae45f9463c81",
        "782502e41f250e1563f2a745c8410d966d314af6e26fd3e2d6789463f0a6137e",
        "d16045e1ff050b237c6e3837817bbf9bcd8dd648104fbe786e5c6343a00eaa63",
        "1d8211ef54c36ad093946c43e6609faefa599eec9f05b592c24468b40e6c84bc",
    ),
)


def emit():
    """Supply the primitive ZIP and audit readers to the frozen CPU stage."""
    from textwrap import indent

    code, marker, _ = Path(seed.__file__).read_text().partition("\ndef _configuration(")
    require(marker, "Unexpected seed reader")
    print("def _load_seed():")
    print(indent(code, "    "))
    print("    from types import SimpleNamespace")
    print("    return SimpleNamespace(**locals())")
    print(Path(__file__).read_text())


def _campaign(stage, job):
    source = Path(seed.audit.__file__)
    root = source.parents[3]
    manifest = root / "manifest.sha256"
    require(
        root.parent == stage / "profiling"
        and source == root / "src/scripts/openbind/check_audit.py"
        and Path(sys.modules[seed.load_run.__module__].__file__)
        == source.with_name("summarize.py")
        and seed._digest(manifest) == MANIFEST
        and seed._file(root / "768.id").read_text() == f"{job}\n",
        "Unexpected CPU campaign",
    )
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        # The pinned tree includes empty package markers.
        path = root / name
        require(
            path.resolve(strict=True) == path
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            "Changed CPU source",
        )


def _draws(stage, job):
    old, _ = seed._audit(stage, 8431, 384, 16)
    wide, _ = seed._audit(stage, 8432, 768, 16)
    narrow, _ = seed._audit(stage, 8502, 384, 16)
    target, epochs = seed._audit(stage, job, 768, 16)
    changed, seen = [0, 0], {}
    for rank in range(16):
        for i, record in enumerate(narrow[rank]):
            current, prior = seed._identity(record), seed._identity(old[rank][i])
            require(
                current == seed._identity(target[rank][i])
                and prior == seed._identity(wide[rank][i])
                and seen.setdefault(current[0], current) == current
                and seen.setdefault(prior[0], prior) == prior,
                "Unmatched identities",
            )
            changed[i // 200] += current != prior
            # Same world size and seed + epoch imply identical sampler
            # identities. Random crops are worker-specific.
            if i < 200:
                require(current == seed._identity(old[rank][200 + i]), "Seed bridge")
        require(
            [seed._identity(x) for x in narrow[rank][200:]]
            != [seed._identity(x) for x in old[rank][:200]],
            "Repeated stream",
        )
    heights = [[r["height"] for r in rank[200:]] for rank in target]
    values = {h for rank in heights for h in rank}
    return (
        narrow,
        target,
        dict(
            changed_vs_42=changed,
            audit768_sha256=seed._hash(epochs, canonical=True),
            ordered_draws_sha256=seed._hash([narrow, target], canonical=True),
            heights_sha256=seed._hash(heights),
            prefix_heights_sha256=seed._hash([r[:5] for r in heights]),
            minimum_height=min(values),
            maximum_height=max(values),
            distinct_heights=len(values),
            valid_tokens=sum(r["valid_tokens"] for rank in target for r in rank[200:]),
            timed_valid_tokens=sum(
                r["valid_tokens"] for rank in target for r in rank[220:]
            ),
        ),
    )


def _replay(parent):
    link = parent / "checkpoints/last.ckpt"
    target = link.resolve(strict=True)
    require(
        target.parent == link.parent and seed._digest(target) == PINS[0][0],
        "Unexpected parent checkpoint",
    )
    key = "openbind_replay_sha256"
    hashes = seed._metadata(target, {key})[key]
    folder = parent / "replay/epoch-00001"
    paths = [folder / f"rank-{i:05d}.pt" for i in range(16)]
    require(
        sorted(folder.iterdir()) == paths and len(hashes) == 16, "Wrong replay ranks"
    )
    for rank, path in enumerate(paths):
        require(
            seed._file(path).stat().st_size < 1 << 20
            and seed._digest(path) == hashes[rank],
            "Changed replay",
        )
        state = seed._metadata(path, {"identity", "recycles"})
        require(
            state["identity"]
            == dict(
                format=1,
                rank=rank,
                world_size=16,
                epoch=1,
                step=200,
                data_seed=43,
                workers=1,
                batch_size=1,
                epoch_len=3200,
                device="cuda",
            )
            and seed._hash(state["recycles"], canonical=True) == seed.RECYCLE_STATE,
            "Wrong replay identity or RNG",
        )


def _run(stage, narrow, epoch):
    run = stage / (PARENT, REFERENCE)[epoch]
    source = stage / (PARENT + "/checkpoints/last.ckpt" if epoch else seed.MODEL)
    expected = PINS[0][0] if epoch else seed.WEIGHTS
    checkpoint, *pins = PINS[epoch]
    receipts = [
        seed._load(run / f"{name}.json") for name in ("summary", "verified", "dispatch")
    ]
    require(
        [seed._hash(x, canonical=True) for x in receipts] == pins,
        "Unexpected run receipts",
    )
    saved, verified, _ = receipts
    runtime = "runtime-8399.sha256"
    config = seed._file(run / "runner.yaml").read_text()
    settings = dict(
        output_dir=run,
        restart_checkpoint_path=source.resolve(strict=True),
        seed=43,
        data_seed=43,
        batch_size=1,
        num_workers=1,
        persistent_workers="false",
        epoch_len=3200,
        devices=8,
        num_nodes=2,
        max_epochs=epoch + 1,
        accumulate_grad_batches=1,
        token_budget=384,
        strict_loading="true",
        manual_checkpoint_loading="false" if epoch else "true",
        restore_lr_scheduler="false",
        restore_time_step="false",
        init_from_ema_weights="false",
        learning_rate="0.0003",
        warmup_no_steps=100,
    )
    require(
        all(
            re.findall(rf"(?m)^ +{k}: (.*)$", config) == [str(v)]
            for k, v in settings.items()
        )
        and seed._file(run / runtime).read_bytes()
        == (stage / "env" / runtime).read_bytes()
        and f"{expected}  {source if epoch else source.name}"
        in seed._file(run / "inputs.sha256").read_text().splitlines(),
        "Wrong pilot configuration",
    )
    seed._traces(run / "metrics", 16)
    matched = seed.audit.compare(narrow, run, epoch)
    summary, draws, _, timed, lr = seed.load_run(run)
    provenance = summary["provenance"]
    offset = epoch * 200
    # The pinned 8529 summary predates warmup_seconds. Recompute that
    # single field from the 20 raw warmup updates on all 16 ranks.
    if not epoch:
        require("warmup_seconds" not in saved, "Unexpected parent schema")
        warmup = []
        for rows in seed.audit.traces(run / "metrics", 203):
            first = rows[1:21]
            require(
                [r["step"] for r in first] == list(range(1, 21))
                and all(0 < r["seconds"] < math.inf for r in first),
                "Invalid parent warmup",
            )
            warmup.append(sum(r["seconds"] for r in first))
        saved = saved | {"warmup_seconds": max(warmup)}
    require(
        saved.keys() == summary.keys()
        and matched["matched_samples"] == 3200
        and provenance["source"] == expected
        and provenance["runtime"] == seed.RUNTIME
        and provenance["data"] == seed.PILOT
        and provenance["dispatch_observed"] is True
        and summary["world_size"] == summary["distinct_devices"] == 16
        and summary["finite"] is True
        and summary["precision"] == "bf16-mixed"
        and summary["matmul_precision"] == "high"
        and summary["torch_version"] == "2.10.0+cu128"
        and "H100" in summary["device"]
        and summary["diffusion_samples"] == 32
        and summary["requested_backends"]["use_cueq_triangle_kernels"] is bool(epoch)
        and all(
            math.isclose(saved[k], v, rel_tol=1e-12)
            if type(v) is float
            else saved[k] == v
            for k, v in summary.items()
        )
        and timed == list(range(offset + 21, offset + 201))
        and all(
            math.isclose(lr[s], min(s - 1, 100) / 100 * 0.0003, rel_tol=1e-12)
            for s in draws
        )
        and all(
            type(m["recycles"]) is int
            and m["recycles"] == int(seed.SCHEDULE[s - 1])
            and 0 <= m["grad_norm"] < math.inf
            and all(math.isfinite(x) for x in m["components"].values())
            for s, batch in draws.items()
            for m in batch
        )
        and verified["sha256"] == checkpoint
        and verified["global_step"] == offset + 200
        and verified["next_epoch"] == epoch + 1
        and verified["lr"] == lr[offset + 200]
        and verified["model_entries"] == verified["ema_entries"] == 4890
        and verified["adam_slots"] == 4147
        and all(
            0 < verified[k]["trunk_max_abs"] < math.inf
            for k in ("online_delta", "ema_delta")
        ),
        "Unmatched pilot run",
    )


def _fixed(job):
    require(type(job) is int and job > 9662, "Unexpected CPU job")
    return dict(
        seed=43,
        ranks=16,
        epochs=2,
        samples_per_epoch=3200,
        audit384=8502,
        audit768=job,
        parent_job=8529,
        schedule_job=9130,
        matched_across_crops=6400,
        matched_seed_bridge=3200,
        matched_parent_samples=3200,
        matched_schedule_samples=3200,
        replay_ranks=16,
        manifest_sha256=MANIFEST,
        audit384_sha256=seed.REFERENCES[8502],
        checkpoint_sha256=PINS[0][0],
        schedule_checkpoint_sha256=PINS[1][0],
        parent_recycles_sha256=seed._hash([[int(r)] * 16 for r in seed.SCHEDULE[:200]]),
        recycles_sha256=seed._hash([[int(r)] * 16 for r in seed.SCHEDULE[200:]]),
    )


def validate(report, job):
    fixed = _fixed(job)
    hashes = {
        "audit768_sha256",
        "ordered_draws_sha256",
        "heights_sha256",
        "prefix_heights_sha256",
    }
    counts = {
        "minimum_height",
        "maximum_height",
        "distinct_heights",
        "valid_tokens",
        "timed_valid_tokens",
    }
    require(
        report.keys()
        == fixed.keys() | hashes | counts | {"changed_vs_42", "receipt_sha256"}
        and all(type(report[k]) is type(v) and report[k] == v for k, v in fixed.items())
        and all(re.fullmatch("[0-9a-f]{64}", report[k]) for k in hashes)
        and all(type(report[k]) is int and report[k] > 0 for k in counts)
        and type(report["changed_vs_42"]) is list
        and len(report["changed_vs_42"]) == 2
        and all(type(n) is int and 0 < n <= 3200 for n in report["changed_vs_42"])
        and report["distinct_heights"]
        <= min(3200, report["maximum_height"] - report["minimum_height"] + 1)
        and (report["distinct_heights"] == 1)
        == (report["minimum_height"] == report["maximum_height"])
        and 2880 <= report["timed_valid_tokens"] <= 2880 * 768
        and 320 <= report["valid_tokens"] - report["timed_valid_tokens"] <= 320 * 768
        and report["receipt_sha256"]
        == seed._hash(
            {k: v for k, v in report.items() if k != "receipt_sha256"}, canonical=True
        ),
        "Invalid audit report",
    )
    return report


def extract(stage, job):
    stage = Path(stage).resolve(strict=True)
    report = _fixed(job)
    previous = seed.audit.RANKS
    refs = seed.REFERENCES.copy()
    try:
        seed.audit.RANKS = 16
        seed.REFERENCES.update(BRIDGE)
        _campaign(stage, job)
        seed._pilot(stage)
        narrow, target, stats = _draws(stage, job)
        seed.audit.preflight(stage / PARENT, narrow, 384, 43)
        seed.audit.preflight(stage / PARENT, target, 768, 43)
        require(
            seed._file(stage / "weights.sha256").read_text().split()
            == [seed.WEIGHTS, seed.MODEL]
            and seed._digest(stage / seed.MODEL) == seed.WEIGHTS,
            "Unexpected starting weights",
        )
        _run(stage, narrow, 0)
        _run(stage, narrow, 1)
        _replay(stage / PARENT)
        report.update(stats)
        report["receipt_sha256"] = seed._hash(report, canonical=True)
        return validate(report, job)
    finally:
        seed.audit.RANKS = previous
        seed.REFERENCES.clear()
        seed.REFERENCES.update(refs)


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        if args == ["--emit"]:
            emit()
        else:
            require(
                (len(args) == 1 or len(args) == 2 and args[0] == "--validate")
                and re.fullmatch("[1-9][0-9]*", args[-1]),
                "Unexpected arguments",
            )
            job = int(args[-1])
            result = (
                extract(Path.cwd(), job)
                if len(args) == 1
                else validate(json.load(sys.stdin, object_pairs_hook=seed._unique), job)
            )
            print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
    except Exception as exc:
        tb = exc.__traceback__
        # Identify the calling check without leaking the input or error text.
        while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == __file__:
            tb = tb.tb_next
        sys.exit(f"CPU audit failed in {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}")
