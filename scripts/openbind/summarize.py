"""Summarize a completed OF3 pilot, optionally against a reference directory.

Use the same parent checkpoint, runtime and hardware for speed comparisons.
Hashes cover logged input identities and recycle counts. They cannot verify
template, MSA or noise equivalence, or prove the actual kernel dispatch.
"""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rank(path, rank, world):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    require(events and events[0]["event"] == "start", f"Missing start in {path}")
    start = events[0]
    start.setdefault("matmul_precision", None)
    require(start["world_size"] == world, f"Missing or extra ranks in {path.parent}")
    require(all(e["rank"] == rank for e in events), f"Wrong rank in {path}")
    steps, epochs, timed = {}, [], []
    step, epoch = start["step"], start["epoch"]
    epoch_start = step
    for event in events[1:-1]:
        if event["event"] == "update":
            step += 1
            require(event["local_step"] == step - start["step"], f"Step gap in {path}")
            require(event["microbatches"], f"Missing samples at step {step}")
            steps[step] = event
        elif event["event"] == "epoch_end":
            count, seconds = event["timed_updates"], event["timed_seconds"]
            require(0 <= count <= step - epoch_start, f"Invalid timed count in {path}")
            require(
                (seconds > 0 if count else seconds == 0), f"Invalid timer in {path}"
            )
            timed.extend(range(step - count + 1, step + 1))
            epochs.append((step, seconds))
            epoch_start = step
        else:
            raise ValueError(f"Unexpected {event['event']} event in {path}")
        require(event["step"] == step and event["epoch"] == epoch, f"Gap in {path}")
        if event["event"] == "epoch_end":
            epoch += 1
    require(steps and epoch_start == step, f"Missing updates or epoch_end in {path}")
    end = events[-1]
    require(end["event"] == "end" and end["step"] == step, f"Missing end in {path}")
    return start, steps, epochs, timed


def fingerprint(rows):
    # Each outer list is an update, then rank-ordered samples within it.
    fields = (
        "pdb_id",
        "tokens",
        "crop_sha256",
        "preferred_chain_or_interface",
        "recycles",
    )
    hashes = {}
    for field in fields:
        trace = [[sample.get(field) for sample in update] for update in rows]
        if any(v is None for update in trace for v in update):
            hashes[field] = None
        else:
            hashes[field] = hashlib.sha256(json.dumps(trace).encode()).hexdigest()
    return hashes


def mean(values):
    return statistics.fmean(values) if values and None not in values else None


def provenance(directory, settings, assignments):
    """Read only digests and counts, never publish infrastructure identifiers."""
    result = {}
    inputs = directory / "inputs.sha256"
    if inputs.is_file():
        hashes = {}
        for line in inputs.read_text().splitlines():
            digest, path = line.split("  ", 1)
            require(len(digest) == 64, "Invalid input digest")
            name = Path(path).name
            if name.endswith((".pt", ".ckpt")):
                name = "source"
            elif name.endswith(".sha256"):
                name = "data"
            require(name not in hashes, f"Duplicate digest {name}")
            hashes[name] = digest
        require(
            {"source", "data", "runner.yaml"} <= hashes.keys(),
            "Incomplete input digests",
        )
        runner = (directory / "runner.yaml").read_bytes()
        require(
            hashlib.sha256(runner).hexdigest() == hashes.pop("runner.yaml"),
            "Runner config changed",
        )
        result["source"] = hashes.pop("source")
        result["data"] = hashes.pop("data")
        if hashes:
            result["instrumentation"] = hashlib.sha256(
                json.dumps(hashes, sort_keys=True).encode()
            ).hexdigest()
    archives = list(directory.glob("runtime-*.sha256"))
    if archives:
        (archive,) = archives
        result["runtime"] = archive.read_text().split()[0]
    if all(assignments):
        result["placement"] = hashlib.sha256(
            json.dumps(assignments).encode()
        ).hexdigest()
    dispatch = directory / "dispatch.json"
    if dispatch.is_file():
        calls = json.loads(dispatch.read_text())
        flags = settings["requested_backends"]
        turbo = settings.get("turbo_backend")
        if turbo:
            require(not any(flags.values()), "Conflicting triangle backends")
            required = {
                "turboatt": ("turbo_attention", "_combine_projections"),
                "turbomul": ("_attention", "turbo_trimul"),
                "turbo": ("turbo_attention", "turbo_trimul"),
            }[turbo]
        elif flags.get("use_cueq_triangle_kernels"):
            required = ("_cueq_triangle_attn", "_cueq_triangle_mult")
        elif flags.get("use_triton_triangle_kernels"):
            required = ("_triton_evo_attn", "_combine_projections")
        elif "TriangleAttention" in calls and not any(flags.values()):
            required = ("TriangleAttention", "TriangleMultiplicativeUpdate")
        elif not any(flags.values()):
            required = ("_attention", "_combine_projections")
        else:
            required = ()
        result["dispatch_observed"] = bool(required) and all(
            calls.get(key, 0) > 0 for key in required
        )
    return result


def load_run(directory):
    root = directory / "metrics"
    files = sorted(root.glob("rank-*.jsonl"))
    require(files and not any(root.glob("rank-*.partial")), f"Incomplete {root}")
    ranks = []
    for rank, path in enumerate(files):
        require(path.name == f"rank-{rank:05d}.jsonl", f"Missing rank {rank}")
        ranks.append(read_rank(path, rank, len(files)))
    start, steps, epochs, timed = ranks[0]
    for config, *_ in ranks:
        config.setdefault("turbo_backend", None)
    assignments = [rank[0].get("device_assignment") for rank in ranks]
    if any(assignments):
        require(
            all(assignments) and len(set(assignments)) == len(ranks),
            "Missing or duplicate GPU assignment",
        )
    settings = (
        "world_size",
        "step",
        "epoch",
        "requested_backends",
        "turbo_backend",
        "diffusion_samples",
        "precision",
        "matmul_precision",
        "torch_version",
        "device",
    )
    for config, rows, windows, measured in ranks[1:]:
        require(all(start[k] == config[k] for k in settings), "Settings differ by rank")
        require(rows.keys() == steps.keys() and timed == measured, "Rank steps differ")
        require([e[0] for e in windows] == [e[0] for e in epochs], "Epochs differ")
        for step, row in rows.items():
            require(
                row["lr"] == steps[step]["lr"]
                and len(row["microbatches"]) == len(steps[step]["microbatches"]),
                f"LR or local batch size differs at update {step}",
            )

    records = {s: [rank[1][s] for rank in ranks] for s in steps}
    samples = {
        s: [m for r in rows for m in r["microbatches"]] for s, rows in records.items()
    }
    all_rows = [row for rows in records.values() for row in rows]
    losses = {
        s: mean([m["components"]["loss"] for m in batch])
        for s, batch in samples.items()
    }
    norms = [
        m["grad_norm"]
        for batch in samples.values()
        for m in batch
        if m.get("grad_norm") is not None
    ]
    finite = all(row["finite"] and row["loss"] is not None for row in all_rows)
    finite = finite and None not in losses.values()
    width = min(20, max(1, len(steps) // 2))
    values = list(losses.values())
    seconds = sum(max(rank[2][i][1] for rank in ranks) for i in range(len(epochs)))
    cadence = sorted(max(r["seconds"] for r in records[s]) for s in timed)
    count = len(timed)
    summary = {
        "run": directory.name,
        "complete": True,
        "distinct_devices": len(set(assignments)) if all(assignments) else None,
        "provenance": provenance(directory, start, assignments),
        "finite": finite,
        **{k: start[k] for k in settings if k not in ("step", "epoch")},
        "start_step": start["step"],
        "end_step": max(steps),
        "updates": len(steps),
        "crops": sum(map(len, samples.values())),
        "input_hashes": fingerprint(samples.values()),
        "loss_window_updates": width,
        "mean_loss_first": mean(values[:width]),
        "mean_loss_last": mean(values[-width:]),
        "mean_loss": mean(values),
        "mean_preclip_grad_norm": mean(norms),
        "max_preclip_grad_norm": max(norms, default=None),
        "warmup_seconds": max(
            sum(r["seconds"] for s, r in rank[1].items() if s not in timed)
            for rank in ranks
        ),
        "first_update_seconds": max(r["seconds"] for r in records[min(steps)]),
        "all_updates_seconds": max(
            sum(r["seconds"] for r in rank[1].values()) for rank in ranks
        ),
        "timed_updates": count,
        "timed_seconds": seconds,
        "seconds_per_update": seconds / count if count else None,
        "crops_per_second": sum(len(samples[s]) for s in timed) / seconds
        if count
        else None,
        "p50_max_rank_seconds": statistics.median(cadence) if count else None,
        "p95_max_rank_seconds": cadence[math.ceil(0.95 * count) - 1] if count else None,
    }
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        summary[key] = max((r[key] for r in all_rows if key in r), default=None)
    return summary, samples, losses, timed, {s: r["lr"] for s, r in steps.items()}


def compare(run, reference):
    result, samples, losses, timed, lr = run
    ref, ref_samples, ref_losses, ref_timed, ref_lr = reference
    # A resumed run can also be checked against the tail of an uninterrupted run.
    coverage = samples.keys() <= ref_samples.keys()
    hashes = fingerprint([ref_samples[s] for s in samples]) if coverage else {}
    matches = {
        k: v is not None and hashes.get(k) == v
        for k, v in result["input_hashes"].items()
    }
    paired = all(matches.values()) and result["world_size"] == ref["world_size"]
    finite = result["finite"] and ref["finite"]
    a, b = result["provenance"], ref["provenance"]
    matched = {
        k: bool(a.get(k)) and a.get(k) == b.get(k)
        for k in ("source", "data", "runtime", "instrumentation", "dispatch_observed")
    }
    same_devices = bool(a.get("placement")) and a["placement"] == b.get("placement")
    comparable = (
        paired
        and finite
        and all(matched.values())
        and timed
        and timed == ref_timed
        and result["matmul_precision"] is not None
        and result["matmul_precision"] == ref["matmul_precision"]
        and lr == ref_lr
        and all(
            result[k] == ref[k]
            for k in ("precision", "torch_version", "diffusion_samples", "device")
        )
    )
    return {
        "reference": ref["run"],
        "reference_finite": ref["finite"],
        "input_matches": matches,
        "provenance_matches": matched,
        "same_rank_placement": same_devices,
        "lr_matches": coverage and all(lr[s] == ref_lr[s] for s in lr),
        "max_abs_mean_loss_delta": max(abs(losses[s] - ref_losses[s]) for s in losses)
        if paired and finite
        else None,
        "speedup": ref["timed_seconds"] / result["timed_seconds"]
        if comparable and same_devices
        else None,
        "cross_node_ratio": ref["timed_seconds"] / result["timed_seconds"]
        if comparable and not same_devices and a.get("placement") and b.get("placement")
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    try:
        run = load_run(args.run_dir)
        result = run[0]
        if args.reference:
            result["comparison"] = compare(run, load_run(args.reference))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(json.dumps({"complete": False, "error": str(exc)}))
        raise SystemExit(2) from exc
    if not result["finite"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
