"""Recheck one sequential control and clocked replay job using JSON receipts.

Modes cover a timed observer, two controls or two model-entry probes with
optional first-forward, detached reduction or checkpoint restart comparisons.
Run from the private staging root with PYTHONPATH pointing at its src.
The launcher authenticates the files and runs check_replay.py. This reader
never opens a checkpoint. All five new updates precede the timed window.
Run order, filesystem cache and startup can affect the observed durations.
The combined restart brackets all arms through the same checkpoint checks.
Only the final arm runs endpoint comparisons after that boundary. With
--restart-recheck the draw values are ordered control, repeat, recheck.
"""

import json
import math
import os
import re
import sys
from pathlib import Path

from scripts.openbind import summarize
from scripts.openbind.profiling import rank_clock_replay

COUNTS = dict(
    online="model_entries",
    ema="ema_entries",
    exp_avg="adam_slots",
    exp_avg_sq="adam_slots",
)
STEPS = range(6, 11)


def require(condition):
    if not condition:
        raise ValueError("Invalid replay benchmark evidence")


def read(path):
    return json.loads(path.read_bytes())


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def digest(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value)


def progress(row):
    require(
        type(row["global_step"]) is int
        and row["global_step"] == 10
        and type(row["next_epoch"]) is int
        and row["next_epoch"] == 2
        and finite(row["lr"])
        and row["lr"] > 0
    )


def verified(run):
    row = read(run / "verified.json")
    progress(row)
    require(digest(row["sha256"]) and row["model_entries"] == row["ema_entries"])
    for key in COUNTS.values():
        require(type(row[key]) is int and row[key] > 0)
    for key in ("online_delta", "ema_delta"):
        change = row[key]
        require(
            finite(change["trunk_max_abs"])
            and finite(change["max_abs"])
            and 0 < change["trunk_max_abs"] <= change["max_abs"]
            and type(change["changed"]) is int
            and 0 < change["changed"] <= row["model_entries"]
        )
    return row


def endpoint(row, receipts):
    progress(row)
    require(
        type(row["world_size"]) is int
        and row["world_size"] == 8
        and row["rng_equal"] is True
        and row["rng_changed_ranks"] == {}
        and type(row["rng_digest_equal"]) is bool
        and all(row["lr"] == proof["lr"] for proof in receipts)
    )
    groups = {}
    for key, count in COUNTS.items():
        current = row[key]
        changed, total = current["changed"], current["tensors"]
        require(
            type(changed) is type(total) is int
            and 0 <= changed <= total
            and all(proof[count] == total for proof in receipts)
            and current["bitwise_equal"] is (changed == 0)
        )
        # The private worst-tensor key can be an arbitrary string.
        values = {k: current[k] for k in ("max_abs", "rms", "relative_l2")}
        require(
            all(finite(v) and v >= 0 for v in values.values())
            and values["rms"] <= values["max_abs"]
            and (values["max_abs"] > 0 or not any(values.values()))
            and (changed or not any(values.values()))
        )
        groups[key] = dict(changed=changed, tensors=total, **values)
    equal = not any(g["changed"] for g in groups.values())
    if any(g["max_abs"] for g in groups.values()):
        expected = "numerical_drift"
    elif not equal or not row["rng_digest_equal"]:
        expected = "representation_drift"
    else:
        expected = "bitwise_equal"
    require(row["status"] == expected)
    return dict(
        global_step=10,
        next_epoch=2,
        lr=row["lr"],
        rng_equal=True,
        rng_digest_equal=row["rng_digest_equal"],
        all_tensors_bitwise_equal=equal,
        **groups,
    )


def checkpoint(run):
    # Lightning can fall back to copying when link creation fails.
    folder = run / "checkpoints"
    name = os.readlink(folder / "last.ckpt")
    require(Path(name).name == name and name.endswith(".ckpt"))
    target = folder / name
    require(
        target.resolve(strict=True) == target
        and target.is_file()
        and target.stat().st_size > 0
    )
    return target


def arm(run, clocks=None):
    data = summarize.load_run(run)
    summary, samples, losses, timed, learning_rates = data
    saved = read(run / "summary.json")
    require(saved.keys() == summary.keys())
    for key, value in summary.items():
        # A system Python and the training venv may use different float sums.
        if type(value) is float:
            require(
                finite(saved[key]) and math.isclose(value, saved[key], rel_tol=1e-12)
            )
        else:
            require(value == saved[key])
    require(
        summary["complete"] is summary["finite"] is True
        and summary["world_size"] == summary["distinct_devices"] == 8
        and summary["start_step"] == summary["updates"] == 5
        and summary["end_step"] == 10
        and summary["crops"] == 40
        and list(samples) == list(STEPS)
        and not timed
        and summary["timed_updates"] == summary["timed_seconds"] == 0
        and 0
        < summary["first_update_seconds"]
        < summary["all_updates_seconds"]
        == summary["warmup_seconds"]
    )
    require(
        summary["matmul_precision"] == "high"
        and summary["precision"] == "bf16-mixed"
        and summary["diffusion_samples"] == 32
        and summary["turbo_backend"] is None
        and summary["requested_backends"]
        == dict(
            use_cueq_triangle_kernels=True,
            use_triton_triangle_kernels=False,
            use_deepspeed_evo_attention=False,
        )
    )
    require(
        (run / "runtime-8399.sha256").is_file()
        and all(
            digest(summary["provenance"][k])
            for k in ("source", "data", "runtime", "instrumentation", "placement")
        )
    )
    sources = [
        Path(line.split("  ", 1)[1])
        for line in (run / "inputs.sha256").read_text().splitlines()
        if line.endswith(".ckpt")
    ]
    require(
        len(sources) == 1
        and sources[0].parts[-3:] == ("node-cueq-384-8034", "checkpoints", "last.ckpt")
    )
    for step in STEPS:
        require(
            finite(learning_rates[step])
            and learning_rates[step] > 0
            and finite(losses[step])
            and len(samples[step]) == 8
        )
        for sample in samples[step]:
            require(
                sample["tokens"] == 384
                and 0 < sample["valid_tokens"] <= 384
                and digest(sample["crop_sha256"])
                and finite(sample["grad_norm"])
                and all(finite(v) for v in sample["components"].values())
            )
    for rank in range(8):
        path = run / "metrics" / f"rank-{rank:05d}.jsonl"
        start, rows, epochs, _ = summarize.read_rank(path, rank, 8)
        require(
            start["epoch"] == 1
            and epochs == [(10, 0)]
            and all(
                finite(r["seconds"])
                and r["seconds"] > 0
                and r["finite"] is True
                and finite(r["loss"])
                and finite(r["grad_norm"])
                for r in rows.values()
            )
        )
        if clocks is not None:
            # The epoch brackets the five host cadence intervals on this rank.
            elapsed = sum(r["seconds"] for r in rows.values())
            require(elapsed <= clocks["ranks"][rank]["phases_ns"]["epoch"] / 1e9 + 1e-6)
    return data, verified(run), checkpoint(run)


def _restart_times(root, resume, publish, summaries):
    """Return matched same-host durations, never the private clock readings.

    srun includes the rank processes, entry fingerprints, training and save.
    through_verified also includes setup and the common validation. The tail
    includes scratch cleanup and, on the final arm only, endpoint comparisons.
    """
    path = root / "boundaries"
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 1024)
    lines = path.read_text().splitlines()
    roles = {"control": "control_ns", "repeat": "candidate_ns"}
    if "recheck" in publish:
        roles["recheck"] = "recheck_ns"
    require(len(lines) == 5 * len(roles))
    result = {}
    previous = 0
    for offset, ((role, constructor), summary) in enumerate(
        zip(roles.items(), summaries, strict=True)
    ):
        stamps = []
        for i, label in enumerate(("begin", "srun", "trained", "verified", "end")):
            text, arm, phase = lines[5 * offset + i].split()
            require(
                (arm, phase) == (role, label)
                and re.fullmatch(r"[1-9][0-9]{0,10}\.[0-9]{9}", text)
            )
            stamp = int(text.replace(".", ""))
            require(stamp > previous)
            previous = stamp
            stamps.append(stamp)
        begin, start, trained, verified_at, end = stamps
        duration = trained - start
        require(
            summary["all_updates_seconds"] < duration / 1e9
            and all(
                init + save["total_ns"] < duration
                for init, save in zip(resume[constructor], publish[role], strict=True)
            )
        )
        result[role] = dict(
            setup_ns=start - begin,
            srun_ns=duration,
            verify_ns=verified_at - trained,
            through_verified_ns=verified_at - begin,
            after_verified_ns=end - verified_at,
        )
    return result


def _pair(root, arms, test, reference, receipt, recheck):
    trial, a, file_a = arms[test]
    control, b, file_b = arms[reference]
    require(not file_a.samefile(file_b))
    match = summarize.compare(trial, control)
    require(
        match["reference_finite"]
        and match["same_rank_placement"]
        and all(match["input_matches"].values())
        and all(match["provenance_matches"].values())
        and match["lr_matches"]
        and match["speedup"] is match["cross_node_ratio"] is None
        and all(control[0][k] == trial[0][k] for k in ("torch_version", "device"))
    )
    draws = [
        (x, y)
        for step in STEPS
        for x, y in zip(control[1][step], trial[1][step], strict=True)
    ]
    require(all(x["valid_tokens"] == y["valid_tokens"] for x, y in draws))
    path = root / receipt
    row = read(path)
    if recheck:
        require(path.resolve(strict=True) == path and type(row) is list)
        left, right, row = row
        require((left, right) == (test, reference))
    return dict(
        max_abs_mean_loss_delta=match["max_abs_mean_loss_delta"],
        max_abs_grad_norm_delta=max(
            abs(x["grad_norm"] - y["grad_norm"]) for x, y in draws
        ),
        endpoint=endpoint(row, [a, b]),
    )


def _report(root, job):
    require(type(job) is int and job > 0)
    selector = root / "selection"
    require(not selector.is_symlink())
    second = selector.read_text().strip() if selector.is_file() else "clocked"
    recheck = second == "restart-recheck"
    restart = second == "restart" or recheck
    if not recheck:
        for name in ("recheck", "repeat_vs_recheck.json", "recheck_vs_control.json"):
            require(not os.path.lexists(root / name))
    resume = second == "resume" or restart
    publish = second == "publish" or restart
    if publish:
        second = "repeat"
    reduce = second == "reduce"
    stable = second == "stable"
    boundary = second == "boundary" or reduce or stable
    entry = second == "entry" or resume or boundary
    extra = {}
    if entry:
        from scripts.openbind.profiling import rank_clock_compare_entry

        second = "repeat"
        extra["entry"] = rank_clock_compare_entry.compare(
            root / "entry", recheck=recheck
        )
    else:
        require(not os.path.lexists(root / "entry"))
    if resume:
        from scripts.openbind.profiling import rank_clock_resume

        require(extra["entry"]["all_equal"])
        extra["resume"] = rank_clock_resume.compare(root, recheck=recheck)
    else:
        require(not os.path.lexists(root / "resume"))
    if boundary:
        require(extra["entry"]["all_equal"])
        if reduce or stable:
            extra.update(rank_clock_compare_entry.compare_reduce(root, stable=stable))
        else:
            extra["boundary"] = rank_clock_compare_entry.compare_boundary(
                root / "boundary"
            )
    else:
        require(not os.path.lexists(root / "boundary"))
    if not reduce:
        require(not os.path.lexists(root / "reduce"))
    if not stable:
        require(not os.path.lexists(root / "stable"))
    breakdown = second == "details"
    if breakdown:
        second = "clocked"
    require(second in ("clocked", "repeat"))
    if second == "repeat":
        require(not (root / "clock").exists() and not (root / "clocked").exists())
        clocks = None
    else:
        require(not (root / "repeat").exists())
        clocks = rank_clock_replay.export(root / "clock")
    relative = Path("runs") / f"replay-cueq-384-{job}"
    roles = ("control", second, "recheck") if recheck else ("control", second)
    arms = {
        role: arm(root / role / relative, clocks if role == second else None)
        for role in roles
    }
    runs = [data for data, _, _ in arms.values()]
    dispatch = read(root / "control" / relative / "dispatch.json")
    for role in roles:
        calls = read(root / role / relative / "dispatch.json")
        require(
            calls == dispatch
            and all(type(v) is int and v >= 0 for v in calls.values())
            and all(
                calls[k] > 0 for k in ("_cueq_triangle_attn", "_cueq_triangle_mult")
            )
        )
    comparison = _pair(root, arms, second, "control", "endpoint.json", recheck)
    if recheck:
        for left, right in (("repeat", "recheck"), ("recheck", "control")):
            name = f"{left}_vs_{right}"
            extra[name] = _pair(root, arms, left, right, name + ".json", True)
    if publish:
        from scripts.openbind.profiling import rank_clock_publication

        extra["publish"] = rank_clock_publication.compare(
            root, *(a[2] for a in arms.values())
        )
        if restart:
            extra["restart"] = _restart_times(
                root, extra["resume"], extra["publish"], [r[0] for r in runs]
            )
    else:
        require(not os.path.lexists(root / "publish"))
    if breakdown:
        clocks.update(
            rank_clock_replay.details(
                root / "clock", clocks["ranks"], arms[second][2].stat().st_size
            )
        )
    else:
        require(not any((root / "clock").glob("rank-*/initializer.json")))
        require(not any((root / "clock").glob("rank-*/serialization.json")))
    draws = [
        group
        for step in STEPS
        for group in zip(*(run[1][step] for run in runs), strict=True)
    ]

    def stats(run):
        return {
            k: run[0][k]
            for k in (
                "first_update_seconds",
                "all_updates_seconds",
                "mean_loss",
                "mean_preclip_grad_norm",
            )
        }

    return dict(
        version=2,
        job=job,
        parent_job=8034,
        runtime_job=8399,
        world=8,
        start=5,
        stop=10,
        timed_updates=0,
        matched_draws=len(draws),
        same_rank_placement=True,
        matching_provenance=True,
        matching_lr=True,
        finite=True,
        **{role: stats(data) for role, (data, _, _) in arms.items()},
        observed=clocks is not None or entry or publish,
        **extra,
        matching_dispatch=True,
        draws=[
            dict(
                step=6 + i // 8,
                rank=i % 8,
                preclip=[x["grad_norm"] for x in group],
                loss=[x["components"]["loss"] for x in group],
            )
            for i, group in enumerate(draws)
        ],
        **comparison,
        clock=clocks,
    )


def report(root, job):
    try:
        result = _report(Path(root).resolve(strict=True), job)
        json.dumps(result, allow_nan=False)
        return result
    except (
        KeyError,
        OSError,
        RuntimeError,
        ArithmeticError,
        TypeError,
        ValueError,
        AttributeError,
        IndexError,
    ):
        raise ValueError("Invalid replay benchmark evidence") from None


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 2 and re.fullmatch("[1-9][0-9]*", sys.argv[1]))
        print(json.dumps(report(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except ValueError:
        raise SystemExit("Invalid replay benchmark evidence") from None
