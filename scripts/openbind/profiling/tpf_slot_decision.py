"""Screen 60 attention restores using only the published 768-token receipts."""

import hashlib
import json
from statistics import median, quantiles
from typing import NamedTuple

from scripts.openbind.profiling import paired_blocks, phase_report
from scripts.openbind.profiling import tpf_slot_cost as cost
from scripts.openbind.profiling import tpf_slot_skip as skip
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.hopper_scorecard import read

SKIP = "tpf-slot-60-skip.json"
TARGET_MS = 100
# Source hashes from the isolated 60-slot substitution probe. Rechecking an
# exported receipt needs neither the original checkout nor worker access.
PINS = {
    "rerun.py": "abc61bdfb152aa0a2eed436665e7e920a079a84fc8dd8f431cac163b7ee896fe",
    "trace_rank.py": "a17609b2db740d1aaa39ee7d0384122ed0de9dbb8ecdb9ac2f7677709704915b",
    "suite.py": "229beac2ca8a27938b441061b044b5e03481d18466d713aea962b64c7c9f69c9",
    "slot_collectives.py": skip.rerun.SLOT_COLLECTIVES,
    "tpf_slot_observer.py": skip.tpf_slot60.OBSERVER,
    "tpf_slot_timing.py": skip.TIMING,
}
BASELINES = (
    (
        9333,
        "stack-compile-768-phases",
        "1e64f7f83e8155b4d4066748a32481ccf73a17e0bfa4ca98f1e40d237947ab29",
    ),
    (
        9349,
        "stack-compile-768-phases-receiver",
        "35f7567b978b7c203903dbec019adc67d0721adbc82a87834ad3f7593237877e",
    ),
)
CONTROLS = (
    (9358, "stack-compile-768-receiver", "receive"),
    (9459, "group-index-768", "control"),
    (9490, "stack-optimizer-768", "compiled"),
    (9518, "stack-adds-768", "original"),
    (9543, "stack-head-768", "original"),
    (9573, "stack-joint-768", "original"),
)


class Window(NamedTuple):
    backward: float
    forward: float
    outside_wait_sync: float
    total: float
    active: float
    watts: float

    @property
    def combined(self):
        return self.forward + self.backward


def _window(x, job, reference):
    phase_report.validate(x)
    require(x["job"] == job and x["nodes"] == 1 and ("receiver" in x) == (job == 9349))
    for a, b in zip(x["ranks"], reference["ranks"], strict=True):
        require(a["reference_seconds"] == b["reference_seconds"])
        require(a["reference_peaks"] == b["reference_peaks"])
    p = x["phases"]
    require(
        p["backward"]["segments"] == 192 and p["pairformer_stack"]["segments"] == 456
    )
    scale = 1000 / x["rank_updates"]
    total = scale * x["total"]["seconds"]
    waits = p["wait"]["seconds"] + p["_sync_and_average_grads"]["seconds"]
    return Window(
        scale * p["backward"]["seconds"],
        scale * p["pairformer_stack"]["seconds"],
        total - scale * waits,
        total,
        x["total"]["activity_pct"],
        x["total"]["watts"],
    )


def _windows(data, root):
    trial = skip.validate_sources(PINS, data, 9672)["proof"]
    controls = []
    for job, name, digest in BASELINES:
        path = root / (name + ".json")
        require(not path.is_symlink())
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest)
        controls.append(_window(json.loads(raw, object_pairs_hook=unique), job, trial))
    return controls, _window(trial, 9672, trial)


def economics(data, root=cost.ROOT):
    """Pairformer plus backward milliseconds saved versus 9333 and 9349."""
    controls, trial = _windows(data, root)
    return tuple(c.combined - trial.combined for c in controls)


def _passes(controls, trial):
    return all(
        c.combined - trial.combined >= TARGET_MS
        and c.backward > trial.backward
        and c.outside_wait_sync > trial.outside_wait_sync
        for c in controls
    )


def eligible(data, root=cost.ROOT):
    """Screen a validated prefix for a full comparison. Invalid data raises."""
    return _passes(*_windows(data, root))


def _controls(root):
    times = []
    for job, name, role in CONTROLS:
        pair = read(root / f"{name}-pair.json")
        paired_blocks.verify(read(root / f"{name}-pair-blocks.json"), pair)
        arm, stats = pair[role], pair["comparison"]
        require(
            pair["crop"] == 768
            and pair["depth"] == 8
            and pair["reference_job"] == 9310
            and pair["updates"] == 200
            and arm["job"] == job
            and arm["timed_valid_tokens"] == 810930
            and arm["receiver"]["timed"]["deliveries"] == 1440
            and stats["matched_samples"] == stats["matched_rank_heights"] == 1600
            and stats["compiled_calls_per_run"] == 51200
        )
        times.append(arm["seconds_per_update"] * 1000)
    return times


def report(root=cost.ROOT):
    data = read(root / SKIP)
    controls, trial = _windows(data, root)
    proof = data["proof"]
    guard = _window(cost.read(root, cost.DEEP_WINDOW), 9665, proof)
    timings = cost.read(root, cost.REPLAY)["timings"]
    samples = timings["samples_ms"]
    scaled = [
        (a[2] - b[2]) * 60
        for a, b in zip(samples["stock"], samples["cache"], strict=True)
    ]
    require(timings["columns_ms"][2] == "total" and len(scaled) == 24)
    lo, hi = quantiles(scaled)[::2]
    budget = median(scaled)
    times = _controls(root)
    gain = 100 * TARGET_MS / (median(times) - TARGET_MS)
    ranks = proof["slot_memory"]
    free = min(min(r["min_free_bytes"], r["min_reduction_free_bytes"]) for r in ranks)
    action = "Run a clean pair" if _passes(controls, trial) else "Defer a clean pair"
    cutoff = min(c.combined for c in controls) - TARGET_MS
    lines = [
        "# Attention replay at 768 tokens on eight H100s",
        "",
        f"**{action}.** Require at least {TARGET_MS} ms saved in Pairformer plus "
        f"backward against both controls (combined ≤{cutoff:,.2f} ms). Backward "
        "and total time excluding input wait and gradient sync must each improve.",
        "",
        "Current-stream means in ms per rank and update, steps 221–244. "
        "The saving compares each control’s combined time with 9672.",
        "",
        "| Run | Pairformer | Backward | Combined | Saved | Excl. wait, sync | "
        "All | GPU active | Mean W/GPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row, path in (
        ("9333 synchronous", controls[0], BASELINES[0][1] + ".json"),
        ("9349 delivery", controls[1], BASELINES[1][1] + ".json"),
        ("9665 guard", guard, cost.DEEP_WINDOW + ".json"),
        ("9672 restore", trial, SKIP),
    ):
        delta = (
            f"{row.combined - trial.combined:+.2f}"
            if row is controls[0] or row is controls[1]
            else "—"
        )
        lines.append(
            f"| [{label}]({path}) | {row.forward:,.2f} | {row.backward:,.2f} | "
            f"{row.combined:,.2f} | {delta} | {row.outside_wait_sync:,.2f} | "
            f"{row.total:,.2f} | {row.active:.1f}% | {row.watts:.0f} |"
        )
    return (
        "\n".join(lines)
        + f"""

GPU activity includes collective waits.
9665 retained the outputs and ran the original replay with extra checks.
Its combined time exceeded 9333 by {guard.combined - controls[0].combined:.2f} ms.
Across 44 updates, 9672 restored {sum(r["restored"] for r in ranks):,} slots
with {sum(r["copies"] for r in ranks):,} device copies and no retries or OOMs.
Minimum sampled free memory was {free / cost.GIB:.3f} GiB against an 8 GiB guard.

[9434]({cost.REPLAY}.json) projects {budget:.2f} ms for 60 fully exposed replays
(scaled paired IQR {lo:.2f}–{hi:.2f} ms), leaving {budget - TARGET_MS:.2f} ms
for extra overhead. The replay already charges the three restored buffers,
checkpointing, a common output clone and backward. First forwards and recycles
still run. The projection assumes no overlap and excludes host spill.

Six stock-optimizer delivery controls ranged from {min(times) / 1000:.5f}
to {max(times) / 1000:.5f} s/update (spread {max(times) - min(times):.2f} ms).
At their median, {TARGET_MS} ms would mean +{gain:.2f}% throughput and
{180 * TARGET_MS / 1000:g} seconds saved over 180 timed updates. These profiles
cannot establish end-to-end gains. A clean comparison needs the same GPUs,
stock optimizer and background delivery on both arms."""
    )


if __name__ == "__main__":
    print(report())
