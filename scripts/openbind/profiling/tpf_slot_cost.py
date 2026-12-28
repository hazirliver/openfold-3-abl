"""Project replay costs and check the observed 60-slot memory window."""

import hashlib
import json
from pathlib import Path

from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling import tpf_replay_cache as cache
from scripts.openbind.profiling import tpf_slot_inputs as inputs
from scripts.openbind.profiling import tpf_slot_observer as slots
from scripts.openbind.profiling.hopper_checks import require, unique

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
GIB = slots.GIB
REPLAY = "tpf-replay-cache-768"
WINDOW = "tpf-slot-768-window"
PROBE = "tpf-slot-768-inputs"
DEEP_WINDOW = "tpf-slot-60-window"
DEEP_INPUTS = "tpf-slot-60-inputs"
PINS = {
    REPLAY: "0f6c996b32b02581264abf88c4ce78656ba34f1e16e36c2d260c3a273cc4e86f",
    WINDOW: "e4abce7ca3628e2138a8d68030f81ae1d90650859f46bec506ed9fa4f886015a",
    PROBE: "ff8a45952ae75683956270f59b4a1cdae82f9545f049c9017b177a2d3f2ba83a",
    DEEP_WINDOW: "6e98724f6bbbbbbfffbf54873ac31b9653b3a405852cfcbe17dc941f1dbe9b11",
    DEEP_INPUTS: "97c447a312c9452ff77fe2a9ec998947d938982d43a7511dccacb073f5a0a8fc",
}


def read(root, name):
    path = root / f"{name}.json"
    require(not path.is_symlink())
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINS[name])
    return json.loads(raw, object_pairs_hook=unique)


def deep(window, smoke):
    """Compare the same 60 slots on both the five and 44-update diagnostics."""
    require(
        window["job"] == 9665
        and window["reference_job"] == 9310
        and window["verified_draws"] == 352
        and window["compiled_calls"] == 11264
        and window["slot_collectives_sha256"] == rerun.SLOT_COLLECTIVES
        and window["core_sha256"] == rerun.PHASE_CORE
        and window["slot_observer_sha256"]
        == smoke["trial_sha256"]
        == tpf_slot60.OBSERVER
        and smoke["inputs_sha256"] == tpf_slot60.INPUTS
        and smoke["job"] == 9663
        and smoke["matched_draws"] == 40
        and smoke["totals"]["input_content_checks"] == 12000
        and smoke["totals"]["released"] == 2400
    )
    ranks = window["slot_memory"]
    require(len(ranks) == 8)
    for i, r in enumerate(ranks):
        expected = dict(
            rank=i,
            updates=44,
            verified_slots=2640,
            rng_checks=9240,
            retained_bytes=60 * slots.slot_bytes(768),
            reductions=132,
            attention_samples=10648,
            reduction_samples=264,
            retries=0,
            ooms=0,
            input_checks=0,
        )
        require(all(type(r[k]) is int and r[k] == v for k, v in expected.items()))
        require(
            r["retained_bytes"] <= r["peak_allocated_bytes"] <= r["peak_reserved_bytes"]
            and r["min_flat_free_bytes"]
            >= r["min_reduction_free_bytes"]
            >= slots.HEADROOM
            and r["min_free_bytes"] >= slots.HEADROOM
        )
    minimum, rank = min(
        (min(r["min_free_bytes"], r["min_reduction_free_bytes"]), r["rank"])
        for r in ranks
    )
    first = smoke["memory"]["min_free_bytes"]
    require(first >= slots.HEADROOM)
    return f"""**Measured 60-slot margin.** [9663](tpf-slot-60-inputs.json) matched
12,000 packed operands and 2,400 output sets over five updates with
{first / GIB:.3f} GiB free at the lowest sample. [9665](tpf-slot-60-window.json)
covered 44 updates including 21,120 output sets, 73,920 RNG checks and 1,056
gradient reductions. Minimum free fell to **{minimum / GIB:.3f} GiB on rank {rank}**,
{(minimum - slots.HEADROOM) / GIB:.3f} GiB above the guard. No allocator retries or
out-of-memory events. Both diagnostics executed the original recomputation."""


def report(root=ROOT):
    replay = read(root, REPLAY)
    window = read(root, WINDOW)
    probe = read(root, PROBE)
    require((replay["job_id"], window["job"], probe["job"]) == (9434, 9451, 9480))
    for key in ("job_id", "experiment", "manifest_sha256", "capture_job"):
        replay.pop(key)
    cache.validate(replay)
    saved = replay["timings"]["paired_total_saved_ms"]
    slot = replay["retained_bytes"]
    require(slot == slots.slot_bytes(768) and replay["timings"]["screen_passed"])

    # The public window contains per-rank minima, not the individual samples.
    ranks = window["slot_memory"]
    require([r["rank"] for r in ranks] == list(range(8)))
    require(all(r["retained_bytes"] == slots.LIMIT * slot for r in ranks))
    free = min(min(r["min_free_bytes"], r["min_reduction_free_bytes"]) for r in ranks)
    rows = [inputs.validate(r) for r in probe["per_rank_update"]]
    require(len(rows) == len(ranks) * 5)
    host = min(r["min_host_headroom_bytes"] for r in rows)
    diagnostic = inputs.input_bytes(768)
    host60 = host - len(ranks) * (60 - slots.LIMIT) * diagnostic

    lines = [
        "# Replay cache at 768 tokens on eight H100s",
        "",
        f"[9434](tpf-replay-cache-768.json) saved a paired median of {saved:.3f} ms "
        f"on one captured call with {slot / 2**20:.0f} MiB retained. "
        f"[9451](tpf-slot-768-window.json) sampled a minimum of {free / GIB:.3f} GiB "
        "free per GPU across eight ranks and 44 updates with 32 slots.",
        "",
        "Assume one fully exposed replay per slot per update at that cost and "
        "linear memory growth. The last column gives the extra hook, contention "
        "and transfer time that would reduce the saving versus stock to 100 ms. "
        "A dash means even zero overhead misses the target.",
        "",
        "| GPU + host slots | GPU GiB | Free GPU GiB | Gross ms saved | Budget ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for gpu, cpu in ((32, 0), (48, 0), (56, 0), (60, 0), (64, 0), (48, 48)):
        gross = (gpu + cpu) * saved
        budget = f"{gross - 100:.2f}" if gross > 100 else "—"
        remaining = free - (gpu - slots.LIMIT) * slot
        lines.append(
            f"| {gpu} + {cpu} | {gpu * slot / GIB:.2f} | {remaining / GIB:.3f} "
            f"| {gross:.2f} | {budget} |"
        )
    margin = free - (64 - slots.LIMIT) * slot - slots.HEADROOM
    return (
        "\n".join(lines)
        + f"""

{deep(read(root, DEEP_WINDOW), read(root, DEEP_INPUTS))}

**Keep 60 GPU slots for validation.** At 64 the projected margin over the
{slots.HEADROOM / GIB:g} GiB GPU guard is just {margin / 2**20:.0f} MiB. Sampling
can miss peaks. Require exact replay and backward parity before timing.

**Input diagnostic only.** [9480](tpf-slot-768-inputs.json) retained
{32 * diagnostic / GIB:.2f} GiB of host snapshots per rank at 32 slots. At 60 this
projects to {60 * diagnostic / GIB:.2f} GiB per rank. Charging only the increase
across all eight ranks reduces the sampled shared headroom from {host / GIB:.2f}
to {host60 / GIB:.2f} GiB against one {inputs.HOST_HEADROOM / GIB:g} GiB node guard.
GPU-only replay excludes these diagnostic copies.

**Spill ceiling.** Moving 48 slots each way costs {48 * slot / GIB:.2f} GiB per
rank per direction ({8 * 48 * slot / GIB:.2f} GiB per node). Before staging buffers
and exposed transfer costs, the most this model adds is {48 * saved:.2f} ms over
48 GPU slots or {36 * saved:.2f} ms over 60. No training gain has been measured."""
    )


if __name__ == "__main__":
    print(report())
