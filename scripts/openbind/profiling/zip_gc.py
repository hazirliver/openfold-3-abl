"""Offline 384-token trainer GC sensitivity after decoder and handoff changes.

Apply the 9330 CPU archive rates to the ordered 9271 depth-eight trace at
depth twelve. Only the overlap of long collections with anomalous phase
excess is eligible. Exclude the queue wait itself and post-reduction Adam.
EMA advances the request. Other eligible phases advance the arrival after
receipt. Recalculate the last rank, lead and refill dependencies on every step.

The full removal scenario assumes the eligible cost disappears permanently.
It cannot establish causality, device idle time or an achievable speedup.
Worker service, GC scheduling, host contention and memory can change in use.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

if __package__:
    from scripts.openbind.profiling import hopper_gc as gc
    from scripts.openbind.profiling import zip_handoff as handoff
else:
    import hopper_gc as gc
    import zip_handoff as handoff


class Replay(NamedTuple):
    advance_ms: float
    early_draws: int
    last: tuple


def replay(timeline, costs, depth, rates=handoff.ZERO, *, remove=0, hide=0):
    """Combine the two queue recurrences with a single acquisition per draw."""
    gc.check(
        depth in (8, 12)
        and len(rates) == 8
        and all(0 <= r <= 1 for r in rates)
        and 0 <= remove <= 1
        and 0 <= hide <= 1
    )
    origin = shift = 0.0
    early = 0
    previous, refills, last = [], [], []
    for i, (entry, costs_i) in enumerate(zip(timeline.values(), costs, strict=True)):
        rows = entry["ranks"]
        gc.check([r["rank"] for r in rows] == list(gc.RANKS))
        ready, takes, arrivals = [], [], []
        for rank, (row, (pre, post)) in enumerate(zip(rows, costs_i, strict=True)):
            worker = row["worker"]
            start = origin + worker["create_all_features"][0]
            a, b = (origin + t for t in worker["create_msa_features"])
            finish = origin + worker["collate"][1]
            request, acquired = (origin + t for t in row["wait"])
            gc.check(
                start <= a <= b <= finish <= acquired
                and request <= acquired
                and row["wait"][1] <= row["arrival"] <= row["end"]
                and 0 <= pre <= row["wait"][0]
                and 0 <= post <= row["arrival"] - row["wait"][1]
            )
            advance = 0.0
            if i:
                old, new = previous[rank]
                if i >= 8:
                    old = max(old, refills[i - 8][rank][0])
                if i >= depth:
                    new = max(new, refills[i - depth][rank][1])
                gc.check(old <= start + 250)
                advance = min(max(0, start), max(0, old - new))
            advance += rates[rank] * max(0, b - max(a, 0))
            ready.append((finish, finish - advance))

            # Only the gap after both request and collation can be hidden.
            asked = request - shift - remove * pre
            lead = asked - (finish - advance)
            original = max(request, finish)
            gain = original - max(asked, finish - advance)
            if lead >= handoff.LEAD_MS:
                early += 1
                gain += min(lead, hide * (acquired - original))
            takes.append((acquired, acquired - gain))
            arrivals.append(row["arrival"] - gain - remove * post)
        previous = ready
        refills.append(takes)
        last.append(max(gc.RANKS, key=arrivals.__getitem__))
        shift = max(r["arrival"] for r in rows) - max(arrivals)
        origin += min(r["end"] for r in rows)
    gc.check(0 <= shift < origin)
    return Replay(shift / len(timeline), early, tuple(last))


def scenario(timeline, costs, depth, rates, hide):
    base = replay(timeline, costs, depth, rates, hide=hide)
    saved, early = handoff.replay(timeline, depth, rates, fraction=hide)
    gc.check(
        math.isclose(base.advance_ms, saved, abs_tol=1e-7) and base.early_draws == early
    )
    service_only = handoff.replay(timeline, depth, rates)[0] if hide else saved
    if rates == handoff.ZERO and hide == 0:
        gc.check(
            math.isclose(saved, gc.queued(timeline, costs, 0, depth), abs_tol=1e-7)
        )
    effects = []
    for fraction in (0.5, 1):
        trial = replay(timeline, costs, depth, rates, remove=fraction, hide=hide)
        if rates == handoff.ZERO and hide == 0:
            expected = gc.queued(timeline, costs, fraction, depth)
            gc.check(math.isclose(trial.advance_ms, expected, abs_tol=1e-7))
        effects.append(
            dict(
                removed_fraction=fraction,
                incremental_ms_per_update=round(trial.advance_ms - base.advance_ms, 3),
                changed_last_rank_updates=sum(
                    a != b for a, b in zip(base.last, trial.last, strict=True)
                ),
                early_draws=trial.early_draws,
            )
        )
    return dict(
        depth=depth,
        hidden_fraction=hide,
        incremental_handoff_ms_per_update=round(saved - service_only, 3),
        baseline_advance_ms_per_update=round(base.advance_ms, 3),
        baseline_early_draws=early,
        gc_effects=effects,
    )


def load(folder=handoff.EVIDENCE):
    def read(name):
        raw = (Path(folder) / name).read_bytes()
        gc.check(hashlib.sha256(raw).hexdigest() == handoff.PINS[name])
        return json.loads(raw)

    report = read("graph-loop-prefetch-8-gc.json")
    rates = handoff.rates(read("zip-wide-12-full-parity.json"), 12)
    timeline = report["timeline"]
    gc.validate(report)
    counts, _, _, matched, _, costs = gc.anomalies(timeline)
    original = replay(timeline, costs, 8)
    gc.check(
        original.advance_ms == 0
        and original.last == tuple(s["late"] for s in timeline.values())
    )
    before, after = (math.fsum(r[k] for step in costs for r in step) for k in (0, 1))
    previous = handoff.load(folder)
    reference = previous["projections"]["wide_depth_12_rates"]["depths"]["12"]
    prior = [scenario(timeline, costs, d, handoff.ZERO, 0) for d in (8, 12)]
    forecast = [scenario(timeline, costs, 12, rates, f) for f in (0, 0.5, 1)]
    # The earlier full-available-lead scenario also allowed leads below 5 s.
    # Only its no-hide and half-early cases have matching eligibility here.
    gc.check(
        forecast[0]["baseline_advance_ms_per_update"]
        == reference["queue_and_service_ms_per_update"]
        and forecast[0]["baseline_early_draws"] == reference["early_draws"]
        and forecast[1]["incremental_handoff_ms_per_update"]
        == reference["incremental_handoff_ms_per_update"]["half_early"]
    )
    return dict(
        trace_job=9271,
        service_job=9330,
        crop=384,
        ranks=8,
        early_lead_ms=handoff.LEAD_MS,
        phase_and_gc_threshold_ms=gc.THRESHOLD,
        observed_depth_8=dict(
            **previous["observed_depth_8"],
            matched_long_collections=matched,
            overlap_before_request_rank_ms=round(before, 3),
            overlap_after_receipt_rank_ms=round(after, 3),
            excluded_adam_rank_ms=round(counts["adam"][3], 3),
        ),
        pre_decoder=prior,
        projected_depth_12=forecast,
    )


if __name__ == "__main__":
    try:
        gc.check(len(sys.argv) <= 2)
        print(json.dumps(load(*sys.argv[1:]), indent=2, allow_nan=False))
    except Exception:
        sys.exit("Missing or inconsistent pinned GC and ZIP receipts")
