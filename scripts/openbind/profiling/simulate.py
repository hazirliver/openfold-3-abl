"""Queue replay. Carry shifts through worker serialization, queue and barrier."""

from statistics import mean


def simulate(timeline, speed=None, depth=2):
    """Use observed service duration, slack and residuals at every edge.

    A positive shift means earlier. Unchanged service reproduces every boundary.
    Freeze work already started at the opening boundary. Count only remaining
    service in a phase crossing that boundary. No training changes.
    """
    speed = speed or {}
    coll = [0.0] * 8
    take = []
    barrier = 0.0
    shift = 0.0
    origin = 0.0
    history = []
    previous = []
    for index, (key, step) in enumerate(timeline.items()):
        if int(key) != 221 + index:
            raise ValueError("missing step")
        new = []
        arrival = []
        if index:
            origin += min(r["end"] for r in previous)
        previous = step["ranks"]
        for i, row in enumerate(previous):
            w = row["worker"]
            start = origin + w["create_all_features"][0]
            if index:
                before, from_worker = coll[i]
                if len(take) >= depth:
                    queued, from_queue = take[-depth][i]
                    # Retain any positive scheduling slack. Tiny timestamp
                    # inversions arise when queuing precedes return from next().
                    if queued > start + 250:
                        raise ValueError("Queue depth inconsistent")
                    advance = max(before, queued) - max(
                        before - from_worker, queued - from_queue
                    )
                else:
                    advance = from_worker
            else:
                advance = 0.0
            for phase in (
                "create_msa_features",
                "create_structure_features",
                "create_template_features",
            ):
                a, b = w[phase]
                advance += speed.get(phase, 0) * max(0, origin + b - max(0, origin + a))
            ready = origin + w["collate"][1]
            coll[i] = (ready, advance)
            request = origin + row["wait"][0]
            shift = max(request, ready) - max(request - barrier, ready - advance)
            new.append((origin + row["wait"][1], shift))
            for phase in ("backward", "run_trunk", "_rollout", "loss"):
                a, b = row[phase]
                shift += speed.get(phase, 0) * (b - a)
            arrival.append(row["arrival"] - shift)
        take.append(new)
        barrier = max(r["arrival"] for r in previous) - max(arrival)
        history.append(barrier)
    return round(barrier / len(history), 3)


def scenarios(timeline):
    out = {}
    for phase in (
        "create_msa_features",
        "create_structure_features",
        "create_template_features",
        "run_trunk",
        "backward",
        "_rollout",
    ):
        out[phase] = {
            str(p): simulate(timeline, {phase: p / 100})
            for p in (0, 10, 20, 25, 50, 100)
        }
    out["fixed_wait_ms"] = mean(s["wait"] for s in timeline.values())
    return out


if __name__ == "__main__":
    import json
    import sys

    with open(sys.argv[1]) as stream:
        print(json.dumps(scenarios(json.load(stream)), indent=2))
