"""Build the evidence chain from training capture through replay."""

# ruff: noqa: E501
import json

from plots import BLUE, ROOT, TEAL, bar


def read(path):
    return json.loads((ROOT / "exports" / (path + ".json")).read_text())


def main():
    records = []
    for i in range(1, 9):
        k, n = f"K{i:02}", f"N{i:02}"
        x = read("panel/" + k)
        d = read("details/" + n)
        name = x["backend"]
        crop = x["crop"]
        ref = {
            ("cueq", 384): "A1",
            ("native", 384): "B1",
            ("triton", 384): "C1",
            ("cueq", 640): "D1",
            ("cueq", 768): "E1",
        }[name, crop]
        assert x["rank"] == 0 and x["first"] == x["last"] == 236 and x["stop"] == 244
        assert all(c["step"] == 236 for c in d.values())
        clean = read("panel/" + ref)
        assert x["valid"] == clean["valid"][:24]
        a, b = (r["windows"]["233-237"] for r in (clean, x))
        delta = (b / a - 1) * 100
        calls = ", ".join(d)
        bar(
            k,
            f"Capture overhead   /   {name} {crop}",
            "Whole-node host cadence across updates 233–237",
            [("Clean " + ref, a, BLUE), ("Capture " + k, b, TEAL)],
            "s",
        )
        rows = "\n".join(
            f"| {op} | {' × '.join(map(str, y['shape']))} | {y['gradient_norm']:.5g} | {len(y['entries'])} |"
            for op, y in d.items()
        )
        special = (
            "The initial selector accepted the first matching channel count. Use the archived selector for this small normalization case. The current selector requires a square pair grid."
            if i == 3
            else "For native and Triton, multiply covers the projection combination only."
            if i >= 7
            else "Additional saved calls without a counter pass stay in the private archive."
        )
        body = f"""# {k} · {name} {crop} call capture

The five-update window took {b:.3f} s with capture, a {delta:+.1f}% difference from {ref}.

![Capture versus clean](../figures/{k}.svg)

Did the replay preserve the operation that ran in training? Rank 0 of eight saved differentiable calls at update 236, including arguments, output and incoming gradient. The full step-200 restart passed its prefix audit through 244. Peak allocation reached {x["peak"]:.2f} GiB per GPU by then. The control reached {clean["peak"]:.2f} GiB through 400. Timing includes serialization and marker overhead, with run and placement variance.

| Replayed call | Output dimensions | Incoming gradient norm | Launches |
|---|---|---:|---:|
{rows}

[Nsight Compute replay {n}]({n}.md) checked exact forward equality before measurement. {special} An isolated call excludes framework and cross-rank effects.

Use `FIRST=236 LAST=236 STOP=244 bash scripts/openbind/profiling/launch.sh {name} {crop} case "$NODE"` with the archived tools for {k}. Rebuild with `python3 scripts/openbind/profiling/cases.py`.

[Training window](../exports/panel/{k}.json) · [Replay export](../exports/details/{n}.json) · [Control](../exports/panel/{ref}.json)
"""
        (ROOT / "results" / (k + ".md")).write_text(body)
        records.append(
            f"| [{k}](../results/{k}.md) | {name} {crop} | {calls} | {ref} | {delta:+.1f}% | [{n}](../results/{n}.md) |"
        )
    (ROOT / "reports/cases.md").write_text(
        """# From training calls to hardware counters

Eight separate stock training continuations yielded cases with exact forward replay. The first normalization capture selected a smaller tensor, so we repeated capture with a square pair grid. Both results are preserved.

| Capture | Path | Replayed calls | Clean control | Window Δ | Replay |
|---|---|---|---|---:|---|
"""
        + "\n".join(records)
        + """

The timing difference covers 233–237. Serialization on update 236 can disturb later work. Each capture followed the same eight-rank setup with a single detailed rank. Isolated replays used a single GPU. The [counter study](ncu.md) and [utilization report](utilization.md) cover different subsets. No counter run contributes to clean throughput.
"""
    )


if __name__ == "__main__":
    main()
