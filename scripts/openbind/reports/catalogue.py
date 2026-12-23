"""Generate the reader's index from the run ledger and measured Nsight windows."""

# ruff: noqa: E501
import csv
import json
from pathlib import Path

from plots import ROOT

GROUPS = {
    "nsys": "Nsight Systems",
    "ncu": "Nsight Compute",
    "kernel-inputs": "Kernel inputs",
    "pytorch": "PyTorch Profiler",
    "cupti": "CUDA activity",
    "memory": "GPU memory",
    "perf": "Linux perf",
    "cprofile": "Python cProfile",
    "host-timing": "CPU timing",
    "markers": "All-rank timeline",
    "input-replay": "Batch delivery",
    "controls": "Clean training timings",
}
S = [
    "Start here. Compare the slow and fast neighboring updates 236 and 237.",
    "Compare stock OpenFold3 with S01 at the same crop size.",
    "Compare Triton attention with native (S02) and cuEq (S01).",
    "Compare the middle crop size with S01 and S05.",
    "Inspect the largest crop. Compare with S04 for the cost of moving from 640 to 768.",
    "Check whether the same input stalls recur later in training. Compare with S01.",
    "Follow a second GPU process. This is a separate restart, so clocks cannot be aligned with S01.",
]
OPS = [
    "attention multiply",
    "attention multiply",
    "norm",
    "norm",
    "norm",
    "attention multiply norm",
    "attention multiply norm",
    "attention multiply norm",
]
SPECIAL = {
    "T01": (
        "pytorch",
        "Training operators and CUDA kernels at the slow update.",
        "236",
        "T01-cueq-384/rank-0/trace.json",
    ),
    "T02": (
        "pytorch",
        "Replay the two K02 calls to examine tensor shapes and Python stacks.",
        "236 replay",
        "T02-isolated/attention.chrome.json T02-isolated/multiply.chrome.json",
    ),
    "U01": (
        "cupti",
        "Cross-check CUDA submissions, memory copies and kernel counts against S01.",
        "236–237",
        "U01-cueq-384/rank-0/activity/summary.json U01-cueq-384/rank-0/activity/activity.tsv",
    ),
    "H01": (
        "host-timing",
        "Compare CPU time spent preparing data with time the trainer spent waiting.",
        "232–238",
        "H01-cueq-384/rank-0/loader.jsonl H01-cueq-384/rank-0/trainer.jsonl",
    ),
    "P01": (
        "perf",
        "Compare CPU call stacks for the loader and trainer.",
        "232–238",
        "P01-cueq-384/rank-0/worker.data P01-cueq-384/rank-0/trainer.data",
    ),
    "I01": (
        "cprofile",
        "Inspect Python functions that prepare three inputs on the CPU.",
        "236, 237, 242",
        "I01/236.pstats I01/237.pstats I01/242.pstats",
    ),
    "M01": (
        "markers",
        "Find the last process to reach gradient exchange in each update.",
        "221–400",
        "exports/panel/M01-timeline.json",
    ),
    "R01": (
        "input-replay",
        "Regular batch delivery. Use as the baseline for R02.",
        "221–244",
        "exports/panel/R01.json",
    ),
    "R02": (
        "input-replay",
        "Batches prepared in advance. Include the preparation cost when comparing with R01.",
        "221–244",
        "exports/panel/R02.json",
    ),
}
NOTE = "S01 finished recording before the audit failed to resolve a file path. The repeat audit passed all 352 observed crops. The trace is usable."
DECODE = """The S identifies a training trace from Nsight Systems. 01 identifies the capture. The number is independent of GPU rank, update and speed. The middle label gives the GPU implementation. The final number is the maximum molecular tokens per example on each GPU."""
FILES = """- Open `S01-cueq-384.nsys-rep` in NVIDIA Nsight Systems for the interactive timeline. Its `.sqlite` sibling holds the same recording for SQL queries.
- `S01-cueq-384/` holds the capture configuration, job log and per-rank timing logs. `rank-0/` is the first of eight training processes.
- `S01-run/` holds the training application's metrics and dispatch records. The trailing number inside identifies the scheduler job. Both folders belong to S01.
- `exports/` contains analysis summaries. `isolated-replays/N02/` holds timings of individual operations from case K02. `smoke/` and `preflight/` contain setup checks.
- S06 and S07 both have folders ending in `cueq-384/`. The extra filename labels `later` and `rank1` apply to their report and SQLite files."""


def catalogue():
    with (ROOT / "run-index.csv").open() as f:
        rows = list(csv.DictReader(f))
    items = []
    for r in rows:
        code = r["id"]
        if not r["backend"]:
            continue
        backend = {
            "cueq": "cuEq",
            "native": "Native",
            "triton": "Triton",
            "cpu": "CPU",
        }[r["backend"]]
        stem = f"{code}-{r['backend']}-{r['crop']}"
        rank = r["detail_rank"].replace("captured ", "source ")
        win = r["first"] if r["first"] == r["last"] else r["first"] + "–" + r["last"]
        if code.startswith("S"):
            folder = "nsys"
            tag = {"S06": "-later", "S07": "-rank1"}.get(code, "")
            report = json.loads((ROOT / f"exports/{code}.json").read_text())
            win = "–".join(map(str, report["requested_steps"]))
            assert rank == str(report["rank"])
            files = f"{stem}{tag}.nsys-rep {stem}{tag}.sqlite"
            purpose = S[int(code[1:]) - 1]
        elif code[0] in "KN":
            replay = code.startswith("N")
            folder = "ncu" if replay else "kernel-inputs"
            ops = OPS[int(code[1:]) - 1].split()
            what = ", ".join(
                {
                    "norm": "normalization",
                    "attention": "attention",
                    "multiply": "multiplication",
                }[x]
                for x in ops
            )
            partner = ("K" if replay else "N") + code[1:]
            purpose = (
                f"Measure {what} with inputs from {partner}."
                if replay
                else f"Save {what} inputs for {partner}."
            )
            if code[1:] == "03":
                purpose += " Smaller tensor. Use case 04 for a square pair grid."
            files = " ".join(
                f"{code}/{op}.ncu-rep" if replay else f"{stem}/rank-0/{op}.pt"
                for op in ops
            )
            if replay:
                win += " replay"
        elif code.startswith("L"):
            folder = "memory"
            purpose = (
                "Inspect allocator history around the neighboring updates."
                if code in ["L01", "L02"]
                else "Compare rank 2 peak allocations at 640 and 768 tokens using L03 and L04."
            )
            files = f"{stem}/rank-{rank}/snapshot.pickle"
        elif code in SPECIAL:
            folder, purpose, win, files = SPECIAL[code]
            if code == "M01":
                rank = "all"
            if code == "I01":
                rank = "CPU"
            if code.startswith("R"):
                rank = "all"
        else:
            assert code[0] in "ABCDEF"
            folder = "controls"
            purpose = f"Placement {code[0]}, launch {code[1]}. Compare " + (
                "implementations at 384 tokens."
                if code[0] in "ABC"
                else "crop limits with cuEq."
            )
            files = f"exports/panel/{code}.json"
        items.append(
            dict(
                id=code,
                folder=folder,
                tool=GROUPS[folder],
                backend=backend,
                crop=r["crop"],
                rank=rank,
                window=win,
                why=purpose,
                paths=[folder + "/" + f for f in files.split()],
                report=r["result"],
            )
        )
    assert len(items) == len({r["id"] for r in items}) == 51
    return sorted(items, key=lambda r: (list(GROUPS).index(r["folder"]), r["id"]))


def table(items):
    return "\n".join(
        [
            "| ID | Open in Nsight Systems | Updates | Rank | Purpose |",
            "|---|---|---|---|---|",
        ]
        + [
            f"| [{r['id']}]({r['report']}) | `{Path(r['paths'][0]).name}` | {r['window']} | {r['rank']} | {r['why']} |"
            for r in items
            if r["folder"] == "nsys"
        ]
    )


def build():
    items = catalogue()
    (ROOT / "exports/catalogue.json").write_text(
        json.dumps(items, indent=2, ensure_ascii=False) + "\n"
    )
    (ROOT / "RUNS.md").write_text(f"""# Which run should I open?

**Start with S01** for the GPU timeline, **M01** to compare all eight processes, or **A1** for training speed without profiling.

[Download the searchable catalogue](visuals/RUNS.html) · [Interactive profiles](visuals/H100-offline.zip) · [All reports](index.md)

Save RUNS.html and open it in a browser. Search by ID, filename, profiler or token limit. The catalogue covers 51 experiments. The [job ledger](run-index.csv) also lists setup, retries and analysis jobs.

## Decode S01-cueq-384

{DECODE}

Native is the standard model implementation. Triton changes triangle attention. NVIDIA cuEquivariance (cuEq) also changes triangle multiplication. Each training update combines eight examples and changes the weights once. Numbering continues from checkpoint 200. After 20 warm-ups, 236 and 237 are the 16th and 17th timed updates.

[Repeat a run with your code](../../../../scripts/openbind/profiling/RERUN.md) · [See the Slurm template](../../../../scripts/openbind/pilot.sbatch)

### Seven recordings in the private nsys/ folder

{table(items)}

Use S01–S03 to compare code at a fixed input size. Use S01, S04 and S05 to compare input sizes with fixed code. The table gives analyzed intervals. The recorder includes surrounding updates, which explains the wider bounds in the ledger.

{NOTE}

### Why are there several entries for one run?

{FILES}

## The other run families

| Question | Open | Archive folder |
|---|---|---|
| How fast was training? | [A1–C3](reports/controls.md) compare implementations. D1–F2 compare sizes. The letter identifies matched GPUs and the digit gives launch order. | `controls/` |
| Which process arrived late? | [M01](results/M01.md) follows all eight processes. [H01](results/H01.md) measures CPU time. | `markers/`, `host-timing/` |
| What was the CPU doing? | [P01](results/P01.md) samples the trainer and loader. [I01](results/I01.md) profiles Python input preparation. | `perf/`, `cprofile/` |
| What if data were already prepared? | [R01 and R02](results/R01-R02.md) compare regular and prepared batches. | `input-replay/` |
| Which operation launched the kernel? | [T01](results/T01.md) traces training. [T02](results/T02.md) replays two operations. [U01](results/U01.md) records CUDA activity. | `pytorch/`, `cupti/` |
| What uses GPU memory? | [L01–L04](reports/memory.md) record allocator snapshots. | `memory/` |
| What limits a kernel? | [K01–K08 and N01–N08](reports/cases.md) link saved inputs to hardware counters. | `kernel-inputs/`, `ncu/` |

**Numbers match only for the K and N pairs.** For example, K02 captured cuEq inputs at 768 tokens. N02 replayed those inputs on one GPU. S02 is a separate native training trace at 384 tokens.

Paths are relative to the private study archive. GitHub hosts the sanitized reports. The raw recordings require archive access. A partial verification covers the recorded portion of a deliberately shortened run. [Audit notes](reports/evidence.md)
""")
    template = Path(__file__).with_name("catalogue.html").read_text()
    (ROOT / "visuals/RUNS.html").write_text(
        template.replace(
            "/*ROWS*/", json.dumps(items, ensure_ascii=False).replace("<", r"\u003c")
        ).replace("<!--NOTE-->", NOTE)
    )


if __name__ == "__main__":
    build()
