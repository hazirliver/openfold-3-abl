# OpenFold3 on H100 · 24 December 2026

[Scaling charts and tables](scaling.md) · [Offline HTML](scaling.html) · [CSV](scaling.csv) · [Run a candidate](../../../../scripts/openbind/profiling/RERUN.md#two-node-training)

**Start kernel experiments at 384 and 640 tokens.** Use native PyTorch as the reference. At 640 tokens TurboPairFormer with both operators reached 1.94× native on one node and 1.86× on two full nodes. The advantage over cuEq was only 1–2% there. Use at least three rounds in alternating order before making a close performance call. A single measured round and a native repeat are available here.

| Crop | Layout and detailed plots | Native s/update | TPF both s/update | TPF speed | Selection Δ | Repeat Δ |
|---:|---|---:|---:|---:|---:|---:|
| 384 | [1x8](1x8-384/comparison.md) | 7.945 | 7.161 | 1.109× | -0.00143 | -0.00005 |
| 384 | [2x4](2x4-384/comparison.md) | 7.645 | 6.816 | 1.122× | -0.00059 | -0.00074 |
| 384 | [2x8](2x8-384/comparison.md) | 8.382 | 7.669 | 1.093× | -0.00218 | -0.00067 |
| 640 | [1x8](1x8-640/comparison.md) | 19.465 | 10.035 | 1.940× | +0.00234 | +0.00194 |
| 640 | [2x4](2x4-640/comparison.md) | 19.430 | 9.851 | 1.972× | +0.00092 | +0.00109 |
| 640 | [2x8](2x8-640/comparison.md) | 20.137 | 10.817 | 1.862× | -0.00011 | +0.00258 |
| 768 | [1x8](1x8-768/comparison.md) | 30.446 | 12.625 | 2.412× | -0.00054 | -0.00018 |

## Interpretation

- **Fixed batch.** 1×8 and 2×4 used the same step-200 parent (8051), training seed 42 and eight samples per update. Replay fingerprints agree across layouts. Splitting across workers changed native throughput by +3.9% at 384 and +0.2% at 640. Different hardware placement and contention limit attribution to the network.
- **Weak scaling.** Two full nodes doubled the batch to 16 and required new native parents. Native throughput scaled by 1.90× and 1.93× at 384 and 640. TPF both scaled by 1.87× and 1.86×. The 16-rank 384 run used seed 42, parent 8433 and audit 8431. The 640 run used seed 43, parent 8529 and audit 8503. Both parents matched all 3,200 samples against their own 384 audits. Seed and workload changes can affect scaling. Compare quality within each row only.
- **Quality.** Each row compares the same step-400 EMA endpoints using the reference evaluator, five seeds, five rollouts per target and four fixed validation targets. The score is OF3's weighted selection score over eligible metrics. Positive deltas favor the tested arm. TPF both scored lower in all three 384 runs. At 640 the direction varied and the native repeat alone differed by up to 0.00258. Treat these as regression checks. Establishing equivalence needs independent training repeats and a larger held-out panel. Individual metric intervals resample eligible targets only.
- **Coverage.** Each suite ran native, Triton, cuEq, TPF attention, TPF multiplication, both TPF operators and a native repeat. The repeat occupies the candidate slot. Dispatch tables count first-batch calls on rank zero including recomputation. Some calls fell back to stock. DeepSpeed Evo was unavailable in this runtime. These measurements cover training continuations and single-GPU evaluation of the resulting checkpoints.

## Reproducibility and exclusions

OpenFold3 revision 3fa4cbbd, runtime 8399, Python 3.14.11, Torch 2.10.0+cu128, BF16 mixed precision, 32 diffusion samples and one sample per GPU. The eight-rank parent was built with cuEq. All ratios use native in the same layout. Each arm resumed at step 200, warmed up through 220 and timed 221–400 including input waits. The accepted 49 continuations passed sample audits, finite loss and gradient checks, checkpoint verification and within-suite matching. All 63 jobs including reporting and evaluation exited with code zero.

- 2×4 at 768 failed on the initial NCCL reduction with GPU memory exhaustion, including a retry with expandable segments (8441 and 8453). Only 1×8 at 768 is qualified. No 16-GPU 768 speed is inferred.
- The seed-42 CPU audit at 16 ranks and 640 tokens rejected a crop at rank 15, epoch 1, batch 186 (8462). We kept the rejection and changed the parent and both audits to seed 43. Two parent starts stalled on one worker pair (8504 timed out and 8516 was released). The replacement completed on another pair. No failed attempt contributes to the tables.
- Each directory includes the comparison JSON, native summary, Slurm IDs, per-seed scores, Markdown, SVG and standalone HTML. The reports omit private paths, weights and training data. To rebuild the scaling page from the checkout, run the command below. The separate runner ZIP needs the private stage to submit jobs.

```bash
python3 scripts/openbind/profiling/scaling.py docs/research/profiling/scaling-20261224
```
