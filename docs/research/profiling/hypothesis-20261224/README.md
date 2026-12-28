# Testing a new OpenFold3 training idea

[Run your own change](../../../../scripts/openbind/profiling/RERUN.md#test-a-hypothesis) · [Two-line example patch](candidate.patch) · [Previous native repeats](../scaling-20261224/README.md)

**Start with a screen.** The screen tests your working tree against stock native PyTorch in about an hour. Promote promising changes to the full suite for a comparison against native, Triton, cuEq, TurboPairFormer attention, multiplication and both together. Name the candidate and specify a Python entry point that must run when possible. Review throughput, memory, loss and validation together. Use repeated rounds for close performance decisions.

## Measured turnaround

All runs used 384 tokens, the same model revision and the Python 3.14 runtime 8399. Wall times cover the first training job through completed validation, including scheduler gaps between dependent jobs. Initial queue time varies. The full suites ran concurrently on different workers.

| Test | H100 layout | Jobs | Evaluations | Elapsed | Detailed results |
|---|---|---:|---:|---:|---|
| [Screen](screen/comparison.md) | 1×8 | 8657–8660 | 2 | 1h 04m 40s | [HTML](screen/comparison.html) · [CSV](screen/candidate.csv) |
| [Full](1x8-384/comparison.md) | 1×8 | 8639–8647 | 35 | 4h 26m 15s | [HTML](1x8-384/comparison.html) · [CSV](1x8-384/candidate.csv) |
| [Full](2x8-384/comparison.md) | 2×8 | 8648–8656 | 35 | 4h 42m 18s | [HTML](2x8-384/comparison.html) · [CSV](2x8-384/candidate.csv) |

## What the test established

- The proposal added `@torch.compile` to the native triangle attention and multiplication forwards only. The working tree outside the isolated test checkout stayed unchanged. The reference and candidate content manifests each matched across all three launches. The first launch injected the decorators into the candidate snapshot. The two-node launch and the screen exercised the normal working-tree workflow from a clean checkout.
- All 22 jobs completed successfully. All 16 training continuations matched their respective CPU sample audits. The suite checked 200 updates per arm, finite metrics, checkpoint changes, software identity and GPU placement. Comparison uses 180 updates after warmup. The eight-rank and sixteen-rank runs use different audited parents and global batches. Compare approaches within each layout.
- Both target forwards ran 376 times each on rank zero in the first batch, including recomputation. Each rank recorded 16 Dynamo graphs by update 20 and no additional graphs by update 200. These process counters cannot attribute individual GPU operations. A changed file alone gives no proof its new branch ran.
- The collector verified the saved results and recomputed scores from all 72 checkpoint/seed records. Nine deliberately altered copies failed verification as expected. These covered a changed patch, mismatched crop hash, changed GPU placement, shortened timing window, missing generated kernels, altered dispatch, wrong checkpoint, altered target score and an inflated speed ratio.
- The two-node launch exposed a candidate label bug. Its original plan retains the helper filename in the name field. The corrected renderer uses the recorded compiler setting to label the candidate. The screen exposed five incidental executable-bit changes in its archived patch. The revised copier preserves permissions. Use the [clean replay patch](candidate.patch) in this folder with `git apply -p3` from the reference repository root. Its replay reproduced the candidate content hashes. The original screen patch is retained for receipt verification.

## Why cold time matters

| Full suite | Timed throughput vs native | Timed throughput vs TPF both | Native 200 updates | Compiled 200 updates | Selection Δ vs native |
|---|---:|---:|---:|---:|---:|
| 1×8 | +6.39% | −4.69% | 1,599.82 s | 1,596.63 s | +0.00034 |
| 2×8 | +4.80% | −3.99% | 1,689.22 s | 1,699.12 s | +0.00050 |

The first compiled update took roughly 111–114 seconds. Steady-state gains barely covered startup on one node and did not cover it on two. These are single rounds. The common stock evaluator checked EMA checkpoints on four targets with five rollouts per target, one seed for the screen and five for the full suites. This can detect gross regressions. It cannot establish equivalent accuracy or a statistically significant speed ranking.

To verify and regenerate the two-node report offline from the repository root, run

```bash
python3 scripts/openbind/profiling/collect.py docs/research/profiling/hypothesis-20261224/2x8-384
```
