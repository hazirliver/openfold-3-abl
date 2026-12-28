# Repeated cuEq controls at depth 8

One node, eight GPUs, 384 tokens, training seed 42. The comparison checks the core source digest, parent, runtime, input and recycle hashes, dispatch, precision, tokens per update, learning rates and evaluator. Launcher and helper revisions can differ. Letters identify distinct placement digests.

| Source | Job | Placement | s/update | P95 s | All 200 s | Selection seed 0 | Seeds 0–4 mean |
|---|---:|:---:|---:|---:|---:|---:|---:|
| [prefetch-8-1x8](prefetch-8-1x8/comparison.md) | 8997 | A | 5.1723 | 8.229 | 1048.04 | 0.890927 | 0.888190 |
| [grad-runs-prefetch-8-1x8](grad-runs-prefetch-8-1x8/comparison.md) | 9003 | B | 5.1565 | 8.707 | 1045.52 | 0.885252 | — |
| [rollout-graph-prefetch-8-1x8](rollout-graph-prefetch-8-1x8/comparison.md) | 9041 | C | 5.0748 | 7.428 | 1029.79 | 0.886865 | 0.888407 |
| [hybrid-attn-prefetch-8-1x8-384](hybrid-attn-prefetch-8-1x8-384/comparison.md) | 9053 | D | 5.2096 | 8.352 | 1054.75 | 0.889622 | — |
| [grad-loop-prefetch-8-1x8](grad-loop-prefetch-8-1x8/comparison.md) | 9087 | B | 5.1203 | 8.272 | 1038.53 | 0.886441 | 0.888544 |
| [msa-readinto-prefetch-8-1x8](msa-readinto-prefetch-8-1x8/comparison.md) | 9125 | A | 5.1493 | 7.505 | 1042.98 | 0.888931 | 0.888872 |

Timing uses updates 221–400. P95 uses the slowest rank. The original depth-8 trial contributes its depth-8 candidate. The other screens contribute the unmodified cuEq control.

- All placements (15 pairs). Faster/slower throughput gap 1.01% median, 2.66% largest. Across all 200 updates, pairwise mean absolute loss gap 0.003327 median. Largest single gap 0.081583.
- Same placement (2 pairs). Faster/slower throughput gap 0.58% median, 0.71% largest. Across all 200 updates, pairwise mean absolute loss gap 0.003185 median. Largest single gap 0.081583.
- Seed 0 (6 endpoints). Weighted selection spans 0.005675 on the same four targets.
- Seed 0 on extended panel (4 endpoints). Weighted selection spans 0.004486 on the same four targets.
- Seeds 0–4 averaged (4 endpoints). Weighted selection spans 0.000681 on the same four targets.

These descriptive gaps share runs. They cannot establish a significance threshold or quality equivalence. Confirm small gains with repeated alternating pairs on the same placement. Keep the faster reader in a separate control group.
