# Batched indexing on 40 audited 384-token draws

Job 10056 replayed the [9157 fixture](group-index-smoke.json). All 113,092 integer indices and group orders matched the stock function across 40 draws. Inputs and RNG stayed unchanged. All five dispatch counts and all split decisions matched the earlier ordered-only replay.

Batched checks covered 13,209/13,211 tables (99.98%). Of 240 decisions, 2 used per-table checks. Stock mask splits ran 0 times.

## Synchronized repeated calls

Preserve the dispatch counts on step 201. Each remaining input gets one stock-first and one batched-first round. All times below are arithmetic means in ms per call. Saved time is paired. A win means both orders improved on the same rank and draw.

| Step | Draws | Stock | Batched | Saved | Stock first saved | Batched first saved | Won twice |
|---|---:|---:|---:|---:|---:|---:|---:|
| 202 | 8 | 96.40 | 17.87 | 78.53 | 78.22 | 78.83 | 8 |
| 203 | 8 | 124.26 | 20.76 | 103.51 | 104.86 | 102.15 | 8 |
| 204 | 8 | 110.41 | 19.07 | 91.33 | 91.60 | 91.07 | 8 |
| 205 | 8 | 112.53 | 18.62 | 93.91 | 93.31 | 94.51 | 8 |
| All | 32 | 110.90 | 19.08 | 91.82 | 92.00 | 91.64 | 32 |

Across 10,581 timed tables, the paired saving was 278.23 µs/table with stock first and 277.15 µs/table with batched first. Divide total time saved by all tables in that order, including fallbacks. Compare with the [delivery sensitivity](zip-index-384-transfer.md).

This cuEq prefix uses depth 8 and the bounded reader. The repeat runs reuse the same inputs and synchronize the device outside normal training. A speedup on these four updates cannot establish the fraction removed over the [180-update depth-12 window](zip-index-384-refill.md). The retained training comparison must measure that separately.
