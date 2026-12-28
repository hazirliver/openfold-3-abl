# When do the seed-43 runs start to differ?

All six runs start at checkpoint 9662 and resume on update 201. The reader checked all 1,600 ordered draws and valid-token counts, learning rates, normalized runner settings, audited input heights and eight endpoint replay files. It compared the same rank at each update. The indexing pair used another worker. The controls also differ in instrumentation and build overhead.

## First differences

Each entry is the first update with a difference on any rank. The 0.0001 cutoff is a descriptive marker. Disagreement means only one run clipped the draw at a preclip norm above 10. A dash means none.

| Comparison | Jobs | Loss | Loss gap >0.0001 | Norm | Norm gap >0.0001 | Clip disagreement |
|---|---|---:|---:|---:|---:|---:|
| Controls | 9836 → 9729 | 201 | 201 | 201 | 201 | 247 |
| Controls | 9836 → 9783 | 201 | 202 | 201 | 201 | 234 |
| Controls | 9729 → 9783 | 201 | 201 | 201 | 201 | 234 |
| Both changes | 9836 → 9837 | 201 | 202 | 201 | 201 | 247 |
| Both vs earlier control | 9729 → 9837 | 201 | 201 | 201 | 201 | 247 |
| Both vs earlier control | 9783 → 9837 | 201 | 202 | 201 | 201 | 234 |
| Multiplication | 9729 → 9730 | 201 | 201 | 201 | 201 | 278 |
| Indexing | 9783 → 9784 | 201 | 202 | 201 | 201 | 214 |

## How big are the differences?

Mean absolute differences after matching ranks. Capped norms use min(norm, 10). The first 20 updates include warmup. All 200 include every draw, including clipping disagreements.

| Jobs | Loss at 201 | Loss 201–220 | Loss 221–400 | Loss all | Capped norm all |
|---|---:|---:|---:|---:|---:|
| 9836 → 9729 | 0.0000296 | 0.001749 | 0.005444 | 0.005074 | 0.172057 |
| 9836 → 9783 | 0.0000115 | 0.001785 | 0.005914 | 0.005501 | 0.192325 |
| 9729 → 9783 | 0.0000276 | 0.001005 | 0.005178 | 0.004761 | 0.183939 |
| 9836 → 9837 | 0.0000133 | 0.001979 | 0.005284 | 0.004953 | 0.154443 |
| 9729 → 9837 | 0.0000363 | 0.001401 | 0.005098 | 0.004728 | 0.154517 |
| 9783 → 9837 | 0.0000144 | 0.001206 | 0.005377 | 0.004960 | 0.170372 |
| 9729 → 9730 | 0.0000386 | 0.001377 | 0.005216 | 0.004832 | 0.145956 |
| 9783 → 9784 | 0.0000239 | 0.001440 | 0.005259 | 0.004877 | 0.181213 |

## What does the combined trial tell us?

All three control comparisons and the [combined comparison](tpf-dual-seed43-768-pair.json) showed loss and norm differences on update 201. The combined pair first disagreed on clipping at update 247, after those initial differences.

Mean signed loss over updates 201–220 was -0.000391 (trial minus control). Update 209 contributed 66.0% of that signed gap. Omitting each warmup update in turn gave -0.000521 to -0.000140. This is a sensitivity check. The comparison keeps every update.

Over 200 updates, the mean absolute loss gap was 0.004953 against 0.004761–0.005501 among controls. The mean absolute capped norm gap was 0.154443 against 0.172057–0.192325. These controls share runs. Scalar norms cannot establish gradient-vector agreement or explain the [checkpoint selection result](tpf-dual-seed43-768-quality.json).

[Per-update summaries](stack-seed43-drift.json) · [Clipping comparison](tpf-dual-seed43-768-clip.md) · [Second-seed comparisons](stack-repeats-768.md)
