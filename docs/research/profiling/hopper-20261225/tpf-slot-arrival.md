# Attention replay and the last rank to reach gradient sync

All figures are ms per update on eight H100s. Positive values mean time saved by 9672. The measured phase savings average all ranks. The last arrival is a projection from the background delivery run.

| Job | Input wait | Arrival spread | Pairformer | Backward |
|---|---:|---:|---:|---:|
| [9333](tpf-slot-arrival-9333.json) sync input | 214.16 | 1290.9 | 1770.09 | 4905.56 |
| [9349](tpf-slot-arrival-9349.json) delivery | 0.08 | 1013.2 | 1774.02 | 4906.18 |
| [9672](tpf-slot-arrival-9672.json) 60 restores | 216.60 | 1243.4 | 1784.35 | 4796.68 |

The 9333 comparison holds synchronous input constant. The 9349 comparison also changes delivery. For each comparison, subtract each rank’s observed Pairformer and backward savings from its 9349 arrival. Reselect the last rank on every update. Switches count updates where the original last rank is no longer last.

| Control | Recycles | Steps | Pairformer | Backward | Combined | Last arrival | Range | Earlier | Switches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9333 | All | 24 | -14.3 | +108.9 | +94.6 | +38.9 | -589.6 to +350.3 | 20 | 3 |
| 9333 | 0 | 6 | -43.5 | +110.2 | +66.7 | -12.0 | -589.6 to +126.2 | 5 | 0 |
| 9333 | 1 | 6 | +26.1 | +109.0 | +135.2 | +148.3 | +79.6 to +350.3 | 6 | 1 |
| 9333 | 2 | 9 | +1.1 | +110.4 | +111.5 | +80.3 | -221.0 to +133.3 | 8 | 1 |
| 9333 | 3 | 3 | -82.6 | +101.5 | +18.9 | -202.1 | -585.2 to +105.7 | 1 | 1 |
| 9349 | All | 24 | -10.3 | +109.5 | +99.2 | +80.4 | -226.1 to +148.5 | 21 | 3 |
| 9349 | 0 | 6 | -26.6 | +111.2 | +84.6 | +70.5 | -107.0 to +121.6 | 5 | 1 |
| 9349 | 1 | 6 | +16.2 | +109.3 | +125.5 | +116.9 | +77.3 to +148.5 | 6 | 0 |
| 9349 | 2 | 9 | -12.0 | +111.2 | +99.1 | +80.2 | -226.1 to +128.5 | 8 | 1 |
| 9349 | 3 | 3 | -25.6 | +101.3 | +75.7 | +28.0 | -129.7 to +110.5 | 2 | 1 |

Arrival times include the offset from the earliest prior sync exit (the opening anchor on step 221). Each projection keeps this offset, input wait and all other phase times fixed. It excludes feedback into later steps and changes in collective duration. Separate runs can differ in instrumentation and placement. These 24 matched updates cannot establish an end-to-end gain.

## Matched step savings

| Step | Recycles | Pairformer vs 9333 | Backward vs 9333 | Last vs 9333 | Pairformer vs 9349 | Backward vs 9349 | Last vs 9349 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 221 | 0 | -0.4 | +105.2 | +100.6 | -0.1 | +108.0 | +104.4 |
| 222 | 1 | +0.2 | +107.4 | +116.3 | +0.7 | +109.5 | +148.5 |
| 223 | 2 | +98.3 | +110.8 | +111.1 | -1.6 | +116.2 | +117.3 |
| 224 | 0 | +90.0 | +103.0 | +85.7 | -0.7 | +105.0 | +89.8 |
| 225 | 2 | +0.5 | +111.1 | +133.3 | +0.2 | +111.4 | +128.5 |
| 226 | 1 | -198.2 | +112.8 | +118.7 | +102.1 | +112.6 | +121.6 |
| 227 | 3 | -244.3 | +114.5 | -585.2 | -72.9 | +111.0 | +103.2 |
| 228 | 2 | -88.7 | +109.3 | +114.4 | -90.3 | +108.0 | +112.3 |
| 229 | 2 | +0.8 | +110.3 | +107.5 | -0.1 | +109.1 | +111.4 |
| 230 | 0 | -0.6 | +117.8 | +92.3 | -0.7 | +116.1 | +99.2 |
| 231 | 1 | -1.8 | +110.1 | +119.7 | -1.5 | +112.9 | +120.3 |
| 232 | 3 | -0.2 | +111.1 | +105.7 | +0.3 | +113.0 | +110.5 |
| 233 | 0 | -0.9 | +110.9 | +126.2 | -0.6 | +108.5 | +121.6 |
| 234 | 3 | -3.3 | +78.9 | -126.8 | -4.2 | +79.9 | -129.7 |
| 235 | 1 | -1.4 | +106.6 | +79.6 | -1.5 | +105.3 | +77.3 |
| 236 | 2 | +93.1 | +108.4 | +124.9 | +0.3 | +108.2 | +121.9 |
| 237 | 2 | +89.8 | +110.3 | +123.3 | -1.8 | +112.4 | +123.8 |
| 238 | 1 | +271.8 | +108.0 | +350.3 | -0.5 | +108.5 | +120.4 |
| 239 | 1 | +86.2 | +109.3 | +105.1 | -2.1 | +107.2 | +113.0 |
| 240 | 2 | -186.3 | +109.0 | -221.0 | -101.8 | +111.8 | -226.1 |
| 241 | 0 | -349.1 | +110.8 | -589.6 | -157.4 | +112.5 | -107.0 |
| 242 | 2 | +1.8 | +114.0 | +120.2 | +86.0 | +112.8 | +114.2 |
| 243 | 0 | -0.2 | +113.5 | +112.9 | -0.2 | +117.3 | +115.2 |
| 244 | 2 | +0.5 | +110.0 | +108.5 | +0.7 | +110.8 | +118.3 |
