# Atom attention at 768 tokens

[Rank zero of 9359](stack-compile-768-kernels.json) showed six matching
patterns per update in training diffusion and six in backward. All 30
forward sequences matched the corresponding recompute sequences in launch
shape, order and symbol. The shapes fit
[32 queries and 128 keys](../../../../openfold3/projects/of3_all_atom/config/model_config.py#L42) and the two additions in the
[attention implementation](../../../../openfold3/core/model/primitives/attention.py#L158).

## Measured GPU work in milliseconds

Forward and recompute start at the nearest large layer normalization before
the softmax and end with the value product. Gradient starts 12 operations
before the corresponding softmax backward and ends with the first matching
normalization backward. These disjoint intervals include query and key work.
The last three columns are subsets. Each of seven device copies per gradient
site had the exact byte count of a full FP32 score tensor. Order and size
cannot establish tensor identity.

| Step | Atoms padded | Forward | Replay | Gradient | Copy/cast | Adds | Device copies |
|---|---:|---:|---:|---:|---:|---:|---:|
| 233 | 2496 | 13.44 | 13.46 | 31.47 | 19.75 | 3.64 | 4.54 |
| 234 | 3072 | 16.44 | 16.49 | 38.42 | 24.21 | 4.47 | 5.58 |
| 235 | 5888 | 31.74 | 31.74 | 72.60 | 45.76 | 8.61 | 10.65 |
| 236 | 10912 | 60.46 | 60.37 | 133.49 | 84.48 | 17.54 | 19.85 |
| 237 | 4256 | 22.66 | 22.68 | 52.74 | 33.28 | 6.18 | 7.71 |

## Projected savings in 10007

Use the median observed milliseconds per thousand padded atoms. Apply the
same fractional saving to each rank and reselect the last arrival over
[23 complete intervals](index-phase-windows.md). The second half-cost
estimate excludes 240–241. The required reduction targets 1% throughput
on [9981](index-adds-768-pair.json). Each scenario includes the preceding one.

| Work targeted | ms/1k | Halve, ms | Omit 240–241, ms | Remove all, ms | Required |
|---|---:|---:|---:|---:|---:|
| Adds and seven copies | 3.27 | 12.3 | 12.5 | 24.7 | Out of reach |
| All copies, casts and those adds | 11.15 | 42.1 | 42.8 | 84.1 | Out of reach |
| Whole measured intervals | 23.22 | 87.6 | 89.0 | 175.2 | 52.9% |

Defer a standalone addition kernel. Even eliminating those adds and every
copy and cast in the measured intervals falls short of 1% under this model.
The [key gather](../../../../openfold3/core/utils/atom_attention_block_utils.py#L186) can repeat the same atom across four windows.
A larger change would need to reduce projection or normalization costs too.
Preserve gradient accumulation order and check actual upstream gradients.
These estimates overlap the [family model](index-backward-size.md).
