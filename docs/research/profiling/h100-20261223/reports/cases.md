# From training calls to hardware counters

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

Eight separate stock training continuations yielded cases with exact forward replay. The first normalization capture selected a smaller tensor, so we repeated capture with a square pair grid. Both results are preserved.

| Capture | Path | Replayed calls | Clean control | Window Δ | Replay |
|---|---|---|---|---:|---|
| [K01](../results/K01.md) | cueq 384 | attention, multiply | A1 | -0.1% | [N01](../results/N01.md) |
| [K02](../results/K02.md) | cueq 768 | attention, multiply | E1 | +5.3% | [N02](../results/N02.md) |
| [K03](../results/K03.md) | cueq 384 | norm | A1 | +5.0% | [N03](../results/N03.md) |
| [K04](../results/K04.md) | cueq 384 | norm | A1 | +4.6% | [N04](../results/N04.md) |
| [K05](../results/K05.md) | cueq 768 | norm | E1 | +7.4% | [N05](../results/N05.md) |
| [K06](../results/K06.md) | cueq 640 | attention, multiply, norm | D1 | +8.3% | [N06](../results/N06.md) |
| [K07](../results/K07.md) | native 384 | attention, multiply, norm | B1 | +4.1% | [N07](../results/N07.md) |
| [K08](../results/K08.md) | triton 384 | attention, multiply, norm | C1 | +2.4% | [N08](../results/N08.md) |

The timing difference covers 233–237. Serialization on update 236 can disturb later work. Each capture followed the same eight-rank setup with a single detailed rank. Isolated replays used a single GPU. The [counter study](ncu.md) and [utilization report](utilization.md) cover different subsets. No counter run contributes to clean throughput.
