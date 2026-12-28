# Can input height predict where to share work at 768 tokens?

For each update pair the three tallest inputs with the three shortest, largest with smallest. The signal is the compiled loss input height. No measured arrival time enters the assignment. The four clocks use the same 24 updates (221–244) on eight H100s. They are repeated observations of one schedule.

## Measured rank skew

The last arrival is the latest entry into gradient synchronization. The gap to the mean is the most that perfect balancing could save at unchanged total work before that barrier.

| Job | Tallest last | Last in top three | Mean gap, ms | Sync time, ms |
|---|---:|---:|---:|---:|
| [9333](tpf-slot-arrival-9333.json) | 13/24 | 20/24 | 693.7 | 844.2 |
| [9349](tpf-slot-arrival-9349.json) | 17/24 | 23/24 | 541.8 | 694.7 |
| [9672](tpf-slot-arrival-9672.json) | 15/24 | 23/24 | 684.2 | 837.4 |
| [9677](tpf-slot-arrival-9677.json) | 16/24 | 22/24 | 628.7 | 792.4 |

## Projected change in last arrival

Move the same number of milliseconds from each selected rank to its partner. Add overhead to both partners and reselect the last rank across all eight. Positive means earlier arrival. The three cost-free columns assume no waiting for inputs, transfers or results. The next two charge each of six ranks 50 ms with 200 ms moved per pair. Each donor must have that much work available. With uniform costs and work, only the donor and helper sets matter. The choice of partner within a set has no effect in this model.

| Job | 100 ms | 200 ms | 300 ms | 200 + overhead | Faster updates |
|---|---:|---:|---:|---:|---:|
| 9333 | +76.4 | +136.8 | +175.8 | +99.3 | 19/24 |
| 9349 | +90.2 | +174.8 | +186.7 | +132.1 | 23/24 |
| 9672 | +89.6 | +162.4 | +211.5 | +114.9 | 22/24 |
| 9677 | +89.4 | +171.4 | +217.4 | +129.1 | 22/24 |

## Fixed assignment check

Select fixed pairs from the sum of heights on updates 221–232. Compare to fresh height ordering on 233–244 under the same 200 ms transfer and 50 ms overhead assumptions.

| Job | Fixed ms saved | Per-update ms saved |
|---|---:|---:|
| 9333 | +6.1 | +100.0 |
| 9349 | -58.0 | +114.3 |
| 9672 | -6.3 | +150.0 |
| 9677 | -21.1 | +131.6 |

## Overhead budget with delivery

Each participant pays the same overhead. The first threshold preserves the mean last arrival and the second saves 100 ms per update. A dash means that even free transfers miss the target.

| Work moved per pair | Break-even cost | Cost for 100 ms saving |
|---:|---:|---:|
| 100 ms | 100.0 ms | — |
| 200 ms | 195.6 ms | 86.7 ms |
| 300 ms | 205.6 ms | 98.8 ms |

9349 used background delivery. 9333, 9672 and 9677 used synchronous input, including any loader stalls. The sync interval includes local work and communication. The model changes arrival times only, leaving synchronization and later work unchanged. Actual tasks need an early release point, disjoint work, and compatible random and reduction order. No measured throughput gain follows from this calculation.

## Can a GPU waiting for gradient sync do this work?

Assume the helper can start at its original sync entry. Each donor needs the result before a final stretch of serial work. The model allows 200 ms of independent work per pair, a 50 ms cost per side and immediate availability. It skips moves that would slow the donor. These optimistic savings depend on actual arrival times, which would be unknown at dispatch.

| Job | Due at sync | Before clipping | 500 ms left | 1 s left | Before backward | Minimum lateness for forward work |
|---|---:|---:|---:|---:|---:|---:|
| 9333 | 110.5 | 102.6 | 96.0 | 38.5 | 0.0 | 3065.1 ms |
| 9349 | 133.1 | 129.0 | 56.4 | 24.0 | 0.0 | 3544.0 ms |

Figures are mean milliseconds saved except the last column. The [training order](../../../../openfold3/projects/of3_all_atom/runner.py) requires the loss before backward and clipping. Subtracting just those two intervals gives a latest possible forward deadline. Even the earliest helper relative to its donor misses that deadline before any transfer. For these updates, using spare time at sync requires work due late in backward. Forward work would require scheduling earlier, while the peer still has local work.

In 9349, moving 200 ms per pair must save at least 100 ms on average to justify the next test. Charge the measured clipping interval to each donor. The table shows how much additional serial work can remain after the result is needed. This assumes the peer is ready and the schedule can skip bad moves with perfect foresight.

| Cost per side | Maximum time remaining before clipping |
|---:|---:|
| 0 ms | 260 ms |
| 25 ms | 217 ms |
| 50 ms | 169 ms |
