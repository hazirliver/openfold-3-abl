# Concurrent Hopper build at 768 tokens

The trial ran first on eight H100s with training seed 42. The [clock rows](tpf-overlap-768-clock.json) show the control first. All times are seconds. The last four columns sum to the allocation.

| Job | Allocation | Setup and launch | Marker to step | Step | Finish |
|---|---:|---:|---:|---:|---:|
| 10058 | 2299 | 51 | 0 | 2211 | 37 |
| 10057 | 2259 | 52 | 0 | 2170 | 37 |

**Measured throughput** changed by +1.77% over the full allocation, +2.79% across all 200 updates and +2.78% over [updates 221–400](tpf-overlap-768-pair.json) (9.93586 → 9.66687 s/update).

Time saved over 200 updates was +56.10 s. Everything outside those updates contributed -16.10 s, leaving +40 s saved overall. The outside time includes checkpoint and verification costs as well as startup.

At observed times the trial has **+17.24 s** of margin against a 1% full allocation throughput gain. Moving the two Slurm durations by one second each in opposite directions gives +1.681% to +1.860%. The gain meets the 1% target throughout. This checks clock precision only. Run-to-run variation can be larger.

**Trial startup** took 116.21 s through rank release. The wrapper took 0.72 s, launching srun took 0.00 s and rank setup took 109.76 s. After the last rank arrived, the build added 5.68 s. Verification and synchronization took 0.05 s more. All ranks completed the first installation by 121.12 s from wrapper entry, including preparation of the first batch. The 114.12 s of compiler work overlapped startup and is already included in these times.
