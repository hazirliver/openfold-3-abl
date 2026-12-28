# Concurrent Hopper build at 768 tokens

The installed control ran first on eight H100s with training seed 43 from parent 9662. The [clock rows](tpf-overlap-seed43-768-clock.json) show the control first. All times are seconds. The last four columns sum to the allocation.

| Job | Allocation | Setup and launch | Marker to step | Step | Finish |
|---|---:|---:|---:|---:|---:|
| 10085 | 2344 | 51 | 0 | 2250 | 43 |
| 10086 | 2291 | 49 | 1 | 2199 | 42 |

**Measured throughput** changed by +2.31% over the full allocation, +3.11% across all 200 updates and +2.86% over [updates 221–400](tpf-overlap-seed43-768-pair.json) (10.07691 → 9.79706 s/update).

Time saved over 200 updates was +63.46 s. Everything outside those updates contributed -10.46 s, leaving +53 s saved overall. The outside time includes checkpoint and verification costs as well as startup.

At observed times the trial has **+29.79 s** of margin against a 1% full allocation throughput gain. Moving the two Slurm durations by one second each in opposite directions gives +2.225% to +2.402%. The gain meets the 1% target throughout. This checks clock precision only. Run-to-run variation can be larger.

**Trial startup** took 116.76 s through rank release. The wrapper took 0.78 s, launching srun took 0.00 s and rank setup took 100.77 s. After the last rank arrived, the build added 15.15 s. Verification and synchronization took 0.06 s more. All ranks completed the first installation by 119.11 s from wrapper entry, including preparation of the first batch. The 114.56 s of compiler work overlapped startup and is already included in these times.
