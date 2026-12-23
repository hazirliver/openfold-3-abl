# A-triton · A3 minus A1

> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up.

The paired wall-time difference was +283.5 ms per update over 180 updates on the same eight GPUs.

![Matched wall times](../figures/A-triton.svg)

Does the difference persist within a placement? [A3](A3.md) took 1297.937 s, versus 1246.899 s for [A1](A1.md). Their ratio was 1.0409. Both used fresh restarts, the same step-200 parent and updates 221–400 after 20 warmups. No new instrumentation ran. The second character of each run ID gives launch order.

Differences by recycle count from zero to three were +1.33, +7.59, +9.88, +32.24 s over 49, 48, 43 and 40 updates. Only the endpoints synchronize devices. Cadence can move across update boundaries. This single pair is exploratory. Crop hashes match.

Rebuild with `python3 scripts/openbind/profiling/panel.py`. [Paired data](../exports/comparisons.json) · [All restarts](../reports/controls.md)
