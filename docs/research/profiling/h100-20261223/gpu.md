# GPU flamegraphs and timelines

[Which run should I open?](RUNS.md) · [Search all 51 experiments](visuals/RUNS.html)

**[Download the interactive report](visuals/H100-offline.zip)** · [Standard flamegraphs, folded stacks and Speedscope files](visuals/GPU-flamegraphs.zip) · [Experiment guide](README.md)

Unzip the interactive report, open **H100-profiling.html** in a browser and select **GPU profiles**. Everything works offline. The separate standard bundle contains one SVG per capture. Open an SVG in a browser to zoom and search, or load its JSON in Speedscope using the left-heavy view.

![Five GPU traces showing compute, communication and CPU waits on a common time scale](visuals/gpu-timeline.png)

## Three questions to try

**Why did cuEq get faster?** Select **cuEq 384** and compare against **Native 384**. The same five updates used 3.11 versus 5.27 seconds of summed GPU work per update. Open the recompute branch, where the model repeats forward work during gradient calculation. That branch alone fell from 800 to 312 ms per update. The clean training runs measured an 11.6% throughput gain. Data preparation, synchronization and overlapping work limit how much of a kernel saving reaches the training loop.

**Why did the GPU sit idle?** Keep cuEq 384 and select **236**, the 16th timed update. Compare with **237**, the next update. Both used two extra model passes. The CPU waited for input with no recorded GPU activity for 6.34 seconds on the first and 0.08 on the second. Zoom and move along the time axis. Each 10 ms bin shows the longest linked activity that started there, with its CPU submission and GPU start times. The gap includes queuing and dependencies. It cannot identify which dependency caused a delay.

**Which operator launched a kernel?** Choose **PyTorch operators** and search for **triangle_attention_bwd**. One path through this gradient operator accounts for 201 ms in the cuDNN backward kernel. Try **layer_norm** to see nested model ranges and PyTorch operations. This is a separate, heavily instrumented capture of update 236 at 384 tokens. Its timings cannot establish an implementation speedup.

## Reading the graphs

- The timeline runs left to right. Each lane measures the fraction of a bin covered by that activity. Lanes may overlap. Busy time counts overlaps once. GPU memory operations here are explicit copies and fills. [Hardware counters](reports/utilization.md) address memory bandwidth inside kernels.
- A flamegraph groups calls from bottom to top. Width sums recorded device durations, including overlaps. The graph shows the CPU scopes that launched work on the GPU. It cannot resolve device-side function calls inside a kernel.
- In a comparison, **blue** means less time in the selected run and **orange** means more. Each leaf uses the larger of its two durations, so a removed kernel stays visible. Parent widths sum those maxima. Hover for absolute times and signed changes. Different symbols can perform equivalent work.
- The marker labels grad and no_grad indicate whether automatic gradient tracking was enabled. Recompute means work repeated for gradient calculation. Block indices appear as an asterisk. No enclosing marker includes work launched by unmarked threads. That category accounts for 41.7% of cuEq 384 device work. We leave it unassigned.

## Capture coverage

| Profile | What it covers |
|---|---|
| S01, S02, S03 | cuEq, native and Triton at 384 tokens, rank 0, updates 233–237 |
| S04, S05 | cuEq at 640 and 768 tokens, same rank and update numbers |
| S06, S07 | Separate cuEq 384 checks on rank 0 at 320–323 and rank 1 at 233–237 |
| T01 | PyTorch operators and kernels on rank 0, cuEq 384, update 236 |

Comparisons are limited to S01–S05. Changing token limits can change which atoms fit. The five full traces are single diagnostic runs. Use the [15 clean restarts](reports/controls.md) for speed estimates.

The Nsight exports join device activities to CUDA calls by process and correlation ID, then use nested model markers open on the submitting thread. Durations are clipped to each observed update. The PyTorch export joins kernels to runtime calls and retains enclosing CPU scopes at submission. Of 3.495 seconds of kernel work, 15.4% lacked an enclosing operator or model range. Symbol templates are removed. Frame names can group multiple implementations. These are aggregate profiles with relative launch examples. Raw traces stay private.

[Timeline methodology](reports/nsys.md) · [PyTorch limitations](reports/torch.md) · [Rebuild and checks](../../../../scripts/openbind/profiling/README.md)
