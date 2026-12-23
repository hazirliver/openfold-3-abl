# What slows down OpenFold3 training on eight H100s?

[Which run should I open?](RUNS.md) · [Search all 51 experiments](visuals/RUNS.html) · [Run your own comparison](../../../../scripts/openbind/profiling/RERUN.md) · [Slurm template](../../../../scripts/openbind/pilot.sbatch)

OpenFold3 learns to predict the 3D structure of molecular complexes. We timed training on OpenBind-0 to find out whether to spend engineering time on data preparation or GPU code.

**At smaller inputs, test faster CPU preparation first. At larger inputs, investigate the GPU work that computes attention gradients.** We measured speed and memory use. Whether a larger input improves prediction quality is a separate question.

[GPU flamegraphs and timelines](gpu.md) · [Eight-page illustrated guide](visuals/H100-profiling.pdf) · [Download the offline explorer](visuals/H100-offline.zip) · [All eight images](visuals/H100-plots.zip) · [Technical reports](index.md)

## How to read the experiment

- **One update** changes the model weights once. Each GPU processes one example. All eight share their gradients, so one late arrival can delay everyone.
- **One crop** is the part of an example sent to one GPU. A token is a molecular unit such as an amino acid residue or a ligand atom. **768 tokens** means room for up to 768 units per GPU. Shorter inputs leave padding. The batch still has eight examples.
- **One recycle** is an extra pass through the model within an update. This repeats some of the GPU work.
- **One restart** loads the same checkpoint after update 200. Updates 201–220 warm up the system. We time the next 180, numbered 221–400. The 15 timing runs use the same seed and example schedule. Enlarging the crop can change which atoms fit.

## 1 · Which GPU code runs fastest?

We held the crop limit at 384 tokens. Native uses the standard model code. Triton replaces triangle attention. NVIDIA cuEquivariance (cuEq) also replaces triangle multiplication. Both operations update how pairs of tokens relate to each other using a third token.

![Three implementations compared by extra model passes. The cuEq advantage rises to about 25 percent with three extra passes.](visuals/02-speed.png)

Across three matched comparisons, cuEq delivered **11.6% more updates per second than native** and **2.9% more than Triton**. The right panel divides native time by each alternative’s time. A ratio of 1 means a tie.

## 2 · Does a larger input process more useful data?

We kept cuEq and changed the token limit. Each size ran three times. A 640-token crop processed about as many real tokens per second as 384. Moving from 640 to 768 cost **29.3% more time per update** and processed **13% fewer real tokens per second**.

![Time per update and peak memory rise, while real tokens per second fall at 768.](visuals/03-crops.png)

[All timing runs and matched pairs](reports/controls.md) · [Which tensors use the memory?](reports/memory.md)

## 3 · Why can one slow input delay eight GPUs?

In a separate 384-token cuEq run we recorded when each GPU process (rank) requested data from its CPU loader. The last process to reach gradient exchange also had the longest input wait in **117 of 180 updates**.

![Each column shows the input wait for all eight processes in one update. The darkest cells move between ranks.](visuals/04-waits.png)

The first trial had a slow update immediately followed by a fast one. We chose these neighbors because both used two recycles. They are **the 16th and 17th timed updates**, numbered **236 and 237** because the counter includes the first 200 updates and 20 warm-ups. They used different examples.

![The first process waits for input for 7.59 seconds, then just 0.15 seconds on the next update.](visuals/05-neighbors.png)

The loader was still processing a multiple sequence alignment (MSA), a collection of related sequences. On the next update it had finished over three seconds early. The blue bars include time other processes spent waiting for the late arrival. A long exchange alone cannot diagnose a network problem.

**Next test** — speed up MSA preparation and time the full training run. A [queue model](reports/input.md) projects a saving of 0.65 seconds per update for a 20% reduction in preparation time. That saving remains untested. [All-rank measurements](results/M01.md)

## 4 · What does GPU utilization tell us?

![The slower native implementation kept the GPU busier. Larger inputs also kept it busier.](visuals/06-activity.png)

A kernel is one function running on the GPU. To examine the cost of larger inputs we replayed individual operations. Each point below sums kernel times for one captured call. Training runs many calls, interleaved with other work.

![Attention backward grows from 2.04 to 14.08 milliseconds as crop size doubles.](visuals/07-kernels.png)

**HBM bandwidth** measures how fast data moves through GPU memory. Peak allocated GiB measures how much memory the model occupies. The heatmap compares bandwidth with processor throughput, matrix arithmetic activity and occupancy, the fraction of available groups of threads resident on the chip.

![At 768 tokens the longest backward attention kernel reaches 3.8 percent of peak memory bandwidth and 12.5 percent occupancy.](visuals/08-pressure.png)

At 768, investigate attention backward scheduling first. Its longest kernel took 12.72 ms of the 14.08 ms call. Low bandwidth and low occupancy leave the limiting resource unresolved. The forward multiplication kernel is a stronger candidate for a bandwidth limit. [Counter coverage and limits](reports/utilization.md)

## 5 · Which GPU calls changed?

![GPU timeline showing compute, communication and CPU input waits across five captures](visuals/gpu-timeline.png)

[Explore the GPU profiles](gpu.md) · [Download standard GPU flamegraphs](visuals/GPU-flamegraphs.zip)

In the offline report, choose **GPU profiles**, then compare **cuEq 384** against **Native 384**. Blue marks less work and orange marks more. The separate PyTorch capture connects model ranges and operators to their kernels where the trace supports it.

## Explore the evidence

Extract the [offline ZIP](visuals/H100-offline.zip) and open **H100-profiling.html**. Search CPU and GPU call paths, compare traces or filter 269 GPU launches. The CPU profiles cover one trainer and its loader over updates 232–238. Wider frames account for more CPU samples. Repeated and unresolved frames reflect the limits of the recorded stacks.

[Standard flamegraphs and Speedscope files](results/P01.md) · [Detailed synthesis](methods.md) · [Report index](index.md) · [Independent checks](independent.md) · [Rebuild](../../../../scripts/openbind/reports/README.md)
