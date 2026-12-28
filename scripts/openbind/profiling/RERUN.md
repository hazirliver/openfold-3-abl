# Compare an OpenFold3 change on one or two H100 nodes

[Guide index](README.md) · [Verify the historical runner](README.md#replay-the-pinned-campaign) · [Results](../../../docs/research/README.md) · [Hopper experiments](#isolated-hopper-experiments)

The default suite compares **stock native PyTorch**, **OF3 Triton**, **cuEquivariance** and **your working tree**. All speed ratios use native as 1×. The three stock configurations are the training paths qualified in the CUDA 12.8 pilot. DeepSpeed Evo is absent from the pinned environment. The optional [TurboPairFormer suite](#turbopairformer-on-hopper) adds three more arms.

[Recorded 384-token controls](../../../docs/research/figures/native-controls.svg) show the plot format with real timing data. New reports add the candidate, training loss and validation plots.

## Test a hypothesis

Use the ordinary working tree for the proposal. Only changes under `openfold3/` go to the candidate. The baseline comes from Git at `--base`. Both sides use the same helpers and runtime. Set `OF3_HOST` and `OF3_STAGE` privately. The commands below assume the existing cluster stage, runtime 8399 and the repository root.

```bash
tools=scripts/openbind/profiling
idea=(--name my-idea --turbo-runtime 8399 --crop 384)
python3 "$tools/rerun.py" "${idea[@]}" --screen           # local rehearsal
python3 "$tools/rerun.py" "${idea[@]}" --screen --check   # read-only cluster preflight
python3 "$tools/rerun.py" "${idea[@]}" --screen --submit  # native + candidate
```

The preflight checks runtime files, the parent receipt, rank count, parent seed, replay state files and CPU audit structure for both epochs. Submission repeats the check. Worker availability and actual GPU input matches are determined later. Use the exact layout, crop and seed options intended for submission.

Inspect the file list before submitting. Give a named candidate a short unique label (up to 14 characters). It runs first, so a failure stops the dependent jobs. An unchanged source tree blocks submission unless you explicitly request a repeat. Every submission takes a fresh snapshot. Compare the candidate core manifest across screen and full runs to confirm the same source was tested.

**Check execution.** For an ordinary Python function or instance method, add `--expect-call openfold3.your_module:YourClass.forward` to the idea array, replacing the example with the actual symbol. Repeat for additional targets. The first training batch on rank zero must call each symbol. This wraps the Python entry point for that batch and counts recomputation. Directly imported aliases, native extensions and code inside a compiled graph may bypass Python wrappers. Instrument the actual dispatch boundary in those cases. A source delta alone cannot prove an optimization ran.

**Read the result.** Copy the short `repeat-XXXXXXXX` directory name printed at submission. After the quality job finishes, fetch into a new local directory. The collector checks the source manifests, timing and dispatch receipts, CPU audit, placement, checkpoint hashes and recomputed scores. It downloads numeric results, manifests and the candidate patch. Keep private code patches private.

```bash
python3 "$tools/collect.py" --fetch repeat-XXXXXXXX results/my-idea-screen
python3 "$tools/collect.py" results/my-idea-screen  # offline verification and rebuild
```

Open `comparison.html` or read `candidate.csv`. Positive throughput change means more updates per second. Lower peak memory and higher selection score favor the candidate. Start with the loss and dispatch checks, then examine timing, memory and per-target quality. This screen measures 200 updates for each arm with the standard 20-update warmup and one validation seed. Allow about 65 minutes on one idle H100 node at 384 tokens. It can flag problems early. Use the full comparison before making a performance claim.

```bash
python3 "$tools/rerun.py" "${idea[@]}" --submit   # all six controls and five seeds
# Same proposal on 16 GPUs at 384 tokens, using the existing audited parent
python3 "$tools/rerun.py" "${idea[@]}" --node "$WORKERS" --per-node 8 \
  --parent-job 8433 --audit-job 8431 --submit
```

At 384 tokens allow about 5–5½ hours per profiled layout, excluding queue delays. For a close decision use `--pairs 3` to reverse run order on alternate rounds. Quality covers round 1 only. To replay a collected change, start in a clean checkout of the reference commit from `plan.json`, review `candidate.patch`, run `git apply -p3 /path/to/candidate.patch` from the repository root and repeat the same options. Verify the core manifest matches. The patch contains the code delta, while the runner ZIP supplies the harness.

## Experiment dashboard

Open [the saved dashboard](../../../docs/research/profiling/dashboard.html) locally in a browser. For a portable copy, use the archive command below and extract the resulting ZIP before opening dashboard.html. The HTML embeds the charts. Downloads resolve against the neighboring files. Use a dedicated directory for your own results. Each successful collection updates its parent dashboard automatically. For nested histories pass `--dashboard-root results` with the collection command.

```bash
tools=scripts/openbind/profiling
python3 "$tools/collect.py" --fetch repeat-XXXXXXXX --raw results/idea
# For an existing collection with a cluster-id, add or recheck the raw profiles
python3 "$tools/collect.py" --raw results/idea
# Rebuild the complete history locally or export a new portable copy
python3 "$tools/dashboard.py" results
python3 "$tools/dashboard.py" results --archive study.zip
```

### Reading the training curves

The Training tab opens with a 10-update trailing window. Choose raw values or windows of 5, 10 or 20 updates. The mean uses available updates at the start of the window. Toggle warmup to exclude updates 201–220 from every window. Elapsed time and cumulative valid tokens still use the original start of the continuation. Choose **Include B’s suite** to overlay the other methods in B’s round.

- **Loss trajectory** compares both selections by optimizer update, elapsed minutes or cumulative valid tokens. The difference plot is available on the update axis for the same suite and round. A positive value means higher loss for B. The 200 updates test short-term behavior after resuming a checkpoint. Convergence needs longer runs.
- **Loss and system behavior** places B’s chosen loss on the left and the selected system or training metric on a separately scaled right axis. Compare throughput with gradient norm, training cadence, learning rate and, where collected, GPU activity, power and energy efficiency. Axis crossings have no numerical meaning.
- **Download SVG** saves an individual chart. **training.csv** includes each update’s checkpoint, rank count, valid tokens, largest cumulative elapsed time across ranks, slowest rank duration, gradient norm, learning rate, loss terms and reporting sample counts. Optional loss terms average only reporting samples. Empty cells are missing values. Hover counts describe the current update.
- The throughput curve divides valid tokens by GPU count and the change in cumulative training time across the trailing window. GPU board efficiency uses summed rank energy over that window. Power and utilization are time-weighted. For the headline benchmark use the synchronized interval in Performance.

The runner exports these values from the original unprofiled rank logs. Collection checks the checksum for new runs and reconciles each trajectory against the recorded losses, gradient norm, checkpoint, elapsed time when available and timed valid-token throughput. Older collections without this CSV retain the loss-by-update view.

**Downloads** includes training and quality measurements, the plan, source patch when present, GPU samples, profile summaries and timeline data. For direct downloads of .nsys-rep and .sqlite files use `--raw` with private OF3_HOST and OF3_STAGE. This checks the replay job and SHA-256 over SSH, reuses matching local files and stores the originals under each report's Git-ignored raw directory. Budget about 300 MB per sampled rank per method for the current captures. Keep these files private. Portable archives omit the raw directory and include source patches and measurements. Review their contents before sharing. After moving a report without raw files rebuild its dashboard to refresh links.

Select a history item to reset A to native and B to its candidate. Use the two selectors for arbitrary suites, methods and rounds. Search accepts method names, crop, layout and job number. Earlier individual jobs open their original reports. Unpaired selections are descriptive. Matched rounds flag throughput drops over 2%, peak allocation or energy increases over 5%, and selection score drops over 0.005. These are review thresholds. Repeat measurements before drawing conclusions. Only round 1 has validation and replay evidence.

**GPU traces** shows one sampled rank per node for native and the candidate where profiling ran. Each timeline bin covers 10 ms and retains the longest linked activity starting in that bin. The flamegraph sums GPU work by enclosing NVTX ranges and shortened symbol. Overlap can make the total exceed wall time. The summary calls out the largest rank-zero increase above 100 ms/update among idle, NCCL alone, launch API, synchronization and host wait. These intervals may overlap. Inspect the original Nsight report for full event order and names.

**Reproduce** reconstructs the command from each plan, replacing private worker names with WORKERS. The current runner may have newer instrumentation than older studies. Compare helper, runtime, checkpoint and source hashes before claiming equivalence. Older reports can lack some receipts.

### Example with two decorators

In a clean checkout with the harness, apply the example once. Skip this step if testing your own change.

```bash
tools=scripts/openbind/profiling
git apply "$tools/compile-triangles.patch"
idea=(--name torch.compile --turbo-runtime 8399 --crop 384
      --expect-compiled-triangles
      --expect-call openfold3.core.model.layers.triangular_attention:TriangleAttention.forward
      --expect-call openfold3.core.model.layers.triangular_multiplicative_update:TriangleMultiplicativeUpdate.forward)
python3 "$tools/rerun.py" "${idea[@]}" --screen --submit
```

The patch adds only `@torch.compile` to the native triangle attention and triangle multiplication forwards. The expectation flag checks for the decorated entry points and positive Dynamo graph and Inductor kernel counts on every rank. It does not enable compilation. Read first-update and all-update times alongside steady-state throughput. The counters are process-wide diagnostics, not a GPU kernel trace. The evaluation path stays stock.

## Monitoring and automatic profiling

Every standard training continuation, including screens, collects NVML and host data. The original five-update smoke test and legacy S-series trace cases retain their separate scripts. Full suites automatically add **two short Nsight Systems replays** after the last clean continuation. Screens can opt in. All replays are separate Slurm jobs. They never enter clean timing or quality comparisons.

| Command option | Training arms | Telemetry | Additional profiles | Default validation seeds |
|---|---|---|---|---:|
| `--screen` | Native and candidate | All GPUs | None | 1 |
| `--screen --profile` | Native and candidate | All GPUs | Native and candidate | 1 |
| Full suite | Four or seven | All GPUs | Native and candidate | 5 |
| Full suite with `--no-profile` | Four or seven | All GPUs | None | 5 |

Use the same candidate options as in the previous section. The example below assumes you have already edited `openfold3/`. Set `WORKERS` to two comma-separated Slurm worker names for the two-node variant.

```bash
tools=scripts/openbind/profiling
idea=(--name my-idea --turbo-runtime 8399 --crop 384)
python3 "$tools/rerun.py" "${idea[@]}" --screen --profile --submit
python3 "$tools/rerun.py" "${idea[@]}" --screen --profile --node "$WORKERS" \
    --parent-job 8433 --audit-job 8431 --submit
```

### Reading the measurements

- **Training windows.** A separate process per rank samples its own GPU by UUID roughly every two seconds. The trainer records 201 boundaries on the same local monotonic clock. The report separates warmup (201–220) from steady state (221–400). It checks rank, device, job and timing identity. Sampling and recording run during training and add some overhead. No GPU synchronization is added per sample.
- **Energy.** Each GPU's cumulative NVML millijoules are interpolated at update boundaries. Sum board energy across all ranks and divide by 180 for steady-state joules per update. Tokens per joule uses the corresponding valid-token count. Host and network power are excluded. Sampled watts provide a cross-check and can differ from the cumulative counter. Short events between samples may be missed.
- **Utilization.** The memory activity percentage measures time with reads or writes. Used GiB comes from NVML. Neither measures achieved HBM bandwidth. The clock-event percentage excludes idle and can include a software power cap or thermal slowdown. Raw reason masks are retained. GPU spread is the range of per-rank mean activity in percentage points.
- **Host measurements.** Local rank zero collects node-wide CPU busy fraction (idle and I/O wait excluded), RAM used from available memory and whole-device block I/O. Shared workers include other processes. Block counters do not cover all traffic to remote storage.
- **Replay.** Both jobs resume at step 200 and stop after 244. Each checks its CPU audit, first-round placement, checkpoint, dispatch, runtime and batch sequence. Nsight traces local rank zero on each worker over 232–238. Five interior EMA-to-EMA intervals (233–237) feed the tables. A distributed trace samples one GPU per node. The summed kernel table includes concurrent work and launches outside Python markers. Host CUDA launch API time includes driver work and delays. NCCL overlap counts overlap with any other recorded GPU activity, including copies. NCCL time alone can include waiting for other ranks. These intervals cannot be added to estimate a speedup.
- **Comparisons.** Inspect the energy and timing ratios together. Check the utilization timeline, slowest or hottest ranks, input waits during idle gaps, synchronization and collective time before interpreting kernel deltas. A faster kernel can have a small end-to-end effect. Rerun a close result with alternating order.

### Outputs and checks

New plans require checksums for the training CSV, step CSV and requested replay views. Older backfilled studies use separate curve-receipts.json files. The collector includes `steps.csv` (per update and rank), `infrastructure.csv` (per phase and rank), `kernels.csv` when profiled, and raw measurements under `observations/`. The standalone HTML embeds the plots. The plan records profiling separately, and the replay IDs are in `submission/profiles`. The collector checks raw observation hashes and recomputes summaries. Original Nsight reports and SQLite exports stay on shared storage unless copied with `--raw`. Keep the stage until raw checks finish.

```bash
python3 "$tools/collect.py" --fetch repeat-XXXXXXXX results/my-idea
python3 "$tools/verify_observations.py" results/my-idea
```

The independent checker reads the exported steps, recomputes energy from window endpoints and checks kernel and overlap accounting. For a separate pass over original rank logs and SQLite, on the cluster set `RUN` to the printed absolute experiment directory and use

```bash
srun -p main -N1 -n1 -c4 --mem=32G -t 00:30:00 --mpi=none \
  python3 -B "$RUN/baseline/src/scripts/openbind/profiling/audit_raw.py" "$RUN"
```

Check `analysis.log` and each replay's `job.log` on failure. Each `baseline/plan/native-profile` or `candidate/plan/candidate-profile` points to an attempt. Open `rank-0/window.nsys-rep` and, on two nodes, `rank-4` or `rank-8` depending on GPUs per worker. An invalid replay blocks dependent analysis and validation. The clean checkpoints and raw measurements remain available. Explicit `--no-profile` skips both replay jobs on a fresh submission.

## Quick start

Run from the repository root with Python 3.12, Git and Bash. If using the portable ZIP, extract it into a clean OpenFold3 checkout at `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569` and run `sha256sum -c openfold3-suite.sha256`. The ZIP contains the harness. The existing private stage supplies the checkpoint, replay files, runtime, data and audits.

```bash
run=scripts/openbind/profiling/rerun.py
python3 "$run"
```

This rehearses the job sequence locally. It never uploads or submits without an explicit option. Edit source under `openfold3/`, then inspect the printed file hashes. The default candidate uses the native code path. Use `--candidate-backend triton` or `--candidate-backend cueq` when the change requires that dispatch. Keep the corresponding observed wrapper calls intact. If a new implementation bypasses them, instrument it in the shared dispatch counter and verifier before using its timings.

Export `OF3_HOST` as your SSH destination and `OF3_STAGE` as the absolute shared path containing your private `pilot.env`. Keep both outside Git. SSH uses batch mode with known host verification. The login host needs Slurm access.

```bash
python3 "$run" --check
# After reviewing the plan, submit one exploratory round.
python3 "$run" --submit
```

Each invocation takes a new snapshot. One round runs four sequential eight-GPU training jobs, two short diagnostic replays, a CPU comparison and a single-GPU validation job. Choose one crop per invocation. For three rounds at 768 use `python3 "$run" --crop 768 --pairs 3 --submit`. This schedules **12 full training continuations**, then analysis and validation. The other crop choices are 384 (default) and 640. Use `--seeds 1` for a faster validation smoke check. Use `--allow-identical` only for a deliberate control repeat. The common step-200 checkpoint was originally trained with cuEq. Every arm resumes that same state.

## TurboPairFormer on Hopper

Use the same launcher and checkout. **Keep the default 3.12 runtime for the original four-arm control.** Supplying `--turbo-runtime` selects the private 3.14 archive for every job in that invocation. The login host and CPU report can still use Python 3.12. No edit to `pilot.env` is needed.

```bash
run=scripts/openbind/profiling/rerun.py
runtime=8399  # build ID for the existing private stage
python3 "$run" --turbo-runtime "$runtime" --check
python3 "$run" --turbo-runtime "$runtime" --turbo-smoke --submit
```

The smoke job uses the reference snapshot with both operators and the common checkpoint. It verifies five updates (201–205), eight ranks, matched draws, finite gradients and loss, and both dispatch paths. The file `baseline/plan/smoke` in the printed run directory points to the attempt. Check `prefix.json` and `partial-verified` there. This diagnostic excludes validation and timing.

For one full round after the smoke job passes, use

```bash
python3 "$run" --turbo-runtime "$runtime" --allow-identical --submit
```

This runs **seven** sequential eight-H100 continuations, two short diagnostic replays, the CPU report and 35 single-GPU evaluations. The unchanged working tree serves as a native repeat. Omit `--allow-identical` for a real code change. Use `--pairs 3` for 21 continuations. Validation evaluates only the first round. All speed ratios use stock native on Python 3.14. Avoid comparing runtimes across rounds with different archives.

| Selector | Training triangle attention | Training triangle multiplication |
|---|---|---|
| `native` | PyTorch | PyTorch |
| `triton` | OF3 Triton | PyTorch |
| `cueq` | cuEq | cuEq |
| `turboatt` | TurboPairFormer | PyTorch |
| `turbomul` | PyTorch | TurboPairFormer |
| `turbo` | TurboPairFormer | TurboPairFormer |

The candidate defaults to native. Pass any selector above to `--candidate-backend` to exercise a change on that path. The TurboPairFormer adapter runs inside `pilot_rank.py`. It binds only the selected training layers on the instantiated model, so a plain upstream YAML by itself does not activate it. Masks and bias are supplied separately. The provider scales the raw queries. Unsupported metadata falls back to native and kernel errors propagate. The dispatch table counts calls and fallbacks from the first batch on rank zero. Checkpoint evaluation remains stock OF3 Triton for all arms. Legacy S01–S07 trace pairs retain their original environments and selectors.

### Rebuild the 3.14 archive

On the private stage use the shared harness directory as `SRC`, with its `scripts/openbind` files and OF3 checkout present. The stage must already contain the pilot’s `env/data/bin/uv`, source, inputs and checkpoint. Run the following steps on the login node with `STAGE` exported.

```bash
cd "$SRC"
runtime=$(sbatch --parsable scripts/openbind/turbo-runtime.sbatch "$SRC/scripts/openbind")
export RUNTIME="$runtime"
sbatch --dependency="afterok:$runtime" --kill-on-invalid-dep=yes scripts/openbind/turbo-test.sbatch
```

The build job installs CPython 3.14.11, the existing CUDA 12.8 pins and TurboPairFormer 0.1.3.post1. It compiles two packages from source, so provide a C/C++ toolchain and the usual RDKit runtime libraries including libXrender. It stores the interpreter and packages together under `env/runtime-<job>.tar` with a separate SHA-256 manifest and package freeze. The second job checks both orientations of both layers on one H100. Repeat `--turbo-smoke` with the new build number before comparing performance.

## Two-node training

Use two distinct Slurm worker names in `WORKERS`, separated by a comma. Each job pins the same workers. Choose one of the following shapes. The examples submit identical-source controls. For experiments remove `--allow-identical` after making the candidate change. Start with `--check` in place of `--submit`.

```bash
run=scripts/openbind/profiling/rerun.py
common=(--turbo-runtime 8399 --allow-identical)
python3 "$run" "${common[@]}" --node "$SINGLE" --crop 384 --submit
python3 "$run" "${common[@]}" --node "$WORKERS" --per-node 4 --crop 384 --submit
python3 "$run" "${common[@]}" --node "$WORKERS" --per-node 8 --crop 384 \
  --parent-job 8433 --audit-job 8431 --submit
```

For 640 tokens change the crop on all three commands. On the **16-GPU command only** replace the final line with `--parent-job 8529 --audit-job 8503 --train-seed 43 --submit`. These IDs are specific to the existing stage. Each invocation runs independently. Use disjoint workers for concurrent comparisons. The 768-token native arm ran out of GPU memory on 2×4, including an `--expandable` allocator retry. Treat 768 as single-node only until requalified. Legacy S01–S07 cases and the five-update smoke job remain single-node. Automatic suite replays support both layouts.

- **1×8 and 2×4** use the same eight-rank step-200 state and data order. Compare crops per second directly after checking source checkpoint and crop fingerprints.
- **2×8** doubles the global batch with one sample per rank. Replay requires 16 rank files, so this uses its own native step-200 parent. Compare backends within each layout. Weak scaling also reflects different sample draws and, at 640, a different training seed. Never pool loss or quality across layouts.
- The timing job audits each rank against the CPU loader, checks finite loss and gradients, and checks the checkpoint and ordered GPU identities. The validation job then evaluates round 1 EMA checkpoints on one GPU with the same stock evaluator for every arm.

To prepare fresh 16-rank inputs, use a new private directory on the shared filesystem with the reference checkout and unpacked suite. Export `STAGE` and `RUNTIME=8399`. Choose `OF3_TRAIN_SEED=42` for 384 or `43` for 640 and export it. Run `bash scripts/openbind/profiling/prepare_two_nodes.sh 640`. It schedules two CPU audits and one native 384 parent and records IDs in `preparation/ids`. Check their logs and Slurm exit status. On a CPU worker with the stage mounted run

```bash
export OF3_AUDIT_RANKS=16
python3 scripts/openbind/check_audit.py "$STAGE/audit-$AUDIT384" \
  --parent "$STAGE/runs/parent-native-384-$PARENT_JOB"
python3 scripts/openbind/check_audit.py "$STAGE/audit-$AUDIT640"
```

Use only a verified parent with 3,200 matched samples and a complete two-epoch audit for the requested crop and seed. Seed 42 failed the 640 audit for 16 ranks. Use the matching job IDs and training seed in the launcher.

To compare layouts, copy each completed `comparison.json` and its `baseline/runs/compare-native-*/summary.json` into `RESULTS/1x8-384/`, `RESULTS/2x4-384/` and `RESULTS/2x8-384/`. Name the native round 1 file `native-summary.json`. Repeat for 640 if desired. Run `python3 scripts/openbind/profiling/scaling.py RESULTS` from the checkout. Open `scaling.html` for the combined charts, or use `scaling.csv` for analysis.

## Read the result

Set `RUN` to the private experiment directory printed at submission. After the quality job finishes, download the standalone report and open it in a browser.

```bash
scp "$OF3_HOST:$RUN/comparison.html" "./${RUN##*/}.html"
```

- **Speed** uses the slowest rank's synchronized elapsed time for updates 221–400 after 20 warm-up steps. Plots show median within-round throughput ratios and median absolute values. The order reverses on alternate rounds. Validation, profiling and checkpoint I/O are outside timing.
- **Loss** shows ten-update means from 201 through 400. The table includes the maximum absolute difference of rank-mean losses and the mean pre-clipping gradient norm. These reveal instability but cannot prove numerical parity.
- **Quality** uses the first round's verified step-400 EMA checkpoints for all selected arms. A fresh process runs the stock reference code with OF3 Triton evaluation, data seed 42 and the planned evaluation seeds. Scores are the mean of the lowest predicted distance error sample and each metric's best of five rollouts, using OF3's own selection code. We average seeds per target and compute paired differences against native, with 2,000 paired target bootstrap draws for metrics with at least two targets. RMSD is lower-is-better. The other displayed scores are higher-is-better.
- **Coverage** is limited to the four staged targets 7ohe, 7kud, 7vus and 7fb8. Target IDs, eligibility, runtime and checkpoint hashes must match the expected comparison. The selection score uses this revision's fine-tuning weights over eligible metrics. The full JSON includes weights and target IDs. The small panel can catch regressions but cannot establish equivalence or generalization. Repeating evaluation seeds estimates sampling variation. Independent training seeds and a larger frozen holdout are still needed for promotion.

The approach follows [TurboPairFormer, Figure 10 and Appendix G.5](https://arxiv.org/pdf/2610.05854#page=27). Its cohort, checkpoint, training workload and scoring weights differ. Its published scores should stay separate from this comparison. [NVIDIA's support matrix](https://docs.nvidia.com/cuda/cuequivariance/) lists generic H100 triangle attention. The archived H100 attention captures showed sm80 symbols. cuEq remains a useful measured competitor.

## Verify an operator before training

Use `parity.compare_calls` on the same inputs and output gradient for both differentiable callables. Include all trainable tensors as named arguments, including bias. For example, with compatible wrappers and a captured batch in a PyTorch environment, run

```python
from scripts.openbind.profiling.parity import compare_calls

measurements = compare_calls(stock, candidate, inputs, output_gradient)
```

Five calls per implementation measure maximum absolute error, relative L2 with a 1e-12 denominator floor, and bitwise repeatability of every output and input gradient. Missing gradients, nonfinite values and dtype or shape changes fail. Calibrate limits on stock replays first. Pass `limits={"output": {"max_abs": ..., "relative_l2": ...}, "d_bias": ..., ...}` for every returned name to enforce them. Without limits the helper only measures differences. It is a separate operator test since the launcher cannot infer an arbitrary candidate's tensor interface.

## Reproduce and troubleshoot

The run directory contains `plan.json`, two source trees, file manifests, generated YAMLs, verified checkpoints, rank logs, per-seed scores, `comparison.json`, Markdown, SVGs and HTML. Preserve the whole directory and the original stage. The timing report remains available if quality fails. Check `submission/ids`, `analysis.log`, `quality.log` and each attempt's `job.log`. Rebuild the report on a worker with access to the original absolute paths.

```bash
export PYTHONPATH="$RUN/baseline/src"
python3 "$PYTHONPATH/scripts/openbind/profiling/suite.py" "$RUN" --quality
```

Omit `--quality` only to regenerate an explicitly timing-only report. To check the harness locally or rebuild the portable archive, run

```bash
python3 -m unittest scripts.openbind.profiling.test_{rerun,suite,parity}
python3 scripts/openbind/profiling/bundle.py /tmp/openfold3-suite.zip
```

## Optional paired Nsight traces

S02 runs the native triangle operations on eight H100s. Each GPU processes one sample per update with a crop of up to 384 molecular tokens. An update is one optimizer step. All jobs resume the same verified checkpoint after step 200.

Edit code under `openfold3/`. From the repository root, run these commands separately.

```bash
run=scripts/openbind/profiling/rerun.py
python3 "$run" S02 --check
# Review "changes" for the files you intend to test.
python3 "$run" S02 --submit
```

Without either flag the launcher rehearses locally. The check also tests access to staged inputs and counts idle nodes. Only submission uploads the snapshots and schedules work. Record the printed private experiment directory and Slurm IDs.

The default baseline is the study revision `3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569`. Use `--base HEAD` for local edits against your current commit, or `--base <commit>` for an earlier reference. Each invocation snapshots again. The candidate includes tracked working files, deletions and nonignored new source files under `openfold3/`. Stage other new assets with Git. The runtime, dependencies and harness are shared. Changes outside this package do not become candidate-only changes. The launcher rejects changed dependency metadata. For identical trees, request a repeat with `--allow-identical`.

1. **Measure speed.** The reference and candidate each train through step 400 without Nsight. Steps 201–220 warm up. Seconds per update and throughput use steps 221–400.
2. **Explain the difference.** Both versions restart from step 200. Nsight Systems traces rank 0 over steps 232–238. The comparison uses the five interior steps 233–237 to avoid capture edges. The runs stop after 244. GPU telemetry covers all eight devices every two seconds during the diagnostic jobs.
3. **Compare.** Slurm runs the jobs sequentially on one requested node, then runs CPU analysis. A failed job stops dependent jobs. The analysis checks workload, runtime, checkpoint and rank placement within each pair. Investigate loss differences separately before accepting an optimization.

Use `--pairs 0` for two traces only, or `--pairs 3` for three timing pairs in alternating order plus two traces. One timing pair is exploratory. To choose a specific node use `--node NAME`. Other cases use the same workflow. S01 switches to cuEq, S03 to Triton. S04 and S05 use cuEq with crops of 640 and 768 tokens. S06 uses cuEq at 384 and analyzes steps 320–323. S07 uses cuEq at 384 and traces rank 1.

## Inspect results

Set `RUN` locally to the full printed private experiment directory.

```bash
ssh "$OF3_HOST" "cat '$RUN/submission/ids'; squeue --me"
ssh "$OF3_HOST" "cat '$RUN/comparison.md'"
mkdir -p "./${RUN##*/}"
for side in baseline candidate; do
    scp "$OF3_HOST:$RUN/traces/$side/window.nsys-rep" "./${RUN##*/}/$side.nsys-rep"
done
```

Open the two files in Nsight Systems. Use the clean throughput change in `comparison.md` to judge speed. Positive means faster. GPU busy time measures recorded activity, not achieved compute throughput or memory bandwidth.

- `comparison.json` contains paired results. `plan.json` records revisions, changed file hashes and job order.
- `traces/{baseline,candidate}/` contains analysis and kernel detail JSON plus links to the original report, SQLite export and telemetry CSV. Keep the original attempt directories. Copy individual files or dereference links when moving the data.
- If analysis fails, inspect `analysis.log`. For training failures, read the attempt path in `candidate/plan/S02` or `baseline/plan/clean-1` on the cluster. That directory holds `job.log`, rank outputs and a `run` file pointing to metrics. These raw files remain available even if comparison fails.

Every submission creates a new private directory. It preserves the original campaign and leaves uploads to object storage and publication separate.

## Isolated Hopper experiments

See the [run log](../../../docs/research/hopper-plan.md) for work already in flight. Keep the stage and SSH destination in private environment variables. Commands below rehearse locally. For an approved scheduled run use a fresh idle worker, add `--check` to the runner first, then replace that flag with `--submit`. Only the experiment helpers apply patches, in temporary snapshots. Using `--experiment` always starts from the specified Git reference and ignores working-tree model edits. The ordinary workflow is unchanged when the flag is absent.

```bash
tools=scripts/openbind/profiling
python3 -B "$tools/rerun.py" S01 --experiment prefetch-4
python3 -B "$tools/rerun.py" --matched-screen --candidate-backend turbo --turbo-runtime 8399 --experiment packed-qkv
python3 -B "$tools/rerun.py" --matched-screen --candidate-backend cueq --turbo-runtime 8399 --experiment rollout-bias
```

The S01 comparison uses cuEq on both sides and includes separate Nsight jobs. For a finished S01 snapshot, run `python3 -B prefetch_report.py /path/to/snapshot --depth 4` in the private environment. This report checks the depth marker on every rank. Use `prefetch-8` with depth 8 for the later sensitivity check.

The matched screen runs native, the named stock backend and the candidate with that backend, reversing order between rounds. It defaults to a single evaluation seed and no profile. Compare the candidate with its corresponding optimized control. The optional `--profile` captures native and candidate as in the full suite. A regular `--screen` still has native and candidate only. Use the full comparison and alternating repeats before promoting a close result.

### Isolated Hopper probes

The helper below stages a stock source archive plus the selected checker on one H100. Replace the example worker and verified capture job ID with the intended placement and capture. Change `dry` to `submit` only for a scheduled check. The script requires the pilot's runtime 8399 and creates a new private directory each time. Check that the Slurm exit code is zero and the corresponding results directory contains `verified`.

```bash
bash scripts/openbind/profiling/hopper_probe.sh dry packed-qkv 384 worker-1
bash scripts/openbind/profiling/hopper_probe.sh dry attention 8137 worker-2
```

For the projection check, compare both orientations and all gradient errors in `check.log`. For attention, the last two JSON lines report 20 event measurements per backend after four warmups. Each row contains milliseconds for forward, backward and the combined call. These measurements include event spacing and possible submission gaps. Nsight Systems and Compute use separate process launches after the ordinary comparison. Never time a benchmark from a counter replay. Keep the tensor, logs and profiler files private.

Run `python3 -B scripts/openbind/profiling/hopper_report.py` on the two original observability suites, or pass paths to collected suites. The generator validates existing telemetry and emits Markdown. Run `python3 -B scripts/openbind/profiling/tpf_sass.py --help` for the offline wheel audit.

Use `python3 -B scripts/openbind/profiling/hopper_activity.py SUITE [SUITE ...]` on clean, collected suites with telemetry. It verifies rank clocks, checks the recycle fingerprints and compares fast and slow quarters with identical recycle proportions. Each arm is grouped independently.

For the independent 384-token depth-8 replication at 2×8 on the original stage, use `--train-seed 43 --parent-job 8529 --audit-job 8502`. Verify the parent against that audit with `OF3_AUDIT_RANKS=16 python3 -B scripts/openbind/check_audit.py "$AUDIT" --parent "$PARENT_DIR"`. The corresponding 640-token audit is 8503. Keep the training seed separate from evaluation seeds 0–4.

### Check gradient memory at 768 on two nodes

Start with a single idle worker using `--per-node 8 --node "$WORKER"`. This gives an instrumented 1×8 reference. On that single node you can also substitute `--candidate-backend native` for cuEq to check allocator pressure. Then run the five-update cuEq diagnostic on two idle workers with four H100s each. The older 1×8 reference 8058 provides the schedule and inputs for comparison. Backend-specific dispatch is checked separately. The preflight checks the 8-rank step-200 parent 8051 and CPU audit 8050. Each test has a 15-minute cap.

```bash
python3 -B scripts/openbind/profiling/rerun.py --reduce-memory \
    --experiment prefetch-8 --candidate-backend cueq --turbo-runtime 8399 \
    --crop 768 --per-node 4 --node "$WORKERS"
```

Run the local rehearsal, then use `--check` and `--submit` separately. Require `partial-verified` and inspect the memory field of `prefix.json`. The reader checks 320 events across all 40 rank updates. Compare device free memory with PyTorch allocated and reserved bytes before flattening and before the third SUM. Post-call values are sampled at host return and may precede asynchronous completion. External allocations include more than communication buffers. A pre-call row survives most failures. Keep incomplete logs private. A successful cuEq prefix validates only these five updates. It cannot qualify native dispatch or a full continuation.

For native dispatch, `--release-first` checks free memory once per rank immediately before the large gradient SUM at step 201. Below 8 GiB free, the diagnostic calls `torch.cuda.empty_cache()` once and records the cost. It aborts before that SUM if less than 4 GiB remains free. These are conservative experimental thresholds. Record the before/after readings, which ranks released memory and the maximum time spent. Test the same single-node placement first. Only the guarded native variant can run the 2×4 diagnostic. All later updates and ordinary training runs keep the original allocator behavior.

Use `bash scripts/openbind/profiling/hopper_probe.sh dry rollout-bias 384 worker-3` to rehearse the no-grad mini-rollout check. For attention, send the extractor to the private host on stdin with `python3 -B - results-JOB` from the probe root. Retain only the verified JSON as `attention-CROP.json` in the results folder. Run `python3 -B scripts/openbind/profiling/hopper_summary.py FOLDER` to render the comparison. The extractor checks the replay recipe hash. If changing that recipe, qualify a new revision separately.

For the CPU H1 parity job, stage `prefetch_parity.sbatch`, `prefetch_parity.py` and `../audit_loader.py` together in a fresh private directory. Export the same pilot variables as the S01 run, plus `PAIR_ROOT` set to its private snapshot. Submit the batch file from the new directory. It rechecks both manifests, runs each loader on eight CPU ranks, and compares every collated batch and the final loader-generator state. Only the numeric summary should be collected. Keep any failure logs private. The maximum rank and worker RSS readings are separate peaks and shared-memory free space is sampled node-wide.

To create a fresh CPU-only snapshot instead, use `bash scripts/openbind/profiling/input_probe.sh dry msa-parallel worker-7` or replace the experiment with `prefetch-4` or `prefetch-8`. With `submit`, this schedules two consecutive loader passes, with eight CPU ranks, 256 GiB host memory, no GPUs and a 90-minute limit. Loader timings include audit overhead. The consumer requests the next draw as soon as checks finish. This measures CPU service separately from GPU-paced delivery.

Additional single-GPU rehearsals follow. Use the archived cuEq capture IDs 8137, 8192 and 8138 for 384, 640 and 768 respectively. For each command, keep the printed manifest digest, job ID and private experiment locator.

```bash
d=scripts/openbind/profiling
bash "$d/hopper_probe.sh" dry shadow-delta 8137 worker-2
bash "$d/hopper_probe.sh" dry hybrid-attn 640 worker-7
bash "$d/hopper_probe.sh" dry pair-swiglu 640 worker-4
bash "$d/hopper_probe.sh" dry rollout-graph 384 worker-3
bash "$d/hopper_probe.sh" dry rollout-replay 384 worker-3
bash "$d/hopper_probe.sh" dry rollout-amp 384 worker-3
bash "$d/hopper_probe.sh" dry denoise-graph 384 worker-3
bash "$d/hopper_probe.sh" dry grad-runs full worker-2
bash "$d/hopper_probe.sh" dry grad-foreach full worker-7
bash "$d/hopper_probe.sh" dry loss-reuse 4401 worker-1
bash "$d/hopper_probe.sh" dry loss-reuse 14388 worker-1
bash "$d/hopper_probe.sh" dry ema-foreach full worker-4
```

The plain rollout replay is a diagnostic. Use `rollout-amp` to match nested training precision. Check each finished non-attention job with `python3 -B - results-JOB < hopper_checks.py` from the private probe directory, supplying the extractor on stdin. Verify the manifest digest against the submission and retain only the emitted JSON. For the specialized reduction, compare the complete forward and backward call as well as the single kernel.

The synthetic `pair-swiglu` check measures the full checkpointed 128 → 512 → 128 transition for both FP32 and BF16 inputs. It runs four warm-up pairs and 20 timed pairs in alternating order. The fused backward writes into private projection buffers. Use only fresh graphs with a single backward. The receipt preserves failed numerical checks. Review `within_tolerance`, `exact`, each gradient and peak allocation before considering a training screen.

Use the following five-update rehearsal before a full matched comparison. The 384-token candidate runs on one node at seed 42. The marker run verifies finite metrics, learning rates, recycle counts, audited samples and any expected dispatch. Check for `partial-verified`, `prefix.json` with 40 matched samples, and 20 first-batch replay calls for the graph. Its 15-minute cap includes startup. Never use a smoke run to claim a speedup.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke \
    --experiment rollout-graph --candidate-backend cueq --turbo-runtime 8399
```

Rehearse the matched suite with `--matched-screen` in place of `--candidate-smoke`. Append `--check` for remote preflight and `--submit` to schedule each requested comparison separately. The isolated experiments also include `grad-runs`, `grad-foreach`, `ema-foreach` and `msa-parallel`. Recheck the real source hash for each snapshot. Source patches apply only inside the staged trees.

After selecting a queue depth, add `--shared-prefetch 4` or `--shared-prefetch 8` to a non-prefetch suite experiment to measure the incremental effect of a second change. Every arm, including the native reference, will use that depth. The runner verifies the same loader digest and all-rank markers. Keep the shared depth in the label when comparing across experiments.

For `ckpt-suffix`, use 384 tokens and cuEq. The source keeps the last 16 of 48 PairFormer blocks' activations during gradient-enabled training. The runner checks every rank's marker. Compare peak allocated and reserved memory before extending the run. For `grad-foreach`, verify five post-reset receipts per rank in the smoke check. Its temporary reference copies increase peak memory and synchronize the device.

The `grad-loop` experiment layers the archived `grad-foreach`, `grad-runs` and `ema-foreach` patches in that order. It verifies each file change as it is applied. Use a five-update smoke to check that all three arithmetic comparisons pass for the same step on every rank before timing. A combined speedup must be measured against an equally prefetched control.

To test whether faster reads expose GPU launch costs, use the same bounded reader and depth 8 in every arm. The `graph-loop` candidate adds the existing token-transformer graph to `grad-loop`. Start with a local rehearsal.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke \
    --experiment graph-loop --candidate-backend cueq --turbo-runtime 8399 \
    --shared-prefetch 8 --shared-readinto
```

Use the usual idle-node and runtime checks before submission. Require 20 graph calls and the clipping path on rank zero's first batch, all three reference comparisons on 40 rank updates, and the same candidate patch in the timed run. Replace `--candidate-smoke` with `--matched-screen --seeds 5` after verification. Compare against the cuEq arm. Use separate earlier screens only to decide whether to investigate an interaction. They used different reader settings.

For 2×8 append `--node "$WORKERS" --parent-job 8433 --audit-job 8431` to the graph-loop smoke above. Select two distinct idle hosts in the placement order. The preflight checks the full archived run 9007 against the 16-rank audit before using its first five updates for comparison. Require 80 receipts, 16 global samples and three reductions per update on every rank. Check the per-update participation counts agree between ranks. Only the arithmetic on this run's tensors is tested for exact equality.

For a separate one-node host diagnostic, replace `--candidate-smoke` with `--candidate-markers --measure-gc`. Keep depth 8, reader and cuEq fixed. The recorder observes cyclic collection without changing its policy. It attaches only on the trainers and writes one file per rank after the last boundary. Check each event against the corresponding trainer timestamps. Include the possibility of device work overlapping a host pause when interpreting these traces.

For the depth-12 sensitivity check, rehearse `bash scripts/openbind/profiling/input_probe.sh dry msa-readinto-12 "$WORKER"` first. This uses the same depth 12 on both sides and varies only the reader. The snapshot records `experiment=msa-readinto` and `shared_prefetch=12`. After full CPU parity, change the shared depth to 12 in the graph-loop rehearsal above. Only graph-loop has this deeper option with a shared bounded reader. Isolate the effect of changing the depth in a separate controlled comparison before recommending it.

### Check ordered FP32 additions

Run both rehearsals. Save the source digests. Substitute `submit` on an idle worker for each one-H100, ten-minute maximum run. Check Slurm completion and the manifest before feeding `hopper_checks.py` to `PYTHONPATH=. python3 -BS - results-JOB` in the private probe directory. Require exact bits in plain and checkpointed execution and unchanged inputs and random state.

```bash
d=scripts/openbind/profiling
bash "$d/hopper_probe.sh" dry bias-adds 768 "$WORKER"
bash "$d/hopper_probe.sh" dry bias-out 768 "$WORKER"
```

The first probe uses the stock strided, contiguous and fused paths. The second isolates removal of in-place writes and then compares native out-of-place strided, native out-of-place contiguous and fused additions. Require paired checkpoint savings above 6 ms versus strided and above 1 ms versus contiguous in both wall and device timings. The measurement includes allocating output storage. These are overlapping comparisons.

After both synthetic checks pass, rehearse the five-update check below and then use `--check` and `--submit` separately. One idle node with eight H100s for at most 15 minutes. Verify the original 9310 model manifest, all 40 draws, dispatch and compiled calls, `partial-verified` and `suite.adds_proofs(plan, attempt)`. Each rank-update checks the first call and one rotating position using detached copies with actual upstream gradients. Require all 80 cases to agree byte for byte. Keep this instrumented run out of the timing comparisons.

```bash
python3 -BS scripts/openbind/profiling/rerun.py --candidate-smoke --adds-check \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

### Check FP32 memory-efficient attention

Rehearse `bash scripts/openbind/profiling/hopper_probe.sh dry bias-sdpa 768 "$WORKER"`. Change `dry` to `submit` on one idle H100. Use the standard private `hopper_checks.py` receipt check and match the rehearsal hash. This is a synthetic tensor-only test. It requires no saved training data.

Compare strided and contiguous bias to the forced memory-efficient PyTorch attention backend. Keep the same query scaling, FP32 inputs, mask, projections and zero dropout. Count bias materialization, backward and checkpoint replay. Check dispatch, RNG state, gradients and allocated peak. Treat unsupported dispatch as a failed feasibility test. Report numerical discrepancies even for a fast path. The screening limit is 0.002 relative L2. A median saving of 10 ms per block vs strided and 4.4 ms vs contiguous would suggest about 240 and 106 ms over 24 calls before overlap. Confirm on the trainer before assigning any end-to-end credit.

Once the isolated backend passes, rehearse an instrumented five-update comparison.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-backend turbo \
    --turbo-runtime 8399 --experiment bias-sdpa --shared-prefetch 8 \
    --node "$WORKER" --candidate-smoke --crop 768
```

Check and submit as for the bias-copy trial below. The snapshot restricts the intervention to the trained FP32 layout with a shared differentiable bias. Require 24 forward and 24 recompute entries on each rank per update. For one forward per rank and update the observer stores detached inputs and output, then replays both operators using the same deterministic upstream gradient outside checkpointing. Require the live output to match the efficient replay, verify backend dispatch on that replay, and compare output and four gradients against the reference at 0.002 relative L2. Reject any missing call, invalid shape, RNG change, audit mismatch or failed threshold. Only after passing all 40 checks, rehearse a separate timing and evaluation run by replacing `--candidate-smoke` with `--matched-screen --seeds 5`. The primary control is hybrid attention with no bias intervention.

Append `--sdpa-upstream` to the five-update smoke command for an independent check with actual gradients. The observer records the incoming gradient at the first forward call and at one rotating position from 2 through 24. These 80 detached replays cover all 24 positions across 40 rank-updates. Check both samples in every rank's `update-checks.json`. Require nonzero finite upstream norms, exact efficient outputs, matching RNG, backend counts and the same 0.002 bound per tensor. This verifies local derivatives at the observed inputs. It cannot establish endpoint equivalence or measure a speedup.

### Check a shared attention bias layout

Rehearse `bash scripts/openbind/profiling/hopper_probe.sh dry bias-layout 768 "$WORKER"`. Substitute `submit` on one idle H100 after checking the rehearsal hash. From the private stage root, feed the current `hopper_checks.py` into `PYTHONPATH=. python3 -B - results-JOB`. Compare the manifest with the rehearsal. This uses synthetic FP32 tensor shapes and strides. No saved training data is required.

Each candidate pays for materializing its shared bias. Check exact output, all nine input and projection gradients and RNG parity. Require 12 alternating timing pairs after two warmups. Use the full checkpointed block with recomputation and backward for the decision. Never add the standalone add time to the block time. Repeat at 640 or 384 only if the larger shape looks worthwhile.

The 768-token live check shares hybrid attention and ordered depth 8. Rehearse with

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-backend turbo \
  --turbo-runtime 8399 --experiment bias-copy --shared-prefetch 8 \
  --node "$WORKER" --candidate-smoke --crop 768
```

Use the usual placement check and submit only a smoke first. Dispatch requires training mode, gradients, the FP32 layout from the synthetic probe and a 32-way broadcast. The candidate materializes only the 36 MiB projection. The smoke separately counts forward and backward recomputation with Torch 2.10. It compares each copy as 32-bit storage including signed zeros. Require all 40 ordered batches and 24 + 24 exact copies per rank per update. A missing call is a failed layout assumption. The synchronous observer runs only in smoke. If it passes, replace `--candidate-smoke` with `--matched-screen --seeds 5` for the clean comparison. Compare the candidate to the hybrid arm labelled `turbo`, including peak memory and power.

### Verify ordered normalization at 384 with cuEq

Start with the corrected backward implementation on the original 384 capture. Rehearse with `bash scripts/openbind/profiling/hopper_probe.sh dry pair-grad 8180 "$WORKER"` and use the same capture checks as below. Keep the older 384 result for comparison. Require exact input gradients, forward agreement and weight and bias errors inside the existing limits before testing the live path.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --experiment graph-loop \
    --candidate-backend cueq --turbo-runtime 8399 --shared-prefetch 12 \
    --shared-readinto --graph-norm-smoke --node "$WORKER"
```

Rehearse and check before submitting. One node, eight H100s, 15-minute cap. Use the bounded reader at depth 12 for this device diagnostic. Check 40 matched draws against 8053 and the original audit. Keep independent optimizer and layer normalization receipts. Check rank-zero dispatch, public shapes and both layout directions against the hypothesis from 9269. Any difference needs inspection. Require 156 comparisons per rank and update, 6,240 each for input, weight and bias, with zero input-gradient error. The backward comparison uses the same saved statistics in both calculations.

After prefix verification, call `norm384_probe.finish(attempt, dispatch)` with the private attempt path and the run's dispatch dictionary from the staged Python package. Only export numerical aggregates. Include no profiling checks in a later timing comparison.

### Replay the captured pair normalizations

The current backward kernel pins operation order for Torch 2.10. Job 9255 rejected the earlier version. To inspect it, apply `scripts/openbind/profiling/pair-grad-v1.patch` in a separate scratch copy. The historical helper digest starts with `0aa026fc`. The runner accepts only the current kernel for a live trial.

Use `bash scripts/openbind/profiling/hopper_probe.sh dry pair-grad 8181 "$WORKER"` to isolate BF16 backward. Use 8192 for 640 and 8180 for 384. Check the capture and manifest hashes, deterministic repeats, RNG, exact forward output and all three gradient errors. Use `hopper_checks.py` on the staged receipt. Require `within_tolerance` on all three layouts for each size.

After the isolated checks, rehearse the live prefix at 768. This applies the three normalization patches to a scratch snapshot and pins the direct and backward kernels separately. Use all eight ranks and check 156 backward calls per rank per update, 104 dense and 52 transposed inputs. The observer shares each unpack of the checkpointed inputs with the reference, recording errors against native backward at the same incoming gradient. Reject incomplete coverage or any threshold miss. No observer runs during clean timing.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke \
    --experiment pair-grad --candidate-backend turbo --turbo-runtime 8399 \
    --shared-prefetch 8 --crop 768 --node "$WORKER"
```

For the 768 dense hardware check use `bash scripts/openbind/profiling/hopper_probe.sh dry norm-counters 8181 "$WORKER"`. Run `python3 -B - results-JOB < norm_extract.py` from the probe directory with the extractor on stdin. Check every kernel against the Systems timeline. Compare the two forward launches as a control. Sum HBM and L2 bytes over all backward kernels including conversions. Report fill operations separately. Keep clock and cache control disabled for application replay. Compare ordinary event times outside both profilers.

For the isolated checkpoint test run `python3 -B -m scripts.openbind.profiling.check_pair_groups` in a training-compatible CPU environment. It checks a four-block native stack with reduced widths. Rehearse `bash scripts/openbind/profiling/hopper_probe.sh dry pair-groups 384 "$WORKER"` before using the idle-node submission protocol. The GPU test uses synthetic data, all 48 blocks, cuEq and a 60 GiB allocator ceiling. Compare one, two and four blocks per nonreentrant checkpoint. Check the two parity draws against the repeated control first. The timing pass uses two warmups and 12 measured trios, with every order twice. Use the synchronized wall-time differences. CUDA event spans can include gaps waiting for host submissions. Run `hopper_checks.py` from the staged snapshot with `PYTHONPATH=.` so the isolated validator is available.

Use `bash scripts/openbind/profiling/hopper_probe.sh dry pair-norm 8180 "$WORKER"` for the 384-token rehearsal. Captures 8192 and 8181 are 640 and 768. Use the existing idle-node protocol with `submit` and check the returned manifest against the rehearsal. The launcher verifies the capture SHA before reading the tensors. Use the standard `hopper_checks.py` extraction on each verified results directory.

The replay requires a bitwise match on stock FP32 forward, a matching incoming gradient norm, and repeatable per-arm results. Capture input gradients were disabled. The harness enables them on both arms to test all three gradients. It transposes the pair dimensions in a second layout check. The Triton forward computes FP32 means, centered variances and affine outputs. Rounding can change because the reductions differ from PyTorch. Both arms use PyTorch's backward with their own forward statistics. Exclude four warmup pairs. Report median forward, backward and total event times and the median paired ratio over the next 20 alternating pairs. These times include any host submission gaps. Require finite comparisons and inspect relative and absolute errors, even if all repeats match.

The third layout keeps the transposed input and materializes the incoming gradient before timing. Compare it with the second layout to check how a shared backward copy affects both timings. Keep the two results separate. The captures do not establish the actual incoming gradient stride at each application site.

To isolate the cost of converting BF16 residuals, repeat the single-device rehearsal with `pair-bf16` instead of `pair-norm`. Use the same capture IDs and verifier. The harness first checks the archived FP32 result. Both arms take BF16 input and incoming gradient. Check `input_roundtrip` and `grad_roundtrip` to see whether the original captured values survive conversion. The cast arm uses the previous FP32 Triton forward and explicit conversion. The direct arm reads and writes BF16 with FP32 arithmetic and expands the saved BF16 input during backward. Require bitwise agreement for output, input gradient and both affine gradients before a timing trial in training. Use the separate no-grad times for early recycles. Adding the gradient-enabled forward time to the forward-plus-backward time would count one forward twice.

The local compiler and interpreter tests are available with `python3 -B -m unittest scripts.openbind.profiling.test_pair_norm scripts.openbind.profiling.test_pair_norm_kernel`. The offline build targets sm90 and assumes 16-byte aligned tensors. Its PTX instruction counts are static diagnostics.

For the integrated normalization, first check `bash scripts/openbind/profiling/hopper_probe.sh dry pair-dispatch full "$WORKER"`. The H100 run checks FP32 and BF16 activations under autocast, both layouts, nonreentrant checkpoint recomputation, all gradients and no-grad replay at three crop sizes. The report lists relative L2 errors in output, input gradient, scale gradient and bias gradient order. Verify the dry manifest and all 12 records.

Rehearse each training command locally first. The experiment applies the same pinned hybrid confidence route and depth-8 loader to both snapshots. Only the candidate changes PairBlock normalization. The native control bypasses the hybrid hook. The hybrid arm uses the `turbo` entry in the report. Check for 492 normalization calls in the candidate and none on controls. Both optimized arms must reproduce 360 TPF attention calls and 16 cuEq attention calls in the first rank-zero batch at training seed 42.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke \
  --experiment pair-norm --candidate-backend turbo --turbo-runtime 8399 \
  --shared-prefetch 8 --crop 768 --node "$WORKER"
python3 -B scripts/openbind/profiling/rerun.py --matched-screen --seeds 5 \
  --experiment pair-norm --candidate-backend turbo --turbo-runtime 8399 \
  --shared-prefetch 8 --crop 768 --node "$WORKER"
```

The prefix checks 40 draws and the schedule against the corresponding original cuEq audit. Compare speed and loss against the same-placement hybrid arm in the full suite. At 640 replace the crop in both commands.

The current `pair-norm` smoke records `rank-0/pair-layout.json` for the first update. Use `pair_layout.validate(receipt, crop)` and cross-check the counts against the first-batch dispatch file. The hooks collect shapes, strides, gradient mode and activation dtypes without retaining activations. A checkpoint replay may exit before a module returns. Inspect input and output counts separately. Clean timing runs omit the hooks.

For the direct BF16 variant, replace `--experiment pair-norm` with `--experiment pair-bf16` in both commands. The runner applies `pair-bf16.patch` on top of `pair-norm.patch` in the candidate only. It pins both Triton kernels. Of the 492 first-batch normalization calls, exactly 468 must go to `_direct`. Smoke verification cross-checks this number against the public BF16 input count. Compare both training variants against their own hybrid control. The isolated `pair-bf16` operator replay makes the direct comparison against the cast-based implementation.

The `loss-reuse` probes use atom counts from a median S05 draw and the L03 peak. They run synthetic forward and backward with 32 samples. Compare stock chunk 2 against reuse at chunk 2. Chunk 1 is a separate memory control and can change rounding. Training should report one first-batch preparation on rank zero.

For `hybrid-attn`, keep TPF for the supported calls and route the FP32 confidence attention fallback through cuEq. Verify synthetic checks at the intended crop and a real 384-token smoke first. The training comparison requires 16 first-batch cuEq attention calls in place of the 16 TPF fallbacks and retains TPF triangle multiplication. Check validation against the TPF arm. The same FP32 matmul policy allows different rounding and masking.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke \
    --experiment hybrid-attn --candidate-backend turbo --turbo-runtime 8399 \
    --shared-prefetch 8 --node worker-7
python3 -B scripts/openbind/profiling/rerun.py --matched-screen \
    --experiment hybrid-attn --candidate-backend turbo --turbo-runtime 8399 \
    --shared-prefetch 8 --also-cueq --crop 640 --seeds 5 --node worker-7
```

The optional `--also-cueq` adds a separate stock cuEq arm on the same allocation. Compare the hybrid to stock TPF to estimate the effect of changing the fallback, then to cuEq to decide which backend to use.

### Extend a one-seed screen

Use `extend_seeds.sh` on a verified, single-round matched screen from runtime 8399. It stages the original evaluator in a fresh directory, links the existing training paths for reading, and writes only the extra scores and Slurm receipts there. It runs one fresh process per arm for each of seeds 1–4. The job requests one H100 and has a 55-minute cap. Verify the original run ID and the matching report digest before submitting. Retain the new directory ID. After completion, use that ID with `fetch` to recheck all scores and combine them with local seed 0.

```bash
d=scripts/openbind/profiling
bash "$d/extend_seeds.sh" dry "$SUITE" "$RUN_ID" "$NODE"
bash "$d/extend_seeds.sh" submit "$SUITE" "$RUN_ID" "$NODE"
bash "$d/extend_seeds.sh" fetch "$SUITE" "$SEEDS_ID"
```

Keep the resulting `<suite>-seeds.json` beside its suite directory. Rebuild with `python3 -B "$d/dashboard.py" "$(dirname "$SUITE")" --portable`. The Quality view verifies the source comparison and checkpoint hashes and shows the extra seeds separately from the original score. Review the candidate minus backend score for each seed alongside the aggregate. Seeds repeat evaluation of the same step-400 checkpoints. Assess training variability separately with independent continuations.

### Reprofile depth 8 across all ranks

Use one M01-style diagnostic on cuEq for the full 200-update continuation. The job has a 50-minute limit and repeats the audit and checkpoint checks. Only rank zero receives detailed operator ranges for 232–238. All trainers and workers record outer phases throughout. Keep diagnostic timings separate from clean comparisons.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-markers \
    --experiment prefetch-8 --candidate-backend cueq --turbo-runtime 8399
```

After verification, set `C` to the experiment's candidate directory. From a worker, use `PYTHONPATH="$C/src" python3 -B - "$(tail -1 "$C/plan/candidate-markers")" < hopper_markers.py` with the extractor on stdin. Save its path-free JSON. Run `python3 -B scripts/openbind/profiling/hopper_queue.py REPORT.json --before-ms 306 --after-ms 161` to model depth 8 or deeper. Vary the savings hypotheses. The model assumes all ranks benefit on every step and holds worker service times and unmarked gaps fixed.

The `grad-runs` and `ema-foreach` smoke runs each compare five real updates per rank to stock arithmetic. The first snapshots the actual SUM results before in-place averaging. The second computes the reference from pre-update EMA values. Neither adds a distributed reduction. Require five exact receipts in each rank's `update-checks.json` and inspect participation counts before reporting coverage. The additional copies, reference arithmetic and synchronization apply only to these checks. Measure performance separately.

Run `python3 -B scripts/openbind/profiling/hopper_compare.py FOLDER` on a collected suite. The report shows speed relative to native and the matched optimized backend when present, including warmup and time over the full continuation. Check activity, power and memory alongside valid tokens per second.

To reproduce the illustrative queue interaction table, run the following against the original rank timeline. The two time savings are hypotheses from separate probes. Service times and residual scheduling gaps are fixed in the model.

```bash
python3 -B scripts/openbind/profiling/hopper_queue.py \
    docs/research/profiling/h100-20261223/exports/panel/M01-timeline.json \
    --before-ms 258.723 --after-ms 161.191
```

For a direct depth-4 versus depth-8 confirmation use `python3 -B scripts/openbind/profiling/rerun.py S01 --experiment prefetch-8 --reference-prefetch 4 --pairs 3`. The S01 reader infers the reference from the plan, pins both source hashes and checks all eight loader markers per arm. Pass `--depth 8` to `prefetch_report.py`. The default comparison still uses the unmodified depth-2 reference.

For 8 versus 12, use `--experiment prefetch-12 --reference-prefetch 8 --pairs 3` and pass `--depth 12` to the reader. The CPU-only `input_probe.sh dry prefetch-12 worker-0` rehearsal uses stock depth 2 against 12. The reference depth on the GPU pair is 8. Use an idle worker and replace `dry` with `submit` for the CPU comparison.

To measure the depth effect after accelerating reads and GPU work, first verify both depth-specific graph-loop smoke results and CPU parity. Rehearse the following comparison.

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --node "$WORKER" \
  --experiment prefetch-12 --reference-prefetch 8 --pairs 3 --shared-graph-loop
```

This special case runs three clean pairs in alternating order on one node at 384 with cuEq and runtime 8399. It applies the bounded reader, graph and optimizer changes to both sides. Each training job has a 45-minute limit. The analysis checks all six audits, source manifests, dispatches and update schedules. It omits the two Nsight jobs because the legacy interval reader cannot guarantee per-node coverage for a CUDA Graph. Run the current `prefetch_report.py` with `--depth 12` from the completed snapshot and set `PYTHONPATH=baseline/src` there. Use the full suite for power and endpoint quality. Keep these timings separate from the original S01 comparison.

After the paired S01 analysis completes, use the same `prefetch_report.py` command with `--gaps-only` for a numeric export of updates 233–237. It checks the same clean and replay receipts, full runtime correlation and GPU interval bounds. It compares rank-zero host timings with the median of the seven peers. Host phases can overlap each other. Do not sum the gaps across nested phases or use profiled wall time as clean throughput.

To measure the unlabelled host interval between rollout and diffusion training, pass the stock IPC timeline first, the packed IPC timeline second and any other audited depth-8 marker timelines last. Use the original audits to verify replay identity. The report checks the available schedule fields. Its predicted advance keeps all other work fixed.

```bash
p=docs/research/profiling/hopper-20261225
python3 -B scripts/openbind/profiling/hopper_interval.py "$p/prefetch-8-ipc.json" "$p/pack-perms-ipc.json" "$p/prefetch-8-markers.json"
```

Read the corresponding GPU activity from the local, finalized Nsight SQLite exports. Supply one or more `--trace RANK FILE` pairs. Times are nanoseconds. Output order is the argument order. A copy or kernel crossing a window boundary counts as an intersecting record. Copy byte totals use start timestamps. The following example measures the two archived one-node arms.

```bash
o=docs/research/profiling/observability-20261225
python3 -B scripts/openbind/profiling/hopper_interval_gpu.py --trace 0 "$o/1x8/raw/native-rank-0.sqlite" --trace 0 "$o/1x8/raw/candidate-rank-0.sqlite"
```

The accompanying index microbenchmark uses synthetic arrays and checks every integer against a known answer. The sorted case can reuse contiguous views. The unsorted case exercises the original mask split. Run `bash scripts/openbind/profiling/hopper_probe.sh dry group-index 384 "$WORKER"` first. The usual one-H100 submission and `hopper_checks.py` receipt validation apply. Compare stock with the candidate in eight alternating measured pairs per layout after two warmups. These are synchronized wall times for one indexing function. They exclude any effects of allocator pressure and work queued by other training phases.

For a real prefix check run `python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --experiment group-index --candidate-backend cueq --turbo-runtime 8399 --shared-prefetch 8 --shared-readinto`. The check loads the pinned stock reference from the other arm of this same snapshot. It compares group order, exact integer outputs and RNG state on the same arguments. `verify_group_index.validate` requires one call per rank and update. Report how many split calls fall back to mask indexing and how many groups they contain. Each pair of predicted and reference splits contributes to both counts. These checks add synchronization and repeat work. Exclude their duration from performance results.

### Screen batched integer checks at 768

Run `python3 -BS -m scripts.openbind.profiling.index_batch_probe "$WORKER"`
locally. Repeat with `--check` and then `--submit` on the same idle worker.
This requests one H100 for at most 15 minutes. Compare the original implementation
with the combined ordered split, batched bounds checks and device gather. No
model data, checkpoint or training run is involved.

Pipe local `index_batch_probe --emit` into `python3 -BS - "results-$JOB"`
at the remote probe root. Require completed Slurm accounting and verify the
output locally with `index_batch_probe --validate "$JOB"`. Keep the verified
result in `group-index-batch-768.json`. Both layouts have 8,832 rows and
192 groups with multiple choices. Require exact output, unchanged inputs and
unchanged RNG. After two warmups, require eight wins on sorted keys with
median paired duration reduced by at least 40%. Report the shuffled layout
separately. The dispatch counts cover split selection only. A training trial
also needs evidence of batched check coverage and exact live integer results.

### Screen batched integer checks at 384

Use the same procedure with `--crop 384` on every local invocation, including
`--emit` and `--validate`. Verify the dry manifest prefix `a5d248e8`. This
uses the original 4,416-row fixture and 96 multiple-choice groups. Keep
all other settings, two warmups and eight timed rounds. The 768 selection
criterion checks the isolated routine. It cannot establish the fraction saved
in the full 384 post-rollout phase. For that, [check the budget](#estimate-the-384-token-indexing-budget)
and measure the separate rank intervals on the retained configuration.

### Check batched indexing on 40 audited 384-token draws

The [synthetic screen](#screen-batched-integer-checks-at-384) passed in job
10054. The next diagnostic reuses the bounded depth-8 reader from job 9157.
Rehearse with the repository checkout at the recorded revision.

```bash
m=scripts.openbind.profiling.zip_index_prefix
python -B -m unittest scripts.openbind.profiling.test_zip_index_prefix
python3 -BS -m "$m" "$WORKER"
```

Require plan `c2190b98`, helper manifest `e23a576b`, hook `806cea80` and only
one candidate. Use `--check` then `--submit` on the same idle worker. This
requests eight H100s for up to 15 minutes. Verify Slurm and the partial
marker. Feed the local `--emit` reader into `PYTHONPATH=candidate/src python3 -BS - "$JOB"`
in the private campaign. Check two independent results through
`python3 -BS -m "$m" --validate "$JOB"` and render the verified copy via
`--report "$JOB"`. Require 40 matching rank updates, no input or RNG drift,
exact stock results and unchanged dispatch and split counts from 9157.
Job 10056 passed. The original 9157 summary listed three counters. Both
full `dispatch.json` files have digest prefix `29c724c3` and five counters,
including 818 attention and 48 combine calls. Check the entire record.

On 202–205 only, each draw also runs two synchronized pairs with reversed
order. Every extra call must reproduce the same exact indices and inputs.
Use these timings for diagnosis only. A clean allocation comparison still
needs the retained depth-12 setup and durations including input waits.

### Rehearse batched indexing with retained activations

From the repository root run these local checks.

```bash
python3 -BS -m scripts.openbind.profiling.zip_index_retained
python3 -BS -m unittest scripts.openbind.profiling.test_zip_index_retained
```

Expect plan `7d713e8f`, helpers `fcd24ea3` and one change to the index
implementation. Both arms keep the wide depth-12 decoder, background
delivery, scheduled collections and activations from the last 16 blocks. The launcher
still uses the original suffix entry. Each job has one node, eight GPUs
and a 45-minute limit in the simulated schedule. Receipt tests use
synthetic inputs and CPU callbacks. This command cannot submit jobs.

Before a clean launch, verify and bind both the job ID and digest from
the [40-draw check](#check-batched-indexing-on-40-audited-384-token-draws).
Require eight ordered splits, four successful batch decisions and zero
batch fallbacks at rank zero on update 201. The first-batch hook checks
exactly those counts and then removes itself. Compare the paired savings
in each order with the [queue estimates](#estimate-the-384-token-indexing-budget).
Job 9034 verified retention separately.

Use the qualified launcher for the full comparison. It binds the approved
prefix (10056, `d53964d7`) and requires both measured timing orders to
clear the modeled threshold with 10 ms extra delivery service. The latter
is an experiment selection criterion. Real delivery times can differ.

```bash
runner=scripts.openbind.profiling.zip_index_retained_launch
python3 -BS -m "$runner" "$WORKER"
```

Check for the same plan and helper hashes as above. The launcher uses
the scheduled pair's post-staging hook to install only the clean overlay.
Neither worker has phase callbacks. On an idle worker with no pending
jobs targeting it, run the same command with `--check` and then once
with `--submit`. Verify both 45-minute limits, eight GPUs per job and the
after-success dependency. Bind `hopper_scorecard.RETAINED_INDEX.jobs` to
the confirmed control and trial IDs in that order.
The archived submission ledger for `repeat-xNe7s51i` lists control 10060
before trial 10061.

After both verification markers and successful accounting, from the new
campaign root stream the staged `candidate/src/scripts/openbind/profiling/zip_suffix.py`
to `PYTHONPATH=candidate/src python3 -BS - "$CONTROL" "$TRIAL"`. Repeat
with the checkout's `paired_blocks.py`. Compare two independent exports
of each. Check `hopper_scorecard.timing` at 384 and `paired_blocks.verify`.
Save `zip-index-384-retained.json` and `zip-index-384-retained-blocks.json`.
Compare the resulting throughput with the [input queue sensitivity](#estimate-the-384-token-indexing-budget).

For 10060 → 10061, pipe `zip_index_retained_waits --emit` to
`PYTHONPATH=candidate/src python3 -BS -` from the verified campaign.
Check two independent exports with `--check`. Save the result as
`zip-index-384-retained-waits.json` and use `--report` for Markdown.
The receipt contains seconds per update, wait nanoseconds and signed
ready-minus-request nanoseconds by arm, rank and update. The first 20
updates constrain the queue model but stay outside steady throughput.
Validate the recorded timing partition separately from the depth projection.
The control's inferred service interval on rank 7 at update 219 is negative
under the approximate request clocks, so only project the indexed arm.

To check which stages merit another trace, run
`python3 -BS -m scripts.openbind.profiling.zip_index_retained_phases --collect`
with all five archived 384-token worker traces. Compare its output with
`zip-index-384-retained-phases.json`. Both `--check` and `--report` accept
that summary on stdin and work in the portable checkout. The step and rank
alignment check excludes the seven late positions. It cannot establish
sample identity across the different readers.

For the step-400 comparison, recheck both training jobs and use an empty
private staging directory. Keep the campaign basename and the control-first
order throughout. Use the generated script from the checkout.

```bash
python3 -BS -m scripts.openbind.profiling.zip_index_retained_quality \
    "$EMPTY_DIR" "$CAMPAIGN" "$CONTROL" "$TRIAL"
panel="$EMPTY_DIR/zip_index_retained_quality.sh"
bash "$panel" dry "$CAMPAIGN" "$WORKER" "$CONTROL" "$TRIAL"
```

After confirming an idle worker, replace `dry` with `check`, then `submit`
once for a single H100 with a 39-minute cap. After a verified exit,
read twice via `bash "$panel" read "$CAMPAIGN" "$EVAL_DIR" "$QUALITY_JOB"`.
Require matching exports, the 50 training receipts and both checkpoint
digests. Use `hopper_scorecard.panel(hopper_scorecard.RETAINED_INDEX, 384, data)`
to verify all five evaluation seeds per checkpoint and the index-minus-control
deltas. Save the result as `zip-index-384-retained-quality.json`.

### Check GPU activity inside CUDA Graph replay

Rehearse the diagnostic from the repository root. It uses the depth-8 graph and bounded-reader workload at 384 tokens on one eight-GPU host.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-nsys \
    --experiment graph-loop --candidate-backend cueq --turbo-runtime 8399 \
    --shared-prefetch 8 --shared-readinto --node "$WORKER"
```

Check the plan for a single candidate capture, rank zero, updates 232–238, stopping after 244. Use the existing private preflight and idle-worker procedure. The worker must support Nsight Systems tracing of individual graph nodes. The prefix must match 352 draws under the original CPU audit and clean graph reference. Keep the raw profile and SQLite export private.

Set `C` to the private candidate directory. With the current `graph_trace.py` on stdin, run the following on the same filesystem as the capture.

```bash
attempt=$(tail -1 "$C/plan/candidate-nsys")
test -f "$attempt/partial-verified" &&
    PYTHONPATH="$C/src" python3 -B - "$attempt/rank-0/window.sqlite" < graph_trace.py
```

Require 20 observed launches per update on 233–237, with consistent kernel coverage for all 100 replays. Count overlapping device intervals once. Report time without recorded device work and time with only NCCL separately. A consistent omission in every replay could still escape this check. Use these five instrumented windows to locate delays. Use full, unprofiled pairs for throughput.

Use the same attempt and the clean 9174 run directory to check whether the traced rank delayed its peers. Feed `graph_peers.py` on stdin.

```bash
PYTHONPATH="$C/src" python3 -B - "$attempt" --clean "$reference_run" < graph_peers.py
```

Compare durations within each rank's clock. The seven peers can spend time waiting for rank zero in reductions. Use `callback` and `clean_callback` for the same boundaries. Peer medians of individual phases are not additive.

### Measure transfer between CPU processes

The `pack-perms` candidate combines worker tensor storage for the permutation dictionary, retaining per-key tensor views. The CPU probe compares both arms at depth 8. Check full content, key order and the actual reduction in distinct storages before running a candidate training comparison.

```bash
d=scripts/openbind/profiling
bash "$d/input_probe.sh" dry pack-perms worker-0
bash "$d/input_probe.sh" dry msa-readinto worker-0
bash "$d/input_probe.sh" dry pack-readinto worker-0
python3 -B "$d/rerun.py" --candidate-markers --measure-handoff \
    --experiment prefetch-8 --candidate-backend cueq --turbo-runtime 8399
python3 -B "$d/rerun.py" --candidate-markers --measure-handoff \
    --experiment pack-perms --shared-prefetch 8 --candidate-backend cueq --turbo-runtime 8399
```

Use the marker export command above on both attempts. Require `summary.handoff`, complete rank receipts and positive storage descriptor counts. Queue time contains polling, receiving and unpickling. Unpickling includes descriptor transfers. `potential_ms` estimates the change in last reduction arrival if all descriptor time disappeared on each rank, holding the rest of that update fixed. Compare clean runs separately.

The `pack-readinto` experiment combines exactly the two input patches. Run the individual controls first. Check the same storage counts and fingerprints on the combined CPU comparison before a training screen. Compare each matched suite to its own cuEq arm. A combined speedup over stock alone cannot identify the incremental contribution of the second patch.

To measure packing on top of verified faster reads, keep the reader in every arm with `--experiment pack-perms --shared-prefetch 8 --shared-readinto` and use the matched cuEq screen with runtime 8399. Both manifests must contain the published reader digest. The candidate delta contains only the storage change. The same shared settings allow a separate incremental test of the training loop or rollout replay. Do not combine `--shared-readinto` with another archive patch.

### Combined gradient operations

Run `--experiment grad-loop --shared-prefetch 8 --candidate-backend cueq --turbo-runtime 8399 --candidate-smoke` through the suite runner. This combines the clipping, averaging and EMA patches and their three reference checks. Verify five merged receipts per rank with `exact=1`, check the number actually clipped and verify the expected three reductions per rank. Replace `--candidate-smoke` with `--matched-screen` to remove reference work and time the full training continuation.

### Count nominal pair-block work

Run `python3 -B scripts/openbind/profiling/hopper_flops.py SUITE [SUITE ...]` on collected comparisons. Each rate uses the corresponding summary's verified recycle schedule and measured training duration, including waits. Only dense padded pair-block matrix operations count. The helper excludes recomputation and cannot measure whole-model FLOPs or hardware utilization.

### Compare decoding on the 384-token graph path

Run `python3 -B scripts/openbind/profiling/zip_forecast.py` to estimate worker savings against the graph trace. Use `--window prefix` to reproduce the first 24 timed draws even when the full replay is available. Add `--wide` to inspect the larger CPU-only buffer. It checks the same tensor counts, ZIP member population and compressed and expanded byte totals across matching windows. The sensitivity ranges are model scenarios. The prefix also tests a zero saving after step 244.

The GPU comparison requires the archived full CPU replay with all 1,600 fingerprints matched. Rehearse locally first.

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --pairs 3 --zip-stream --node "$WORKER"
```

Then use `--check` and, on one idle eight-GPU node, `--submit`. Six dependent training jobs have a 45-minute limit each. Both sides use the same 384-token cuEq graph path, bounded reader, one ordered worker per rank, depth 8, training seed 42 and runtime 8399. The private rank launcher wraps worker initialization. Only the candidate enables the decoder. There are no trace or evaluation jobs in this timing comparison.

The final comparison re-reads dispatch, checkpoints, input hashes, learning rates and per-rank times from all six runs. It checks 24 counter files and eight RSS records per attempt. Native and fallback counts and byte volumes must match the qualified CPU replay on 201–400, 221–244 and 221–400. Baseline decoder counters must be zero. Compare the median of three paired throughput gains, all-update totals, P95, rank service times, GPU activity and power. Use `hopper_tails.py --variation` to compare loss differences within and across arms. Preserve the existing quality checks before changing any default.

### Synthetic BF16 residual timing

Use the two commands below for a small CPU rehearsal and the isolated GPU staging check.

```bash
python3 -B -m scripts.openbind.profiling.check_residual_bf16
bash scripts/openbind/profiling/hopper_probe.sh dry residual-bf16 768 "$WORKER"
```

To use one H100 on an idle node, replace `dry` with `submit`. The 30-minute job tests dense and transposed residuals with a dense update. Both arms draw the same small row-shared dropout mask. The fused operation must round the product to BF16 before adding. Exercise no-grad, autograd and checkpoint replay. Each case has four warmups and twenty alternating matched pairs. Require bitwise equality of outputs and required gradients plus identical RNG advancement and output strides. Check paired event times and memory in the validated receipt. The synthetic checkpoint forces full recomputation of the operation. Recheck live recomputation before extrapolating.

### Synthetic residual counters

Run `bash scripts/openbind/profiling/hopper_probe.sh dry residual-counters 768 "$WORKER"`. After checking placement, use `submit` on an idle worker. One H100, 30 minutes. The probe verifies both layouts, then captures one operation per arm with a fixed mask. RNG, validation and backward work are outside each capture.

From the private probe directory, feed the matching `residual_extract.py` to `PYTHONPATH=. python3 -B -S - results-JOB` on stdin. Check the manifest against the dry run and require two native launches and one fused launch per layout. Compare summed HBM and L2 bytes. Use independent event samples for time. In the full research checkout, `python3 -B -m scripts.openbind.profiling.residual_estimate` combines the timing record, two first-batch layouts and the archived seed-42 schedule. The projection charges checkpoint replay once.

### Power and throughput by matrix shape

```bash
python3 -B -m unittest scripts.openbind.profiling.test_shape_power
bash scripts/openbind/profiling/hopper_probe.sh dry shape-power full "$WORKER"
python3 -B -m scripts.openbind.profiling.shape_census --check-native-384
```

The census uses the full research checkout with the S01 and S05 exports. Omit `--check-native-384` to skip the independent SQLite launch-order check. The package also carries the derived counts. Treat the scope times as measured and the attribution to individual shapes as inferred. A matching kernel name alone does not establish the shape.

Use `submit` with one idle H100 for the separate synthetic calibration. The process has a three-minute deadline within a 30-minute allocation. Each shape gets a 500 ms warmup and at least 1,250 ms of measured work in each of two passes in opposite order. Replays use 32 operations per graph and synchronize every four graphs. They reuse the same buffers. Check the output against eager execution and verify both inputs. Extract with `hopper_checks.py`.

Use event time for per-call rates and the difference in NVML energy divided by the interval between the two read midpoints for watts. Each window also includes one utilization and clock reading. The effective bandwidth assumes each input is read once and the output written once. Use hardware counters to measure physical traffic. Matrix weights are transposed contiguous arrays. Batched multiplication uses contiguous inputs, so its timing can differ from either training orientation. The fastest and highest-power windows describe only these operations.

Use `shape-sustain full` in the same launcher to repeat four 768-token shapes with two seconds of warmup and six seconds of timing. The process has a 210-second deadline. Check 25 time pairs per window for the energy counter and direct NVML watts, using each counter's own timestamps. To rebuild the table from the two archived runs and the census, run `python3 -B -m scripts.openbind.profiling.shape_report`.

### Compare optimizer batching on the 768-token stack

Use the single-node smoke first. These commands rehearse locally. Add `--check` to verify the stage and `--submit` for the chosen job on an idle node.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --stack-loop \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"

python3 -B scripts/openbind/profiling/rerun.py --experiment stack-loop \
    --matched-screen --seeds 5 --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

The first command uses the five-update verification path with a 15-minute limit. Require 40 matching draws, 6,240 backward comparisons, 1,280 compiled calls and a nested exact optimizer check per rank and update. Verify clipping and accumulator reset, three reductions, matching counts of global participation and 4,890 EMA fields. The verification copies affect timing and peak memory.

Use the second command only after the first passes. Both optimized arms use hybrid attention, ordered normalization and the same compiled loss. Only the candidate includes the three optimizer changes. The native control takes the original route. Each optimized arm requires 51,200 compiled calls and every input height must match between arms. Compare clean timing through update 400, memory, activity, loss and norm tails, then all 15 checkpoint and seed scores. This screen has its own two-file change manifest. Keep its timings separate from the earlier `stack-compile` comparison.

### Profile a 768-token combined run by phase

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-phases \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Rehearse first and add `--check` to verify the reference job 9310. With `--submit` this schedules one 25-minute, eight-GPU diagnostic on the idle worker. The 44 updates must reproduce 352 audited draws and all 11,264 compiled calls. Match the observed rank assignments with trainer receipts. The clean run may use a different node. The diagnostic records current-stream events over 221–244 and calibrates against the host clock after warmup and after the final drain. A monitor samples each assigned GPU at roughly 100 ms intervals. No GPU clock or power settings are modified.

From the completed private comparison root, pass `phase_energy.py` on stdin to `PYTHONPATH=candidate/src python3 -B -S - JOB`. Retain only the validated aggregate. Energy is interpolated from cumulative readings at calibrated event boundaries. Nested spans charge only the innermost phase. Time outside all spans stays unassigned. A stream interval can include CPU submission gaps and collective waits. A kernel on a different stream may overlap. Use the one-sample shift and interior readings to assess attribution. Avoid interpreting short windows as independent per-kernel power measurements.

For sustained power, compare counter increments and integrated direct readings over the same disjoint intervals of at least one second. Each phase restarts its count at the segment boundary. Total-window counts can cross those boundaries. A phase with zero eligible intervals has no sustained estimate. Adjacent 100 ms increments are sensitive to the cadence of counter updates. Use the gradient sync windows to separate arrival spread from time shared by all ranks on the same host. That shared interval can include local work.

To repeat on two idle hosts with the same eight ranks, replace the last node argument with `--node "$FIRST_WORKER,$SECOND_WORKER" --per-node 4`. Keep the 768 parent, input audit, reference and limit unchanged. Check local GPU indices separately for each host. Never subtract absolute times from different machines. The memory high-water marks at steps 201 and 244 and sampled peak usage do not resolve free memory at each collective.

Save the anonymous output under `docs/research/profiling/hopper-20261225/stack-compile-768-phases.json` or `stack-compile-768-phases-2x4.json`. Run `python3 -B -m scripts.openbind.profiling.phase_report`, adding `--two-nodes` for the latter. The report checks totals, timing, sync coverage and placement. The separate six-second calibration quantifies the disagreement between short counter increments and direct readings.

For arrival and sensor analysis, generate a standalone reader with `python3 -B -m scripts.openbind.profiling.phase_followup --emit`. Run it on stdin in the same private directory using the same interpreter, job and environment as the phase reader. Pipe the JSON to `python3 -B -m scripts.openbind.profiling.phase_followup` locally. It matches the full numeric receipt before saving the two summaries. Add `--report` to render the saved data. Use `--two-nodes` on both local reading and reporting commands for a two-host receipt.

To inspect variation among the five original hybrid controls, stream `hybrid_controls.py` on stdin in the private profiling root with `PYTHONPATH` set to the 9302 baseline source. Supply the five campaign directories in job order 9095, 9199, 9234, 9280 and 9302. The script verifies each campaign and emits only numeric summaries. The five physical placements differ. Interpret the 10 pairwise differences as descriptive measurements with shared runs.

Run `python3 -B -m scripts.openbind.profiling.power_headroom` to render the offline comparison from the three verified 768-token profiles. Save stdout as `power-headroom.html` beside the phase summaries for relative links. The interactive calculation holds active time and energy fixed while removing a chosen fraction of estimated inactive time. Its rate and power are hypothetical.

### Compare the same boards at 768 tokens

Use the six archived receiver runs. From the project root, stream the reader to the existing private stage and check the numeric export against the local measurements.

```bash
set -eo pipefail
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" \
    "cd '$OF3_STAGE' && PYTHONPATH=profiling/repeat-YYSOKNYM/candidate/src python3 -BS -" \
    < scripts/openbind/profiling/stack_power_repeat.py |
    python3 -BS -m scripts.openbind.profiling.stack_power_repeat --validate > "$OUTPUT"
```

Choose a fresh local output file. The reader reorders each group by physical device before removing the identifiers. Compare board positions only within a group. Check full-activity and high-power readings together, then compare with the interval energy counter and the whole-update power. The latter two averages can conceal short peaks.

With the verified export saved as `stack-compile-768-power-repeat.json` in the Hopper results directory, run `python3 -BS -m scripts.openbind.profiling.stack_power_chart` and save stdout beside it as `power-repeat.html`. Rebuild the scorecard afterwards to link the interactive comparison.

### Attribute GPU work in the combined 768-token stack

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-phases --phase-kernels \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Rehearse, check and submit as for the original one-node phase probe. One 25-minute allocation. Keep synchronous delivery. Only rank zero runs Nsight Systems, with CUDA and NVTX collection on updates 232–238. Verify the prefix against 9310, then run the phase reader above and require `kernel_rank` equal to zero. Save separately as `stack-compile-768-kernel-phases.json`. Keep both raw reports on the worker filesystem.

From the private campaign directory, with the rank-zero reader `stack_kernels.py` on stdin, run the following after confirming the recorded job completed successfully.

```bash
attempt=$(tail -1 candidate/plan/candidate-phases)
test -f "$attempt/partial-verified" && test "$(cat "$attempt/id")" = "$JOB" &&
    python3 -B -S - "$attempt/rank-0/window.sqlite" "$JOB"
```

Validate the anonymous JSON with `python3 -B -m scripts.openbind.profiling.stack_kernel_report` locally. Save it and the generated Markdown under `stack-compile-768-kernels` in the profile directory. Use only the five interior EMA-to-EMA intervals. Check for the same 1, 4, 2, 3 and 3 trunk passes as 9333. Separate work issued during a host phase from activity inside it. Treat launch-thread assignments and kernel families as estimates. Keep Nsight timings out of speed comparisons.

For the second pass use the same immutable SQLite export and the validated summary as `REF`. Generate the standalone reader locally with `python3 -B -S -m scripts.openbind.profiling.stack_patterns --emit "$REF"`. Stream the source to `python3 -B -S - "$SQLITE" "$JOB"` where the private trace lives. Pipe its output back to `python3 -B -S -m scripts.openbind.profiling.stack_patterns --check "$REF"`. Only accept the resulting aggregate when every command succeeds. The first pass must reproduce the original summary. The next pass ranks recurring shapes by issued device time and checks totals. Neighbors are adjacent kernels on one stream, ignoring copies and fills recorded as transfer operations. They do not establish data dependencies. Confirm names, direction and dtypes at the call site before testing a fusion. Generate the compact shape tables with `python3 -B -S -m scripts.openbind.profiling.stack_patterns --report "$REF" < "$PATTERNS"` using the checked aggregate.

### Measure a full receiver comparison

```bash
python3 -B scripts/openbind/profiling/rerun.py --receiver-pair \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

After a verified prefix, rehearse, check and submit on one idle 8-GPU worker. The two 60-minute jobs run the same compiled stack with no phase clocks. Both record resources on steps 201, 220 and 400. The first uses the original handoff. The second uses the receiver and logs per-draw ready time and unpinned tensor counts. Verify all 1,600 draws, all 51,200 compiled calls, 200 updates and hardware placement before comparing throughput. This pair isolates input delivery and produces no new quality panel. Read the completed pair by streaming `receiver_pair.py` from the campaign root through `PYTHONPATH=candidate/src python3 -B - "$SYNC_JOB" "$RECEIVE_JOB"`.

To test whether the delivery gain survives faster optimizer work, append `--receiver-loop` to the 768 command above. Both jobs use the same three optimizer changes as the 9335 smoke. Check for `receiver_loop: true` in the plan and the extracted report. Keep 9310 pinned to its original sources, with no batched clipping call. Require one clipping call on each new first batch and match every other dispatch and all 1,600 compiled heights. Use the new synchronous job as the denominator. Watch whether faster updates reduce the share of ready batches. Compare P95, time including warmup, device activity, file descriptors, losses and clipped norms against that same job.

For a separate sensitivity analysis at 384 tokens run `python3 -B -m scripts.openbind.profiling.zip_handoff`. This checks the archived graph trace and two wide decoder CPU receipts. It varies worker rate, queue depth and the fraction of early-batch wait hidden from the trainer. Use the incremental estimates only for prioritizing experiments.

### Isolate batched optimizer work with delivery at 768

```bash
python3 -BS scripts/openbind/profiling/rerun.py --stack-optimizer-pair --pairs 1 \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

The dry rehearsal must show `baseline candidate-compiled` followed by `candidate candidate-batched`. Check with `--check`, then use `--submit` on the same idle worker. Two serial allocations are each capped at one hour. Both receive in the background. The 9310 core runs first. The second uses the same three optimizer changes as 9335. Only the gradient manager and EMA sources may differ. Compare with the synchronous pair 9344 and 9343, which ran in the opposite order.

Check both Slurm exits and the submission ledger. From the private campaign root use `PYTHONPATH=candidate/src python3 -BS - "$COMPILED" "$BATCHED"` with `stack_optimizer_pair.py` on stdin, then with `paired_blocks.py`. Require identical rank placement, loader settings, 1,600 draw identities and compiled heights, 51,200 compiled calls per run and eight matching replay states. The first-batch rescale count must be zero for standard optimizer work and one for batched work. Review the 180-update comparison, time including warmup, block sensitivity, delivery readiness, loss and preclip tails. Evaluate both endpoints separately.

For jobs 9490 and 9491, rehearse `bash scripts/openbind/profiling/stack_optimizer_quality.sh dry repeat-0RKtUDZe "$WORKER"`. After both timing jobs complete, run `check` and then `submit` on an idle worker. The panel uses one H100 with a 39-minute cap. Require ten scores under the archived baseline evaluator and the original five paired seeds. From its private scoring directory reproduce the aggregate results with pipefail enabled and `PYTHONPATH=../repeat-0RKtUDZe/baseline/src python3 -BS -m scripts.openbind.profiling.stack_optimizer_quality export | cmp result.json -`.

### Isolate handoff at 384 with a fixed wide decoder

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --pairs 1 \
    --zip-wide-12 --zip-receiver-pair --node "$WORKER"
```

Use the depth-12 CPU qualification and a successful full decoder comparison before interpreting this measurement. Rehearse, check the stage and then submit two bounded 45-minute jobs. Each runs 200 updates on the same eight H100s with depth 12 and the graph loop. Both jobs deliberately use the candidate decoder. The original baseline selects a different decoder. Only `clean-2` receives batches in the background. Check the 20, 44 and 200 delivery archive counters, worker RSS, all 1,600 draws and assignments, graph dispatch and final verification. Once both jobs complete, stream `zip_receive.py` on stdin from the campaign root to `PYTHONPATH=candidate/src python3 -B - "$SYNC_JOB" "$RECEIVE_JOB"`. Treat a single pair as a screen and compare P95 and all-update time together with timed throughput.

To reverse the execution order, add `--receiver-first` to the 384-token comparison with `--zip-receiver-pair`. Name one worker explicitly. Use the first comparison's placement when available. In this order the submitted receiver is `clean-2`. Its successful completion releases `clean-1`, the synchronous control. The two-job reader still takes the synchronous job ID first. Compare within each pair and check whether order affects the sign or magnitude of the gain.

### Check receiver replay and variation

Use the private directory basenames for `PAIR384` (9360 and 9361) and `PAIR768` (9357 and 9358). Perform the two checks separately. Replace `dry` with `submit` on an idle worker after checking each manifest.

```bash
bash scripts/openbind/profiling/replay_probe.sh dry "$WORKER" \
    "$PAIR384" 9360 9361 "$PAIR768" 9357 9358
bash scripts/openbind/profiling/delivery_probe.sh dry "$WORKER" "$PAIR384"
```

The first check accepts either triple or both. It uses two CPUs and 16 GiB for up to 15 minutes. It verifies hashes of the saved checkpoints and their rank-local replay files before comparing six decoded state components. Inspect equality flags in `results/replay-CROP.json`. Success means the evidence is valid. Read `all_equal` to distinguish matched from different states. Endpoint equality alone cannot establish intermediate RNG parity.

The second check repeats the 384-token input path, including the real CUDA-dependent result thread. Eight CPU processes share one H100 on a single node with 32 CPUs, 256 GiB and a one-hour cap. Neither arm trains. Verify 1,600 ordered tensor fingerprints per arm, generator states, worker traffic and unpinned delivery. This check cannot reproduce training interleavings. Fingerprints and checkpoint contents stay private.

For a descriptive screen of clipping and loss, stream `zip_variation.py` from the stage root. Put the normalization and receiver campaigns' `candidate/src` directories on `PYTHONPATH` in that order. Append the indexing directory when checking indexing jobs. Supply a `--run profiling/repeat-XXXXXXXX ROLE JOB` triple per verified endpoint. Use `--help` for roles. Compare each candidate to the range among synchronous controls. Placement can differ between campaigns.

For both orders use the reversed campaign's `candidate/src` first on `PYTHONPATH` followed by the normalization and indexing snapshots. Supply the reversed pair with roles `receiver-2` and `sync-2`. Inspect the first divergent rank loss and differences on draws where neither gradient clipped. These checks do not establish numerical equivalence.

To interpret board activity, stream `receiver_activity.py` to `PYTHONPATH=candidate/src python3 -B - "$SYNC" "$RECEIVE"` from each campaign root. For the two-host bounded reader use the same command with jobs 9515 and 9516. This splits 1,440 timed rank updates on eight GPUs or 2,880 on sixteen by recycle count and by whether every delivery was ready. Active seconds integrate the sampled utilization gauge. Mean power uses the energy counter. The trainer clock takes the slowest rank total. The groups use the mean across boards. Delivery ordinals identify consumed batches, so inspect neighboring windows before attributing device waits to a host request.

For the 16-rank queue projection stream `receiver_lead.py` to `PYTHONPATH=candidate/src python3 -BS - extract` at the 9515/9516 root. Its only rank data are 200 triples per rank in nanoseconds, ordered by training update from 201. The fields give trainer duration, ready minus request, and elapsed request time. Check the timed late ordinals and waits against the activity report. Rebuild the sensitivity analysis from the saved file locally.

```bash
python3 -BS scripts/openbind/profiling/receiver_lead.py < docs/research/profiling/hopper-20261225/zip16-bounded-receive-lead.json
```

Depth 12 must reproduce the original 16 late handoffs exactly. The model uses the prior training boundary as a proxy for request time and keeps the inferred worker time constant. Each simulated step advances all ranks by one half or all of the difference in their longest wait. Inspect the reported violations of the proxy clock. The simulated speedup needs a separate measurement.

The original 9357/9358 snapshot predates `receiver_pair.py`. For that activity report set `PYTHONPATH="candidate/src:../$PAIR384/candidate/src"` inside the 768 campaign after checking the 384 reader's SHA-256 against `c06744699199b0f1f80b7c749b837fb1aa67c5e53eb85ddc81a40a03af69600b`. Keep the 768 sources first. With the verified JSON receipts at both sizes, rebuild the standalone chart locally from the repository root.

```bash
python3 -B -m scripts.openbind.profiling.receiver_report --include-768 \
    > docs/research/profiling/hopper-20261225/receiver-report.html
```

For the reversed 384 pair pass the synchronous job first, even though it ran second. Save the activity as `receiver-activity-384-reverse.json`. For the 768 pair with the batched optimizer, append the reversed 384 snapshot's `candidate/src` after the current 768 directory on `PYTHONPATH` to supply `receiver_pair.py`. Check that reader's SHA-256 against `5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14`. Save this result as `receiver-activity-768-loop.json`. Add `--include-reverse` or `--include-loop` to the chart command when the respective receipts are available. The overview compares each receiver with its own control and shows how many timed samples reached 100% activity at ≥630 W.

### Observe trainer collection pauses

```bash
python3 -B -S scripts/openbind/profiling/zip_gc.py
python3 -B scripts/openbind/profiling/rerun.py S01 --zip-wide-12 \
    --zip-receiver-pair --zip-gc-observe --pairs 1 --node "$WORKER"
```

The first command models changes to the original 9271 trace using the 9330 CPU decoder measurements. The second rehearses a passive comparison. Use `--check` and then `--submit` on an idle eight-GPU worker. Both 45-minute jobs record trainer collections and synchronization timestamps. The synchronous job runs first. Policy is sampled at trainer, epoch and update boundaries. A transient change between samples could go undetected. Keep the observation pair separate from clean measurements.

After verification stream `zip_gc_activity.py` to `PYTHONPATH=candidate/src python3 -B - SYNC_JOB RECEIVE_JOB` in the campaign directory. It checks every trainer and sensor window, then splits full collections at synchronization and update boundaries. Long events exceed 500 ms. Groups overlap. The host call includes local work and waiting. To estimate an upper bound on arrival advance, hold the observed update starts fixed and remove only each rank’s pre-synchronization overlap before selecting the latest rank again. Such an advance may not survive deferred collections or earlier demand for input.

### Retain activations in the last 16 blocks

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --zip-wide-12 \
    --zip-suffix-pair --pairs 1 --node "$WORKER"
```

Use the local rehearsal, then `--check` and `--submit` for one idle eight-GPU node. The 384-token pair holds depth 12, synchronous delivery, the wide decoder, graph replay and batched optimizer fixed. Both arms have a 45-minute cap. The treatment uses the same patch as 9034. Only the last 16 of 48 blocks retain their internal activations for backward. Require the eight candidate log markers, zero on control and unchanged graph and optimizer dispatch. First-batch cuEq attention and multiplication calls should fall by 32 each. Generic attention should drop by 16.

From the campaign root stream `zip_suffix.py` to `PYTHONPATH=candidate/src python3 -B - CONTROL_JOB SUFFIX_JOB`. Inspect peak allocated and reserved memory, complete timing and P95, clips and loss changes. The memory budget and activation shapes are specific to 384 tokens. Use `python3 -B -m scripts.openbind.profiling.check_ckpt_suffix` in the Torch environment for CPU parity.

### Test ordered indexing with the wide decoder

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --zip-wide-12 --zip-index-pair --pairs 1 --node "$WORKER"
```

Rehearse and check before submission. One eight-GPU node, two sequential 45-minute caps, same synchronous input handling. Both arms run the verified wide decoder at depth 12 with graph replay and optimizer batching. Only the second adds the ordered integer operations tested in 9157. Check for eight first-batch helper calls on rank zero. Both arms must also have 20 graph replays, one clipping call and unchanged cuEq dispatch. After both jobs succeed, run `PYTHONPATH=candidate/src python3 -B - "$BASELINE" "$INDEX"` with `zip_index.py` on stdin in the campaign directory. Confirm all 1,600 ordered samples, fixed decoder traffic, trainer times and device assignments. Inspect unclipped and capped norms, loss and all-in time. A single pair gives a screening result.

### Test ordered normalization with the wide decoder

First check the corrected 384-token gradient replay against capture 8180, then run the [live 384 smoke](#verify-ordered-normalization-at-384-with-cueq). Require all 40 draws, 6,240 checks for each gradient, the optimizer comparisons, exact input gradients, both layouts and the expected dispatch. Keep timing separate from these checks.

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --zip-wide-12 --zip-norm-pair --pairs 1 --node "$WORKER"
```

Rehearse first. Use `--check` and then `--submit` on one idle eight-GPU worker. Both jobs have a 45-minute cap, identical synchronous depth-12 input, cuEq, graph replay and optimizer batching. The second changes the normalization forward, BF16 path and backward together. Neither arm uses the live gradient observer, background handoff or ordered indexing. Confirm 492 first-batch forward dispatches including 468 on the ordered path on rank zero. These counters cannot verify backward accuracy.

After both jobs succeed, stream `zip_norm.py` from the campaign root to `PYTHONPATH=candidate/src python3 -B - "$BASELINE" "$NORM"`. Check all 1,600 samples, worker traffic, GPU assignments, the 180 timed updates, all-update savings, P95, loss gaps and both raw and capped gradient norms. A single pair measures the combined change. It does not isolate the backward kernel or establish quality.

### Check 16 logical ranks on CPU before scaling the wide decoder

```bash
bash scripts/openbind/profiling/zip16_probe.sh dry "$WORKER"
```

Check the local digest and the private runtime, then use `submit` on one idle worker. This comparison uses 16 CPU tasks with four CPUs each, a 512 GiB allocation, no GPUs and a 60-minute limit. Both arms read from parent 8433 on the 384-token audit 8431, with seed 42, one logical loader worker per rank and depth 12. Only the candidate enables the wider native decoder. Both arms must complete in the same attempt. Restart from the original parent on interruption.

After a successful job, confirm the recorded job ID, check `sha256sums` against the digest printed on submission and verify the manifest in the private attempt. Pipe the anonymous `parity-JOB.json` into the local verifier.

```bash
python3 -B scripts/openbind/profiling/zip16_proof.py - --job "$JOB" --manifest "$MANIFEST"
```

Require 3,200 exact matches, no fallbacks and consistent per-rank byte counts in all three windows. Report rank wall times and aggregate worker CPU time separately. This measures input parity for a 16-rank schedule on one CPU host. Throughput and two-node scaling require their own GPU comparison.

### Compare the decoder on two full hosts

Use a qualified 16-rank proof. Set `WORKERS` to two distinct idle workers separated by a comma. The eight-rank replay is ineligible.

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --zip-wide-12 --zip16-pair \
    --pairs 1 --parent-job 8433 --audit-job 8431 --node "$WORKERS"
```

Check the two simulated submissions, then use `--check` to verify the parent, audit and epoch schedule against 9007 before `--submit`. The two 55-minute jobs run in order on the same two hosts with eight H100s each. Both use cuEq, synchronous handoff, depth 12, bounded reads, graph replay and batched optimizer work. Only the second uses the native wide decoder. Each job must match per-rank volumes for updates 201–400, 221–244 and 221–400 and produce complete time, power and memory measurements. A failed control blocks the second job.

After both jobs complete, stream `zip16_compare.py` into `PYTHONPATH=candidate/src python3 -B - "$CONTROL" "$DECODER"` from the private campaign root. Verify 3,200 matching draws and 2,880 timed rank updates. Compare throughput, P95 and all-update savings within the pair, then inspect the loss and clipping tails. This screen has no independent evaluation panel.

### Verify the paired archive decoder campaigns

After all six runs and their comparison succeed, stream `zip_results.py` on stdin from the campaign root with `PYTHONPATH=candidate/src python3 -B - 8` for depth 8 or replace the last argument with `12` for depth 12. This checks both arms, all three pairs and the saved comparison before returning numeric aggregates. Use the three paired gains and all-update time savings, and inspect P95, CPU service, RSS and power. Use the same campaign’s control. Depth and buffer size both differ between the campaigns.

For each completed decoder campaign, stream `hopper_tails.py` to `PYTHONPATH=candidate/src python3 -B - --variation --decoder-details` from the same private directory. The rows in `clip_frequency` count how often an ordered draw exceeded 10 in the three controls, the columns in the three candidates. Each ranges from zero to three. Include the 20 warmups for this diagnostic and loss variation.

In `cadence`, the first three entries are the controls, then the three candidates in matching round order. For updates 221–400 only, cap each maximum rank duration at five seconds and repeat at six. Sum the capped times and the excess above that threshold. Subtract `excess_s`, the difference between the sum of per-update maxima and the longest whole-rank time, to recover the actual timed duration. Activity and power weight the sensor averages by rank seconds. A threshold split describes where the time went. It cannot identify the cause of a delay.

### Score all six decoder checkpoints

```bash
bash scripts/openbind/profiling/zip_quality.sh dry "$CAMPAIGN" "$DEPTH" "$COMPARISON_JOB" "$WORKER"
```

Pass the private repeat directory name, 8 or 12, the completed analysis job and one idle worker. Use `check` to verify the six runs and placement, then `submit` for a separate single-H100 evaluation capped at 75 minutes. No updates are rerun. The staged evaluator checks the checkpoint bytes, dataset, runtime and metric definitions, using five fresh processes per checkpoint, evaluation seeds 0–4, four targets and five rollouts. All six checkpoints share training seed 42. The three paired deltas test repeatability under this protocol.

After a successful exit, check `verified`, `id` and `runner.sha256` in the new private `zip-eval-*` folder. Rebuild with `PYTHONPATH=../"$CAMPAIGN"/candidate/src python3 -B zip_quality.py export` and compare to `result.json`. Save only the aggregate, with matching analysis, evaluation and six training job numbers. The adapter uses the evaluator's reference key internally for the bounded reader. Both arms use cuEq in training.

### Probe background batch receipt

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-phases --threaded-receive \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Use the same rehearsal, preflight and submission sequence as for the phase probe, on one idle worker. This probe reuses the loader’s receive thread and bypasses tensor pinning. Reject changes to sample order, worker count, depth, random state, unpinned CPU storage or compiled calls. An extra fetch at shutdown can be verified and excluded. Check the 44 consumed deliveries per rank, file descriptors, free shared memory and peak resident memory before a longer test.

Save the anonymous phase output as `stack-compile-768-phases-receiver.json` alongside the original single-node profile. Add `--receiver` to the local `phase_report` command and to both local `phase_followup` reading and reporting commands. The comparison uses the instrumented 9333 for phase behavior and the clean 9310 for replay. A fast handoff can overlap work already in flight. Verify any savings on the whole trainer clock.

### Continue the 768-token stack on two hosts

After the 44-update split placement verifies through 244, rehearse the clean continuation.

```bash
python3 -B scripts/openbind/profiling/rerun.py --stack-placement \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --per-node 4 \
    --node "$FIRST_WORKER,$SECOND_WORKER"
```

Use `--check` for the stage, then `--submit` on an idle pair. This is one candidate-only 60-minute run through step 400, with the same eight-rank training parent, audit and single-host reference 9310. Require eight full compiler receipts and the regular LR, input, dispatch and checkpoint checks. Distinct physical GPUs and host configurations make the cross-placement ratio descriptive. This job has no separate checkpoint evaluation.

### Check weak scaling at 768 on sixteen H100s

Use two different idle workers. Pass runtime 8399, training seed 42, the archived 384 parent and the independent 16-rank 768 audit. Run the local rehearsal, then add `--check` and finally `--submit` when the checks pass.

```bash
python3 -B scripts/openbind/profiling/rerun.py --stack-16 --candidate-smoke \
    --experiment stack-compile --candidate-backend turbo --turbo-runtime 8399 \
    --shared-prefetch 8 --crop 768 --node "$WORKER_A,$WORKER_B" \
    --parent-job 8433 --audit-job 8432
```

This launches one 20-minute-capped smoke. Reconcile the 384 parent and 9007 against audit 8431. The 768 audit 8432 has the same sample identities over both epochs, with independent crop hashes. Only the learning rate and recycle schedule carry over from 9007. Require 80 matched 768 draws, 12,480 backward comparisons, 80 sampled compiled checks, 2,560 calls, a single compiled graph on each rank and no memory failure.

Read both diagnostic and timing receipts from their own private campaign directories with `PYTHONPATH=candidate/src python3 -B - "$JOB"` and the local `stack16.py` on stdin. Check the completed job ID. Use the normalized numbers only. After smoke verification replace `--candidate-smoke` by `--scale-after "$SMOKE_RUN"`, where the argument is the smoke run directory relative to the private stage. Retain `--stack-16`. Check then submit a single 75-minute-capped continuation. No other trial or quality job is chained. Verify all 3,200 draws, 102,400 calls, all 80 initial heights, hardware coverage, losses, memory and the final checkpoint. Compare descriptive efficiency to 9310 using valid tokens per second per GPU. The parent, batch size and draw set differ between eight and sixteen ranks.

### Check whether the same 16-rank updates stall at both crops

From the verified 9368 root, stream `stack16_spread.py` to `PYTHONPATH=candidate/src python3 -B - 9368`. Verify that `receipt` reproduces the 9368 report and that `reference_worst_steps` matches the earlier 9007 placement report. Both jobs share 180 update ordinals, rank-local sample identities and recycle counts. Their crops, software and boards differ.

Fix the nine slowest 9007 updates by maximum rank duration. For each represented recycle count, subtract the mean maximum rank duration on the other steps with that count. Average those differences with weights equal to the number of selected steps per count. Repeat at 768 on the same ordinals. Treat the 384 differences as selected extremes. For power, keep the absolute thresholds of 200 W and 630 W because the earlier run lacks enforced limits. Estimated inactive time integrates each rank's utilization over its own callback interval.

For the independent 384-token decoder pair, generate the standalone reader with `python3 -B scripts/openbind/profiling/stack16_spread.py --emit-zip-reader`. This embeds the verifier that the two-host decoder snapshot lacks. Stream its stdout to `PYTHONPATH=candidate/src python3 -B - --zip-pair 9392 9393` from the pair root. Confirm that `receipt` matches the independent pair extraction. Read `preselected_9007` for the original nine slow steps and ranks. The top-level nine were selected from 9392 and are subject to selection bias.

### Test packing before batched matrix multiplication

The 9359 trace contains repeated pairs of copies immediately before matrix multiplications. To reproduce the counts, set `P` to the local evidence prefix ending in `stack-compile-768`. Pass the output of `python3 -B -S -m scripts.openbind.profiling.stack_chains --emit "$P-kernels.json" "$P-patterns.json"` to `python3 -B -S - window.sqlite 9359` on the private rank-zero trace. Use the same two reference files with `--check` locally on the resulting JSON. Use `--report` to generate the table. Neighboring kernels on one stream cannot by themselves identify the calling operator.

```bash
bash scripts/openbind/profiling/hopper_probe.sh dry bmm-pack 768 "$WORKER"
```

Record the source manifest. Replace `dry` with `submit` for one idle H100, 30-minute allocation cap and 10-minute probe alarm. Use the existing single-GPU verifier. An internal Kineto pass runs separately from timing, so avoid nesting external profilers. The test uses synthetic channel-strided inputs, both matrix orientations and nonreentrant checkpoint recomputation. It changes packing after precision selection. Require exact outputs, both gradients, inputs and RNG, and identical GEMM names. Confirm the original inner sequences via `matches_inner_ids` before comparing the four warmup and twenty timed alternating pairs for each orientation. Include extra peak allocation. These results cannot establish training savings.

Version 2 records `device_fill` for each multiplication. Kineto includes an optional `Memset (Device)` immediately before the GEMM where the earlier kernel table excluded fills. Require exactly the same placement in both arms, at most one fill in that position and no other intervening events. Only the two packs contribute to reported copy time. Wall and CUDA event timings still include all work. A change in a demangled kernel digest precludes claiming an exact match to 9359 even when both GEMM names match.

Use `python3 -B -S scripts/openbind/profiling/bmm_symbols.py "$SQLITE"` on 9359 to check the underlying mangled symbols. On the local original exports add `--demangle` with GNU `c++filt` installed. Compare the first 16 hexadecimal characters of each demangler digest with the 9387 diagnostic, in FP32, BF16 and mixed order. The successful 9388 receipt stores raw equality flags only, so keep the name mapping as separate evidence.

### Check actual batched matrix layouts

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --bmm-probe \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

After rehearsal and `--check`, use `--submit` for a single five-update diagnostic on one idle 8-GPU node with a 15-minute cap. The core matches 9310. Check the 40 draws, compiled chunk coverage, gradient checks and partial verification. On rank zero, step 203, the observer records only layouts and dispatch counts at eight candidate sites. Verify `rank-0/bmm-203.json` with `bmm_observer.validate`. A valid mismatch is a result. Check for eight original products, eight recomputed products and 16 backward products with the same dtypes, operand layouts and upstream strides as 9388. The observer uses local dispatch modes, so its runtime cannot measure an optimization.

After confirming all eight sites, replace `--bmm-probe` with `--bmm-pack-check`. The same five-update diagnostic now checks all eight ranks. Each BMM dispatch computes the original and packed product with the original effective precision. It checks both packed operands and the product bit-for-bit, verifies result strides, checks RNG state and returns the packed product. Each rank must write five `bmm-checks.json` rows in step order in its own directory. Recheck with `suite.bmm_proofs(plan, attempt)`. Expect 2,560 operand checks and 1,280 product, stride and RNG checks. These comparisons synchronize the device and allocate additional buffers. Exclude their timings and memory peaks from clean comparisons.

### Time packing after the eight-rank check

```bash
python3 -B scripts/openbind/profiling/rerun.py --bmm-pair \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Rehearse locally, add `--check`, then use `--submit` on one idle worker. The two 60-minute limits cover separate 200-update runs. Stock runs first. A successful stock run releases the packing arm. Both use synchronous input delivery, 20 warmup updates, identical resource checks and the 9310 reference. The packed arm keeps the layout checks and dispatch counters. It omits duplicate products, device synchronizations for comparison and RNG checks. The measured difference includes the cost of the hooks.

Pass `receiver_pair.py` on stdin to `PYTHONPATH=candidate/src python3 -B - STOCK_JOB PACKED_JOB` from the campaign directory after both jobs succeed. Check all 1,600 samples and compiled heights, identical GPU assignments, 24 snapshots per arm and exactly 51,200 packed products with 102,400 operands. Review loss tails, preclip norms, peak allocation, timed throughput and full elapsed time. Repeat a small gain in reverse order before promotion.

For the 768-token numerical comparison, emit the standalone reader with `python3 -B scripts/openbind/profiling/stack_variation.py --emit-reader`. Stream it from the private profiling directory to `PYTHONPATH="$BMM/candidate/src" python3 -B - "$RECEIVER" "$LOOP" "$BMM"`. Use just the first directory argument for the original receiver pair. Add the optimizer and packing directories in order after each pair passes. The original 9310 run is the reference. Compare first loss differences, preclip norms above 10, and rank-level changes on shared unclipped draws with variation among repeated controls. This comparison allows different boards between pairs and compares no timing.

### Check fused BF16 residuals at 768

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --residual-check \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Rehearse, add `--check`, then use `--submit` for one idle eight-GPU worker with a 15-minute cap. This marker run uses the compiled 9310 path and the original dropout mask. It verifies the BF16 product rounding and residual output at four sites in each of 52 blocks, checks replayed masks and RNG states, and checks both input gradients before branch accumulation. It preserves the usual checkpoint stopping behavior.

Read the 40 proofs with `suite.residual_proofs(plan, attempt)`. Require recycles 1, 3, 1, 2, 1 on every rank, 29,952 outputs, 8,320 replayed masks and 16,640 gradient comparisons. Check the standard dispatch, draw and normalization receipts separately. The duplicate calculations synchronize every site, so exclude this run from speed and memory comparisons.

### Time the fused BF16 residuals at 768

Run only after the all-rank check above passes. Job 9415 passed on the same 9310 workload.

```bash
python3 -B scripts/openbind/profiling/rerun.py --residual-pair \
  --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
  --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Rehearse locally, check prerequisites with `--check`, then use `--submit` on one idle node. The plain job must pass before the fused job starts. Both have a one-hour cap. The candidate keeps the original dropout draw and performs the BF16 rounding inside the fused operation. Timing includes binding, validation and counting. The duplicate reference computation and RNG snapshots run only in the earlier diagnostic.

From the private run root, send `residual_pair.py` on stdin to `PYTHONPATH=candidate/src python3 -B - PLAIN_JOB FUSED_JOB`. Require 1,600 matched rank-updates, 51,200 compiled calls per arm, 1,143,168 fused calls, 285,792 transposed inputs and 332,800 backward visits. Check timing over 180 and 200 updates, allocation, activity, power, loss and preclip tails. Compare both new arms on the same boards. The isolated projection is about one percent, so repeat a small win in reverse order before drawing conclusions.

### TPF shared-memory layout on one H100

```bash
bash scripts/openbind/profiling/hopper_probe.sh dry sr-banks 8138 "$WORKER"
```

Record the manifest, then replace `dry` with `submit` on one idle worker. Use the original 768-token attention capture. The replay changes only the shared FP32 bias gradient row stride from 65 to 68 words in a scratch build. It checks the stock wheel, a rebuild of the same source and the padded variant. Both rebuilds use the same compiler and target sm_90a. Require bitwise equality for output and four gradients, unchanged CPU and GPU RNG, and matching source and input hashes. The replay has a nine-minute alarm within a 30-minute allocation.

Stream `hopper_checks.py` to `python3 -B - results-JOB` from the private probe directory. Match its manifest to the rehearsal. Subtract the candidate’s time from each control within each of 24 balanced trios, then take the median. Check the full call and backward separately. Require at least 20 wins each and a median saving of at least 1 ms on the full call against both controls before considering a training run. Profile counters independently from timing.

To examine how padding affects contention, rehearse `bash scripts/openbind/profiling/hopper_probe.sh dry sr-counters 8138 "$WORKER"` and replace `dry` with `submit` on an idle worker. This capture uses Nsight Compute kernel replay with cache flushing and unchanged clock control. Each build must produce the same three large grids and one smaller grid as the 8943 capture. Stream `sr_counters.py` to `python3 -B - results-JOB` in the probe folder. Check aggregate bank conflicts, shared memory wavefronts, local accesses and register counts. The report averages percentages equally across the four launches. Use the unprofiled trios above for performance.

### BF16 row tiling on one H100

```bash
python3 -B -m unittest scripts.openbind.profiling.test_transition_tiles
bash scripts/openbind/profiling/hopper_probe.sh dry transition-tiles 768 "$WORKER"
```

Use `submit` with an idle worker. The 30-minute job caps the benchmark process at ten minutes. The four captured CUDA graphs execute the same three BF16 matrix products, stock SiLU and multiplication on 589,824 rows of width 128. Compare a full pass and 4,096-, 8,192- and 16,384-row strips. Scratch counts include only the three explicit width-512 buffers. Graph and library storage are additional.

Extract with `hopper_checks.py`. Require bitwise agreement against eager output on both inputs for the full and tiled arms. Any mismatch suppresses the affected summary. Four warmups and 20 alternating timed pairs include all operations from the first projection through the output but exclude input refresh, checking and graph setup. A win merits an independent traffic check. The probe excludes autograd, normalization, masks and live capture costs.

For the follow-up, use `transition-sweep` in the same command. The full graph is still the control. Repeat 16,384 and cover 18,432, 24,576, 32,768, 49,152, 65,536 and 98,304 rows. Use the default and sweep receipts independently to check the repeated point. Keep any search winner provisional pending replication.

### Further isolated probes

- Use `python3 -B -m scripts.openbind.profiling.test_deflate_probe --measure` for synthetic NPZ files on a host with NumPy and libdeflate. It times fresh-process bounded and one-shot reads in ABBA order, including CRC verification. Each child has one warmup and five measurements. The one-shot implementation is for this synthetic test only.
- `python3 -B -m scripts.openbind.profiling.check_zip_chunks --measure` compares the default reader with four compressed request limits on synthetic files. Check paired wall ratios and CPU times, compressed tails, read counts, and the decoded digest. Run with one BLAS thread.
- `python3 -B -m scripts.openbind.profiling.check_zip_staging --measure` compares eight sequential 24 MiB members with one 192 MiB member under equal output volume. Both use synthetic numeric arrays, pickle disabled, exact duplicate ZIP64 sizes, bounded RSS via a 1,280 MiB address space limit and fresh ABBA children. Read both throughput and extra RSS. These timings exclude object parsing.
- `bash scripts/openbind/profiling/input_probe.sh dry archive-cost worker-0` rehearses a 30-minute CPU probe. The job first replays an unmodified depth-8 reference. The bounded reader must match all 44 draws on all eight ranks, including sampler order and tensor fingerprints. Require zero differences in `prefix_parity`. Raw receipts remain in scratch. Only the second arm records per-member timing on draws 21–44.
- Read time includes `readinto` and the nested `raw_ns` spent in buffered reads, including cache hits. It excludes opens, seeks and diagnostic header checks. Compare raw and thread CPU time. Inspect compressed input presented repeatedly to DEFLATE and `tail_excess_bytes` beyond 64 KiB. Instrumentation adds overhead.
- Compare strict header `coverage` with the format-agnostic `size_only` ceiling. Both use tiered limits. The new `size_budget.classes` applies 256 MiB inflated and 64 MiB compressed to a member then a whole archive. Separately, `size_budget.sequential` and per-rank `eligible_ns` estimate a decoder staging one member at a time with those member limits and 512 MiB each for file size and summed output. Require a regular file, distinct array keys, at most eight entries, DEFLATE, no flags, the shared library, and recognized headers including exact duplicate sizes. All coverage times are upper bounds on work in scope. This job does no native decoding.
- Rehearse `bash scripts/openbind/profiling/input_probe.sh dry zip-prefix "$WORKER"` from the repository root. Both CPU arms use the same depth-8 bounded source. Only the candidate worker opts into one sequential libdeflate allocation. It checks input consumption, expanded length and CRC before handing the bytes to the existing reader. Unsupported formats and sizes retain the bounded decoder. Do not use untrusted archives.
- On an idle worker use `submit` for `zip-prefix` (30 minutes). Require all 352 fingerprints, ordered draws and sampler and loader checks. Reconcile 221–244 counters against `archive-cost`, including fallback members and byte counts. Only then consider `zip-full` (one hour) on the same 1,600-draw replay. Both return the usual parity summary plus a `stream` object. Compare slowest worker, CPU, memory and delivery tails. Service durations include consumer work, and member totals are nested within service. The timed prefix is 221–244, full timed window 221–400. These are CPU diagnostics only.
- To measure a single larger synthetic member locally, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -m scripts.openbind.profiling.check_zip_large --measure`. It checks RAM and scratch space before creating a 736 MiB numeric array. Each load runs under a 2.5 GiB child address-space cap.
- `bash scripts/openbind/profiling/input_probe.sh dry zip-wide-prefix "$WORKER"` stages a separate CPU-only capacity test. The private patch allows a single 768 MiB expanded member and 1,280 MiB total expanded bytes per archive. Retain the same compressed, disk, entry count, format, size, CRC and ordering checks. Use `submit` only on an idle node. Reconcile all 352 draws, byte totals and maximum worker RSS before considering `zip-wide-full` with the one-hour limit. These results do not qualify the smaller training decoder.
- For a depth-12 CPU replay, use `zip-wide-12-full` with the same one-hour bound. Check all 1,600 draws at depth 12 and the exact member counts and volumes against the depth-8 capacity test. The matching GPU rehearsal is `python3 -B scripts/openbind/profiling/rerun.py S01 --pairs 3 --zip-wide-12 --node "$WORKER"`. It requires a separately qualified depth-12 proof. Both GPU arms use depth 12, the graph loop and the same bounded reads. Only the candidate opts into native decoding. Compare within each pair. A cross-comparison with the depth-8 screen also changes the buffer size.
- Run `python3 -B scripts/openbind/profiling/hopper_size.py` from the repository root to relate S06 sizes and rank arrival times. Check the overlap window, sample counts, reference schedule and token totals before using the modeled savings. These traces predate graph-loop.
- To recover the optional complete S01/S04/S05 arrival windows, run `python3 -B - < hopper_windows.py` from the private original campaign directory. Store only the numeric output as `arrival-windows.json` with the Hopper reports. Re-run `hopper_size.py` to verify the overlapping windows and shape counts. The exporter checks the SHA-256 of the archived timeline reader.
- Run `python3 -B -m scripts.openbind.profiling.check_loss_compile` on CPU in the training environment to exercise the compiler frontend. Then rehearse `bash scripts/openbind/profiling/hopper_probe.sh dry loss-compile 4401 "$WORKER"` before a one-device submission. This compiles only the existing checkpointed tensor expression. Check a single dynamic graph, 32 invocations per forward and backward pair, RNG, and bitwise stock vs eager reuse agreement. The compiled path reports both absolute and relative L2 errors on outputs and gradients, with a diagnostic limit of 1e−5 on all four. Require exact zeros for the masked probe. Separate cold compile time from six timed permutations. Use `hopper_checks.py` for verification, and inspect `within_tolerance` independently of job completion. Consider 14388 only after verifying the first size.
- `bash scripts/openbind/profiling/input_probe.sh dry worker-cost worker-0` prepares a 30-minute-capped, CPU-only diagnostic. Substitute an idle worker and change `dry` to `submit` after rehearsal. Uses the bounded reader, one worker per rank and depth 8. The driver audits 201–244 on all eight ranks. cProfile records structure and MSA processing on 221–244 only. Check the job exit code, manifest and `cost-JOB.json` for 352 audited batches and 384 phase records in total. Only aggregate labels and costs leave scratch. Inclusive times overlap and include profiling overhead. This diagnostic cannot replace an unprofiled paired run.
- `python -B -m scripts.openbind.profiling.test_msa_readinto --measure stock` and `--measure candidate` use separate processes with synthetic ZIP members. For real draws use `bash scripts/openbind/profiling/input_probe.sh dry msa-readinto worker-0`. Both this experiment and `pack-perms` use runtime 8399 at shared depth 8. After rehearsal change `dry` to `submit` with an idle placement. Check all 1,600 ordered batches, generator state, tensor counts, worker RSS and slowest rank wall time.
- `bash scripts/openbind/profiling/hopper_probe.sh dry sr-bound 8192 worker-0` stages the 640-token TPF backward experiment. Rebuild only in worker scratch. Require a verified probe, matching capture and source digests, exact bitwise outputs and four gradients, confirmed dispatch in all three arms and 24 balanced timing trios. Run `python3 -B - results-JOB < hopper_checks.py` in its private folder with the reader on stdin.
- New monitored trials save `limit_w` when NVML supplies it. `hopper_compare.py` reports 100% activity and ≥90% of the enforced limit jointly over all timed samples. The usual two-second cadence can miss momentary peaks. Read observed power alongside throughput, clock events and kernel counters.
- From a verified matched suite directory, use `PYTHONPATH=baseline/src python3 -B - < hopper_tails.py` with the reader on stdin. It checks the 200-update rank window, loss differences and preclip gradient statistics against both summaries. Use `python3 -B scripts/openbind/profiling/hopper_handoff.py REPORT.json [REPORT2.json ...]` locally for a phase comparison from the depth-8 marker exports.
- For three complete matched rounds or the six clean S01 graph depth runs, use `PYTHONPATH=baseline/src python3 -B - --variation < hopper_tails.py`. The baseline and candidate groups compare repetitions at the same setting. The matched group compares arms within a round. Other entries compare across rounds and settings. All 15 differences share six runs. Use the within-arm spread to interpret outliers. Do not count these as independent replications.

### Test one compiled expression at 768

Rehearse with the following command. The suite uses cuEq at depth 8 and layers the compiler on top of the previous reuse patch in a private snapshot. Both controls use the original expression. A matched suite measures the combined change from stock. Use the synthetic trios to separate compilation from reuse.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke \
    --experiment loss-compile --candidate-backend cueq --turbo-runtime 8399 \
    --shared-prefetch 8 --crop 768 --node "$WORKER"
```

The launcher fixes two Inductor compiler threads per process. The observer checks 32 calls per step including recomputation, one graph per rank and no fallbacks. The prefix compares the first chunk on all 40 rank updates with the eager call at the same input and upstream gradient. Require all receipts, finite values, unchanged RNG and errors ≤1e−5. Do not relax a recompilation failure to make a run pass. Identify the triggering size, stride or operator first. After a successful prefix, replace `--candidate-smoke` with `--matched-screen --seeds 5`. Verify eight 200-step receipts with no observer replay. Report the first update and full 200 alongside the timed window.

### Measure the combined 768-token path

The control and candidate share hybrid attention and the ordered BF16 normalization path. The native backend bypasses both. Only the candidate adds reuse and compilation. Rehearse on one eight-GPU worker.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke \
    --experiment stack-compile --candidate-backend turbo --turbo-runtime 8399 \
    --shared-prefetch 8 --crop 768 --node "$WORKER"
```

Add `--check` before submission. Use `--submit` only on an idle worker. Validate the five-update prefix with `prefix.py` before replacing `--candidate-smoke` with `--matched-screen --seeds 5`. Require 40 matched input records, 6,240 backward comparisons, 40 first-chunk numerical comparisons and a single graph on each rank. Check that the hybrid control and candidate report 492 fused and 468 ordered calls, with both counters explicitly zero on native. Only the candidate should produce chunk receipts, 32 per update on all eight ranks. Compare steady timing, cumulative time including compilation, peak allocation and the checkpoint panel against the shared hybrid control. Count no separate gain for the first reuse patch.

### Reuse the 16-rank audit across placements

The following runs one monitored continuation on four explicit nodes with four GPUs each. Set `WORKERS` to four distinct comma-separated workers. The archived helper overlay stages a fresh verified runtime on the three peers. The original helpers and the model checkout stay unchanged.

```bash
python3 -B scripts/openbind/profiling/rerun.py --placement-only \
    --experiment prefetch-8 --candidate-backend cueq --turbo-runtime 8399 \
    --parent-job 8433 --audit-job 8431 --per-node 4 --node "$WORKERS"
```

Rehearse first, then add `--check`. Submission with `--submit` requires the named workers to be idle. The limit is 55 minutes. To obtain a fresh reference, give two workers and use `--per-node 8`. From the placement folder pass the reader on stdin to `PYTHONPATH=candidate/src python3 -B - ../REFERENCE` using `hopper_placement.py`. This verifies 16 unique assignments, the actual parent, source manifests, input hashes, learning rates, checkpoint and observations. The reader reports a cross-node timing ratio when placements differ. A placement run alone has no validation panel.

Use `python3 -B scripts/openbind/profiling/hopper_spread.py --emit-reader` locally to generate a second stdin reader. Run it from the 4×4 folder as above with the 2×8 reference. It checks the placement receipts, then compares both sets of nine slowest updates and their complements. Each rank uses its own clock. A board reading of 100% active below 200 W can indicate waiting. It cannot identify a collective by itself.

For run-to-run variation, pass two or more collected suite folders to `python3 -B scripts/openbind/profiling/hopper_controls.py`. Use single-pair, original-reader, 384-token 1×8 screens at training seed 42 with cuEq at depth 8. The script checks sources, inputs and placement digests, and includes verified sibling seed extensions where available.

### Test shape dependence across placements

Recheck the original phase profiles in order 9333, 9334 and 9349. Generate the same reader for each with `python3 -B -S -m scripts.openbind.profiling.phase_shape --emit`. In the corresponding verified campaign, pass it to `PYTHONPATH=candidate/src python3 -B -S - "$JOB"` on stdin. Concatenate the three output lines in job order and feed to `python3 -B -S -m scripts.openbind.profiling.phase_shape` locally.

The reader matches every published clock spread and the original phase and arrival summaries. Each host and step supplies a separate center. Predict phase deviations with a single slope fitted on the first 12 steps of 9333. Compare linear and quadratic height features separately. The last 12 steps share draws across placements. A relative error reduction below zero means predicting the local mean performed better. Use absolute RMS error for the receiver wait whose variance is nearly zero. Removing the wait from a phase sum leaves the workload and execution unchanged.

### Stage row statistics in shared memory

Use `bash scripts/openbind/profiling/hopper_probe.sh dry sr-stats 8138 "$WORKER"` on the pinned 768 capture and record the digest. The private variant keeps the 68-word pitch and stages both FP32 arrays with the existing asynchronous copy groups. It guards pointer alignment, tile counts, occupancy and all four wave sizes. The only supported geometry has 32 channels, 4 heads and 768 rows. Rehearse on one idle worker, then replace `dry` with `submit`. The allocation is 30 minutes with a nine-minute replay alarm.

Use `hopper_checks.py` on stdin to `python3 -B - results-JOB` in the completed private probe. Match the manifest to the dry run. Require the original 24-trio gate for both backward and total, with at least 1 ms median total saving against both controls. The third arm measures the combined effect of padding and staging. Do not subtract independent runs to infer the incremental saving.

### Measure retained HBM during attention replay

Rehearse `bash scripts/openbind/profiling/hopper_probe.sh dry tpf-replay-cache 8138 "$WORKER"` and replace `dry` with `submit` on one idle worker. The same limits apply. One checkpointed call and its backward share a private slot. The forward retains exact detached outputs and statistics. The replay copies these into fresh buffers. Both arms clone the public output and use the same backward. The slot releases all cached references on exit, including exceptions.

From the completed probe directory use `PYTHONPATH=. python3 -B - results-JOB` with `tpf_replay_cache.py` on stdin. Match the manifest. Require the same output, four gradients and RNG, 297 MiB incremental retained storage within 1 MiB, no leak and one fewer forward. Require 20 of 24 paired wins and at least 1.6 ms median total saving to justify a live memory study. Each potential additional slot needs its own HBM headroom through peak steps and collective workspaces.

### Check retained-slot memory with the original backward

After the isolated cache replay passes, use the following diagnostic in the current pilot.
It never substitutes a cached result.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --slot-check \
  --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
  --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Rehearse locally and use `--check` before adding `--submit`. The one-node cap is 15 minutes. The observer follows both orientations in blocks 32–47, retaining 32 detached slots during each of five updates. Require bitwise original and recomputed outputs, shadow and log-sum-exp, unchanged RNG across calls, 8 GiB sampled free and zero new allocator retries or OOMs. Use `suite.slot_proofs(plan, attempt)` on the original 40 receipts. Check the normal prefix, dispatch, compiler and gradient receipts too. The probe checks input layouts and site identity. It does not compare all packed input bytes or time an optimized path. The first five updates do not establish peak headroom for all 200.

### Check ordered indexing with background receipt

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --zip-wide-12 \
  --zip-index-pair --zip-index-receiver --pairs 1 --node "$WORKER"
```

Check placement with `--check` and submit with `--submit`. Both 45-minute arms on one idle host have the same background receipt and decoder. The second adds ordered indexing. Feed `zip_index.py` to `PYTHONPATH=candidate/src python3 -B - CONTROL_JOB INDEX_JOB` inside the campaign. Require 1,600 deliveries and 24 resource snapshots per arm, matched traffic and draws, and the original first-batch indexing gate. Compare against the synchronous indexing pair and both earlier receiver pairs. Account for order and memory when interpreting a gain.

To repeat in reverse order on the same host, add `--index-first`. The candidate now runs first. Its verified job ID is the dependency for the synchronous indexing control. Both still receive batches in the background. Keep `CONTROL_JOB INDEX_JOB` in that order for the reader. Require `index_first=true` on the reversed record.

### Check a completed two-host decoder pair

Rehearse with `bash scripts/openbind/profiling/zip16_quality.sh dry repeat-UBDFrLS0 "$WORKER"`. Run `check` before `submit` on an idle host. One GPU, 39-minute cap. Jobs 9392 and 9393, the 9372 replay, graph and decoder checks and the original evaluator must match. Recheck the manifest and the verified marker. With the original candidate snapshot on PYTHONPATH, reproduce `result.json` with `python3 -B -S zip16_quality.py export` in the evaluation directory. Ten evaluations reuse the two final checkpoints.

### Estimate the cost of variable kernel work

Use `stack_step_cost.py --emit "$REF"` for the recorded 9359 trace with REF pointing to `stack-compile-768-kernels.json`. Pass the emitted source to `python3 -B -S - "$attempt/rank-0/window.sqlite" 9359 "$run/chunk-00000.json"` in the original phase campaign. The input receipt is the 44-update prefix, checked against 9310. Pipe the result to `stack_step_cost.py --check "$REF"` locally. It checks the old aggregate before comparing fixed, intermittent and varying launch counts. Signed covariance fractions describe variation. Avoid adding across overlapping groupings.

For the full schedule, pass `python3 -B -S scripts/openbind/profiling/stack_shape_budget.py --emit` output to `PYTHONPATH=candidate/src python3 -B -S -` inside campaign 9368. Feed the anonymous receipt and moments to the same local script without arguments. It revalidates the 1,600 logged input heights in 9310, the stored 9368 aggregate and the five-window fit. Timing the largest height on every step is optimistic about exposed cost. The coefficient range reflects five observed shapes only.

### Check the four delivery checkpoints

Use the campaign for 9360/9361 as `FIRST` and the reversed campaign for 9411/9412 as `SECOND`. Use their private basenames. The control remains clean-1 in both.

```bash
bash scripts/openbind/profiling/zip_receive_quality.sh dry "$FIRST" "$SECOND" "$WORKER"
```

Run `check` then `submit` on one idle host. The 60-minute panel requests one H100. Check the job ID, completed state, runner digest, config and verified marker. In the evaluation directory, reproduce the aggregate with `PYTHONPATH="../$SECOND/candidate/src" python3 -B -S zip_receive_quality.py export | cmp result.json -`. Expect 20 verified evaluations, four targets and five shared seeds for each of four checkpoints. The two deltas both subtract synchronous from background delivery. These repeats share a training seed.

### Recheck retained memory at gradient reductions

Use the 44-update phase probe after the 32-slot smoke passes. The memory checks synchronize portions of the calculation. Exclude these jobs from performance comparisons.

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-phases --slot-window \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Use `--check` and verify whole-node availability before `--submit`. One full node, 25-minute limit. The original kernels run throughout. From the completed private campaign use `PYTHONPATH=candidate/src python3 -B -S - "$JOB"` with the suite's `phase_energy.py` on stdin. Check Slurm exit code, verified prefix and the reference 9310 draws, dispatch and chunk shapes. Inspect `slot_memory` for all eight ranks. Require 11,264 exact output, shadow and LSE comparisons, 1,056 gradient reductions, 8 GiB headroom, no retries, no OOMs and valid RNG on every observed call. Free bytes bracket host calls, including the 368,293,788-element FP32 gradient. A smaller transient margin remains possible. No check establishes equal input bytes or the safety of skipping a kernel.

### Estimate and verify the 60-slot attention cache

Reproduce the [cost projection](../../../docs/research/profiling/hopper-20261225/tpf-slot-cost.md) with `python3 -BS -m scripts.openbind.profiling.tpf_slot_cost`. A 60-slot cache has only 1.18 GiB projected margin above the 8 GiB free GPU memory guard. The 60-slot diagnostics preserve the original forward and recompute kernels. Each uses a temporary checkout of the reference revision and changes the observer from the last 16 blocks to the last 30. The 32-slot campaign and its pins stay unchanged.

```bash
python3 -BS -m scripts.openbind.profiling.tpf_slot60 inputs "$WORKER"
python3 -BS -m scripts.openbind.profiling.tpf_slot60 window "$WORKER"
```

Both commands rehearse locally. Use `--check` before `--submit` on an idle eight-GPU worker. Start with `inputs` only, five updates and up to 15 minutes. The private host copies are diagnostic, up to 25.71 GiB per rank plus one operand of scratch. Check the shared 32 GiB host guard as well as the GPU guard. After successful completion, from the campaign directory run `PYTHONPATH=candidate/src python3 -BS - proof "$JOB"` with the local `tpf_slot60.py` on stdin. Pipe the numeric output to `python3 -BS -m scripts.openbind.profiling.tpf_slot60 collect "$JOB"` in the local checkout. Require 40 matched draws, 12,000 exact packed operands, 2,400 exact output sets including log-sum-exp and shadow, unchanged RNG, and zero allocator retries and OOMs.

Only after those checks pass proceed to `window` (44 updates, up to 25 minutes, no diagnostic host copies). Use the same `phase_energy.py` verification as for 32 slots. Check for 21,120 sets, 1,056 reductions and the same GPU margin on all eight ranks. Neither probe demonstrates valid gradient substitution or end-to-end speedup.

### Compare restored attention with live gradients

After the 60-slot input and 44-update memory checks, rehearse `python3 -BS -m scripts.openbind.profiling.tpf_slot_restore "$WORKER"`. Check the placement and replay with `--check` before `--submit`. Use a single idle worker, eight H100s and a 15-minute limit. This command only stages a five-update diagnostic. The private launcher reuses the wheel guards under a separate module name to avoid triggering the joint kernel build.

For every selected recomputation, compare all five packed inputs before copying saved output, log-sum-exp and shadow into the wheel's buffers. Independently run the wheel into fresh buffers and compare bytes. Both backward paths receive the same upstream gradient. Require exact agreement on delta, dQ, dK, dV and dBias. Check pointer and version bindings to the matching recomputation and release all slots. The trial also runs the original forward and backward for verification. Exclude this job from timing.

On a successful exit, stream the output of `python3 -BS -m scripts.openbind.profiling.tpf_slot_restore --emit` into `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the private campaign directory. Pipe the numeric receipts to `python3 -BS -m scripts.openbind.profiling.tpf_slot_restore --collect "$JOB"` locally. Require all 40 draws, 12,000 packed inputs, 2,400 restorations, 2,400 delta matches, 9,600 gradient tensors, all RNG checks, ≥8 GiB free device and ≥32 GiB free shared host memory. The gradients are local to the attention operation. A timing candidate still needs a bounded run without the verification kernels, matched replay and checkpoint checks.

### Verify the HBM-only replay window

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_slot_skip "$WORKER"`. This version binds the 60 attention sites once, keeps the packed operands in their original path, and restores three buffers per selected checkpoint call. It has no reference kernel, input snapshots or per-call host transfers. It checks thread and stream ownership, slot versions and layout, the order of replayed blocks, and allocator counters. The CUDA autograd worker may be distinct from the training thread.

Require the 9663, 9665 and 9668 proofs before using `--check` and then `--submit`. Use one idle eight-H100 worker for 44 updates with a 25-minute cap. After a successful exit, stream the local module's `--emit` output into `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the campaign. Validate the anonymous output with `python3 -BS -m scripts.openbind.profiling.tpf_slot_skip --validate "$JOB"` locally. Expect 21,120 restorations, 63,360 copies, 52,800 native calls and 1,056 reductions with at least 8 GiB sampled free. Check the trigger counts and peak memory before any clean paired benchmark. The 24 timed updates retain phase instrumentation.

### Check shared storage before timing

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_replay_share "$WORKER"`. On one idle H100, use `--submit` for the ten-minute capped replay of capture 8138. Check the manifest digest and contents first. In the private probe directory feed the module's `--emit` output to `PYTHONPATH=. python3 -BS - "results-$JOB"`. Pass that output to the local module with `--validate "$JOB"`. Require exact output and gradient matches, no retained bytes, at least 20 wins among 24 pairs, and at least 10 ms projected saving over 60 calls. The captured shape measures the incremental cost of the copies.

After this screen and the verified copied window, rehearse `python3 -BS -m scripts.openbind.profiling.tpf_slot_restore --share "$WORKER"`. Use `--check` and then `--submit` separately on an idle eight-H100 worker. The five-update verification has a 15-minute limit. Keep `--share` on both the `--emit` and `--collect "$JOB"` steps from the reference check above. Require 7,200 storage changes, 7,200 comparisons after backward to detect writes, zero copies, 9,600 matching live gradients and the same memory and replay guards. Exclude the verification work from timing.

### Decide whether to time attention reuse

For each of 9333, 9349 and 9672, send `python3 -BS -m scripts.openbind.profiling.tpf_slot_arrival --emit` into `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in its private campaign. Use `python3 -BS -m scripts.openbind.profiling.tpf_slot_arrival --validate "$JOB"` locally. Save only its verified relative times as `tpf-slot-arrival-$JOB.json`. Generate `tpf-slot-arrival.md` with `--report`. The estimate recomputes the slowest rank at each step. GPU assignment, input delivery, and other phases can also change between runs.

For the shared-storage variant, require the accepted 9674 and 9675 receipts. Run the same 44-update check as for 9672 with `tpf_slot_share_timing` instead of `tpf_slot_skip`. Require 63,360 rebindings and zero copies. Save the verified result as `tpf-slot-60-share.json`. For its relative clocks use `tpf_slot_share_screen --emit "$JOB"` and `--validate "$JOB"` in the same pipeline as above. Use `--report "$JOB"` to compare to the original two controls and 9672 separately. The same 100 ms timing threshold applies.

After verifying 9672, reproduce the decision with `python3 -BS -m scripts.openbind.profiling.tpf_slot_decision`. Use updates 221–244 from 9333 and 9349. Require ≥100 ms saved in Pairformer plus backward against both, faster backward, shorter time outside input waits and gradient synchronization, ≥8 GiB free, and zero retries or OOMs. The comparison with 9665 includes its extra reference calls. Exclude it from the decision.

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_slot_pair_prepare "$WORKER"` locally. Only after passing the decision, run the same command with `--check` and then `--submit` on the same idle worker. Two 200-update runs use eight H100s, one hour each, with a success dependency. Both use the stock optimizer, compiled stack and background delivery. Only the restore trial installs hooks. The generated launcher and reader verify the two historical diagnostics and source manifests.

From the verified pair root use `PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.tpf_slot_pair "$ORIGINAL" "$RESTORE"`. Require 1,600 matched draws, 51,200 compiled calls per arm, eight replay states, all 96,000 restores and 288,000 copies. The public dispatch counter includes skipped kernel calls. Only the rank receipts count restores. Compare block timings with `paired_blocks.py` and check both checkpoint endpoints before considering adoption.

The copied variant failed its timing screen. For the separate shared-storage comparison, verify `tpf_slot_share_screen --report 9677` and rehearse `python3 -BS -m scripts.openbind.profiling.tpf_slot_share_pair "$WORKER"`. Follow the same check, submission and staged reader steps. Require the 9675 and 9677 receipts, 96,000 restores, exactly 288,000 storage rebindings and zero copies. The idle worker may differ from the diagnostic. Keep the same worker for both timing arms.

For the shared-storage checkpoint comparison, build `python3 -BS -m scripts.openbind.profiling.tpf_slot_share_quality "$EMPTY" "$CAMPAIGN" "$TIMING"` from the full staged reader JSON. Pass only the private campaign basename. In the new directory use `bash scripts/openbind/profiling/tpf_slot_quality.sh check "$CAMPAIGN" "$WORKER"`, then `submit` for the verified five-seed panel on one H100 within 39 minutes. Use `read "$CAMPAIGN" "$EVAL_DIR" "$JOB"` to recheck the original evaluation and get the anonymous comparison.

### Check the 48 trunk attention bias normalizations

Rehearse `python3 -BS -m scripts.openbind.profiling.bias_norm_prepare "$WORKER"` locally. Use `--submit` for a ten-minute cap on one idle H100. In the private probe directory verify the printed digest and all files listed by `hopper.sha256`. Feed the module's `--emit` output to `PYTHONPATH=. python3 -BS - "results-$JOB"`, then validate locally with `--validate "$JOB"`. Keep the original 20 paired measurements and numerical differences. Capture 8181 is a proxy at the same shape. Require the 100 ms paired projection and relative L2 thresholds for the output and three gradients.

After both checks pass, rehearse `python3 -BS -m scripts.openbind.profiling.bias_norm_prefix "$WORKER"`. Use `--check` and `--submit` separately for a five-update, 15-minute check on eight H100s. Pipe `--emit` into `PYTHONPATH=candidate/src python3 -BS - "$JOB"` at the private repeat root, then use `--collect "$JOB"` locally. Require 40 draws, 1,280 compiled calls, 6,240 original gradient checks, 6,912 output comparisons and 1,920 backward comparisons per gradient. Preserve any failed tolerances. The detached graphs add memory and synchronization, so exclude these times.

The first live comparison, 9690, failed the input and bias gradient limits. Keep those limits unchanged. For the second candidate follow the same two stages using `bias_norm_mixed` and `bias_norm_mixed_prefix`. The first stage uses the same capture and sample order. Verify the 9694 manifest and paired projection before the live check. In both stages the candidate computes the forward result with direct BF16 storage and generates fresh FP32 statistics during backward. The CPU fixture uses a stand-in for the CUDA forward.

When the local and live checks pass, rehearse `python3 -BS -m scripts.openbind.profiling.bias_norm_pair_prepare "$WORKER"`. Run `--check` before `--submit` on an idle eight-H100 node. The staged reader rechecks the plan and eight ledgers from 9696. Allow 60 minutes for each of two dependent arms. The second uses mixed storage with native gradients. Both arms use the original optimizer, background delivery and depth 8. At the private campaign root use

```bash
PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.bias_norm_pair "$FIRST" "$SECOND"
```

Keep full precision and check 2,296 recycles, 263,808 calls through the intended route, 76,800 backwards and zero calls through the other route in each arm. Use the current `paired_blocks.py` on standard input to check all twelve timing blocks in the same order. The GPU comparison excludes the detached shadow checks.

Build the five-seed evaluation with `python3 -BS -m scripts.openbind.profiling.bias_norm_pair_quality "$EMPTY" "$CAMPAIGN" "$TIMING"`. Use the campaign basename. From that tree run `bash scripts/openbind/profiling/bias_norm_quality.sh check "$CAMPAIGN" "$WORKER"`, then `submit` and `read "$CAMPAIGN" "$EVAL_DIR" "$JOB"`. Use the paired scores for mixed minus stock, including each individual seed.

For an offline estimate of possible rank balancing, run `python3 -BS -m scripts.openbind.profiling.stack_rank_balance`. This consumes the existing 9333, 9349, 9672 and 9677 clocks and does not issue work. The heights determine roles. The timing estimates assume each donor has sufficient divisible work.

To inspect the final backward work, use the verified 9359 rank-zero SQLite export in the original campaign. Set `REF` to `stack-compile-768-kernels.json`. Pipe `python3 -BS -m scripts.openbind.profiling.stack_backward_tail --emit "$REF"` to `python3 -BS - "$attempt/rank-0/window.sqlite" 9359` there. Use the reader's `--check "$REF"` locally on the streamed aggregates, then `--report "$REF"` on that validated JSON. The first and last 250, 500 and 1,000 ms windows measure time from the start and end of GPU activities issued in backward. The six windows overlap. Use the separate phase clocks to assess whether a helper GPU could return work in time.

For kernels previously labeled other, keep the checked `stack-compile-768-backward-tail.json` beside `REF` and repeat the same sequence with `stack_backward_symbols`. It verifies the archived durations and summarizes anonymous symbols and launch dimensions. Check the complete sweep of 4,785 launches and their exclusive contribution in the last 250 ms. Use a separate source or local trace match before relying on operation hints.

For the two attention widths, feed `stack_attention_width.py` to `python3 -BS - "$attempt/rank-0/window.sqlite"` on the same 9359 export. The four counts cover the whole capture, including boundary updates. Independently use `python3 -BS -m scripts.openbind.profiling.stack_attention_width --wheel "$EXT"` locally, where `EXT` is the pinned H100 wheel's `turbopairformer/_ext` directory. Both checks use the same four symbol digests. Run `--report` to compute durations only from the five interior updates and verify the separate 9571 width counts. The additional attention time was already included under other kernels.

### Check how a shorter post-rollout interval would affect gradient synchronization

Feed `python3 -BS -m scripts.openbind.profiling.stack_post_clock --emit` to `PYTHONPATH=candidate/src python3 -BS -` in the archived 9575 campaign. Pipe its anonymous result into the local `stack_post_clock --check` module. Retain only per-step differences from the last rank and post-rollout event durations. The checks bind the 192 rank windows to the published clock summary. Use `--report` on that JSON to recompute both timing estimates, allowing the slowest rank to change. These offsets must never be added to the earlier overlap estimate.

### Check the triangle multiplication projections

Generate the immutable trace reader using `python3 -BS -m scripts.openbind.profiling.stack_trimul --emit` and pipe it to `python3 -BS - "$attempt/rank-0/window.sqlite" 9359` on the same export. Check the output locally with `python3 -BS -m scripts.openbind.profiling.stack_trimul --check`. Use the unrounded `stack-trimul-768-trace.json`. The four launch counts use the complete trace, while the timings use the five interior updates. Verify that 5,520 calls reconcile to all four phase totals.

Set `TPF_PACKAGE` to the pinned local turbopairformer package directory. Run `python3 -BS -m scripts.openbind.profiling.stack_trimul_sass --wheel "$TPF_PACKAGE" --cuobjdump "$TOOL"` with cuobjdump 12.8.55. Compare to `stack-trimul-768-sass.json`. Generate the schedule projection with `python3 -BS -m scripts.openbind.profiling.stack_trimul --report`. The local byte count describes the machine instructions in the width-128 path. It does not measure HBM traffic.

For a synthetic test, run `python3 -BS -m scripts.openbind.profiling.tpf_trimul_probe "$WORKER"`. Check the manifest and repeat with `--submit` on an idle worker. Use one H100 for at most 20 minutes. The two scratch builds share the same compiler and SM90a target. Hold input projection, contraction and backward fixed. Verify both orientations with exact outputs, saved state and 11 gradients. Compare the installed wheel, unmodified rebuild and fixed-width rebuild across all six orders four times after warmup.

After successful completion, pipe the local `tpf_trimul_probe --emit` reader to `PYTHONPATH=. python3 -BS - "results-$JOB"` in the campaign directory and the returned JSON to the local `tpf_trimul_probe --validate "$JOB"`. Check the two baseline comparisons separately. The standalone calls, complete forward and full forward plus backward overlap. Never sum their savings.

To test normalization sharing, use the same procedure with `tpf_trimul_joint_probe`. Reproduce the 9707 manifest first. The second launcher adds one private input build, with one 512-thread block per SM and 228,352 dynamic shared bytes. The five arms are wheel, stock rebuild, input only, output only and both. All arms share the installed matrix contraction and backward. Check saved and unsaved outputs for both orientations and all training gradients before timing. The measured 40 rounds balance position and orientation. The input timing is a diagnostic. For the training estimate use the full forward and full forward-plus-backward measurements, without adding any of the separate input or output results.

### Rebuild the two triangle projections

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_tri_build_probe "$WORKER"` using the complete 9708 result. The launcher verifies that result and reproduces the original measurement manifest. Repeat with `--submit` on an idle host for one H100 and a 20-minute cap. Build each extension twice in owner-only scratch with the original compiler arguments. Require exact machine counts and matching CUDA instructions across all eleven executable sections in each replica. Host library hashes are separate diagnostics.

After a successful allocation, pipe the local `tpf_tri_build_probe --emit` into `PYTHONPATH=. python3 -BS - "results-$JOB"` at the campaign root and pass its output to the local `tpf_tri_build_probe --validate "$JOB"`. Save only the validated JSON. A later live job must rebuild in fresh scratch and match the independent instruction hashes before importing either module. Never transfer worker libraries or compile on a training rank.

### Measure the attention build interval

Pipe `python3 -BS -m scripts.openbind.profiling.stack_build_clock --emit`
into `python3 -BS -` at the private profiling root containing the repeat
directories. Pass its output to local `stack_build_clock --check`. Save the
verified JSON under `stack-build-clock.json` in the Hopper results and run
`stack_build_clock --report` with that JSON on stdin. This read-only check
uses five controls without a build and the two arms of 9573/9574.

The second UTC marker precedes the prebuild when present. Use Slurm step
zero to separate it from startup within the training ranks. A start in the
same second measures zero at this resolution. Removing the build interval
is an estimate of a warm start. The measured training step already includes
rank-local checks and imports.

### Replay the final PairFormer pass on synthetic inputs

Rehearse `python3 -BS -m scripts.openbind.profiling.pair_graph_probe "$WORKER"`. The launcher checks the 9219 grouping result, stock code and the imports in a private tarball. Use `--submit` on an idle worker for one H100, at most 15 minutes, with a 60 GiB allocator limit. Only the synthetic gradient-enabled pass is included.

The two graphs cover forward and backward separately. Use one non-reentrant checkpoint per block. Generate masks with stock dropout in forward order before each launch. Reuse the masks in reverse block order during recomputation. Check inputs, RNG, bitwise outputs, two input gradients and 2,736 parameter gradients on each of four draws. Compare the maximum relative L2 errors with repeated stock on the same draws. Any larger maximum holds the candidate. Use two warmup pairs and sixteen measured pairs. Charge all boundary copies, staging and one two-hundredth of graph setup per use. Require ≥100 ms net median savings with a positive median in each order before testing on eight ranks.

After clean completion, pipe `pair_graph_probe --emit` into `PYTHONPATH=. python3 -BS - "results-$JOB"` in the campaign. Pass the result to local `pair_graph_probe --validate "$JOB"`. Treat the output as a synthetic feasibility screen. It does not exercise an optimizer, real weight changes, distributed work or overlapping streams.

### Check concurrent attention imports on one node

Run `python3 -BS -m scripts.openbind.profiling.tpf_parallel_restore_probe "$WORKER"`
locally. Confirm an idle placement with no conflicting pending work before
adding `--submit`. The allocation is one node with eight H100s, 64 CPUs,
256 GiB and 20 minutes. It creates one private build and checks a single
shared local copy. No checkpoint, training input or imported cache is needed.
Three pairs alternate which arm runs first. Each arm starts eight fresh
processes, one per GPU. Both initialize Torch and CUDA, only one loads the
two extensions. Require eight distinct devices and overlapping imports.

After completion, check Slurm placement, wall limit and exit status.
Run the module with `--emit` locally. Pipe it into
`PYTHONPATH=. python3 -BS - "results-$JOB"` in the campaign. Pipe the result
through local `tpf_parallel_restore_probe --validate "$JOB"`. Save the JSON
as `tpf-parallel-restore.json` and read it with the same module's
`--report "$JOB"`. Check all three estimates against the historical margin.
Cross-job cache creation, trust and delivery costs remain unmeasured.

### Estimate the cost of switching after private compilation

Use the archived 9812/9811 and 9836/9837 allocation, rank timing and
power receipts. No cluster access is needed.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_tpf_build_overlap
python3 -BS -m scripts.openbind.profiling.tpf_build_overlap
```

The projection uses the same switch update on all eight ranks. It charges
the build time remaining at that boundary and reselects the slowest rank
for the rest of the job. Neither historical run switched kernels during
training. Treat the resulting overhead budget as a screen for further work.

### Time four private builds and their replicas in parallel

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_parallel_build_probe "$WORKER"`.
After confirming the worker is idle and there is no pending submission, use
`--submit "$WORKER"` once. One H100, eight CPUs, 64 GiB and ten minutes cover
the complete job. Each compiler has a 240-second timeout. The two independent
copies of each source have separate working directories. Both frozen builders
inspect the resulting kernels. All files stay in private job scratch.

Verify successful accounting, placement, source manifest and completion marker.
Pipe `--emit` through `PYTHONPATH=. python3 -BS - "results-$JOB"` in the
campaign, then pass that JSON into the local `--validate "$JOB"` command.
Require a common interval across the eight compiler processes and agreement
with the CUDA instruction hashes from 9556 and 9711. Repeat the read before
publishing. The timer includes Torch import, device setup, compilation,
inspection and a new interpreter for import. It excludes shell staging and builder interpreter
startup. Training startup overlap is a separate hypothesis.

For the historical step estimates use `python3 -BS -m scripts.openbind.profiling.tpf_parallel_setup --emit 42`
and repeat with `43`. Send each to `python3 -BS -` in the private profiling
directory. The collector uses the original sensor timestamps. Concatenate
the two lists in seed order and pipe the combined JSON list through the
local reader with `--check`. Compare to `tpf-parallel-setup.json`.
The parallel build probe accepts `--report "$JOB"` and the verified build
JSON on stdin to regenerate both the build and setup tables.

For the CPU placement follow-up, substitute `tpf_parallel_cores_probe`
and use the same worker as 10008. The task requests 16 logical CPUs on
one worker. Keep the ten-minute cap and one H100. The probe checks
that the Slurm task sees 16 CPUs, chooses eight distinct package/core
pairs and verifies every child process's singleton mask. It fails if
the topology is unsuitable. Both local validation and the reader check
the four-source build and all eight affinity checks. Compare wall time
and CPU seconds separately against [10008](../../../docs/research/profiling/hopper-20261225/tpf-parallel-build.md).

For the verification overlap test use `tpf_parallel_pipeline_probe`
with the same options, CPU and GPU limits, and worker as 10009. The
verifier waits for each input projection, output projection, attention
forward and attention backward file in order. Keep both builds for each.
The report uses the last compiler exit as its time boundary and measures
each of the eight inspections. Child CPU time includes inspection tools.
Compare the total to [10009](../../../docs/research/profiling/hopper-20261225/tpf-parallel-cores.md).
The cold training estimates still assume either no overlap or 94.03 s
of overlap with setup. This probe measures only the builder.

### Check multiplication startup on eight H100s

Use `python3 -BS -m scripts.openbind.profiling.tpf_tri_restore_probe "$WORKER"`
to rehearse. After checking for an idle worker and existing submissions,
add `--submit` for a single eight-H100 job. It has a 20-minute limit
and uses private local scratch. No training inputs or external binaries
are staged. The script checks a fresh build against the GPU instruction
digests from 9711, then verifies the exact files before each import.

After a successful exit, check the placement and allocation. Run
`tpf_tri_restore_probe --emit` locally, pipe to
`PYTHONPATH=. python3 -BS - "results-$JOB"` in the campaign and pass its
output into the local module with `--validate "$JOB"`. Save the numeric
receipt as `tpf-tri-restore.json`. Read it with `--report "$JOB"` after
rechecking the allocation records for 9714/9715 and 9729/9730. Compare
all three paired startup costs with the smaller of the two 200-update
margins. This measures in-job staging, verification and import only.

### Measure transfer and execute the restored projections

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_tri_handoff_probe "$WORKER"`.
Check the queue and existing submissions. Use `--submit "$WORKER"` on one
idle eight-H100 node for up to 20 minutes. The results directory must be
private and support anonymous temporary files. The probe checks that
before the build. Four pairs counterbalance both orders with fresh CUDA
caches and a new readback for each load arm. Every worker validates the
local copy against the build. A final wave separately executes the last
copy on all eight GPUs with synthetic inputs. It checks the forward and
saved state in both modes and the gradients in training mode.

Check placement, job state, limit and exit code. Pipe the local module's
`--emit` into `PYTHONPATH=. python3 -BS - "results-$JOB"` inside the campaign.
Run its output through the local module's `--validate "$JOB"` and save
as `tpf-tri-handoff.json`. Pipe that file into `--report "$JOB"`. Recheck
both historical allocation pairs above. Compare the largest charge including
the write with both time margins. Same-job readback may use the page cache.
The job accepts no existing binaries and retains no compiled artifacts.

### Check attention restart costs in private scratch

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_build_restore_probe "$WORKER"`. Use `--submit` only on an idle worker. The 20-minute limit covers one H100, one cold build of both kernels with two copies each and five fresh interpreters. The parent checks the CUDA instructions, pins the new bytes and copies them to a new local directory each time. All libraries stay on this worker for this job only. No training inputs are used.

After the allocation completes, pipe local `tpf_build_restore_probe --emit` into `PYTHONPATH=. python3 -BS - "results-$JOB"` in the campaign and send its JSON through local `tpf_build_restore_probe --validate "$JOB"`. Save the JSON in `tpf-build-restore.json`. Read it with `python3 -BS -m scripts.openbind.profiling.tpf_build_restore_probe --report "$JOB" < tpf-build-restore.json` to compare staging and the extra hash check to the 20-second budget from 9573/9574.

Parent verification of the cold build happens once. The separate fresh-process time includes initialization, local validation, verified loading and shutdown. Training ranks already pay for initialization and loading. A single local copy does not measure shared storage, simultaneous imports or reuse across jobs.

### Compare the projections on live calls

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_tri_prefix "$WORKER"`. This uses a private copy of the five-update compiled smoke, replacing only the two build and route adapters and their manifest. Run with `--check` before `--submit` on one idle eight-H100 host. The 20-minute allocation includes a 720-second prebuild limit. Only the installed implementation supplies training outputs.

After completion pipe local `tpf_tri_prefix --emit` to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the campaign and its JSON to local `tpf_tri_prefix --collect "$JOB"`. Require all 40 matched draws, 1,280 compiled calls, 6,240 ordinary gradient checks and both independent instruction hashes. Verify the output, 21 saved tensors, 12 inputs and RNG on each of 14,976 width-128 forwards. The 4,160 backward calls confirm stock coverage. Width 64 stays installed for 2,304 forwards and 640 backwards. The instrumented run cannot measure speed.

### Check attention and multiplication together

Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_dual_prefix "$WORKER"`.
Run `--check` then `--submit` on one idle eight-H100 host. The 20-minute
limit includes both private builds under a shared 720-second alarm. Each rank
verifies both sets of files against the staged instruction hashes. During
updates 201–205, the installed operations supply every training result. Each
candidate runs separately against the corresponding operands.

Pipe local `tpf_dual_prefix --emit` into
`PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the private campaign and
send the output to local `tpf_dual_prefix --collect "$JOB"`. Save the verified
output as `tpf-dual-live-768.json`. Require 40 matched draws, 1,280 compiled
calls, 6,240 ordinary gradient checks and identical recycle counts in both
receipts. Check 14,976 attention forwards and 4,160 backwards alongside
14,976 multiplication forwards. The multiplication backward stays installed.
Include every narrow fallback. This run contains duplicate work and
synchronization, so exclude it from throughput comparisons.

### Compare both changes against installed TurboPairFormer

After the combined replay passes, rehearse
`python3 -BS -m scripts.openbind.profiling.tpf_dual_pair "$WORKER"`.
Run `--check` before `--submit`. The trial builds both private pairs and
times their use together on one idle eight-H100 host. The installed control
uses the same host and receiver, without a prebuild or any custom operator
hooks. The queue runs the trial first and requires success before it starts
the control. Each arm has a 60-minute limit.

Keep **control first in the reports**. In the completed campaign use
`PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_joint_pair "$ORIGINAL" "$TILES"`.
Pipe the result into local `tpf_dual_pair --validate "$ORIGINAL" "$TILES"`
and save `tpf-dual-768-pair.json`. Use the same order for the paired blocks.
Require identical draws, heights, rates, replay states and delivery counts,
plus 571,584 eligible forwards for each change, 166,400 replacement
attention backwards and 166,400 installed multiplication backwards.

Pipe local `tpf_dual_clock --emit "$CAMPAIGN" "$ORIGINAL" "$TILES"` to
`python3 -BS -` in the remote profiling directory. With the same three
arguments, run `--check` then `--report` on the collected JSON. Report
the full allocation cost, the measured build duration and the steady
throughput separately. Subtracting the build gives an estimate only.

For 9812 → 9811, pipe local `tpf_dual_power --emit` into
`PYTHONPATH=candidate/src python3 -BS -` in the verified timing campaign.
Run local `tpf_dual_power --check` and `--report` on its numeric output.
The reader checks the draw order, elapsed time and device counters for all
2,880 timed rank updates. The report groups them by recycle count and tests
whether dropping any two adjacent blocks changes the direction of the gain.

For the checkpoint comparison, pass an empty directory, the timing campaign
name and the full timing JSON to `tpf_dual_quality`. Within that directory
use `bash scripts/openbind/profiling/tpf_dual_quality.sh` with
`dry|check|submit CAMPAIGN WORKER` or `read CAMPAIGN zip-eval-XXXXXXXX JOB`.
Keep the control and trial paired for all five evaluation seeds.

### Repeat both changes on the second training seed

This comparison uses the seed-43 parent 9662 and input audits 9634/9635.
The launcher first recreates the 9812/9811 plan and verifies the 9799
replay. Only the trial builds the extensions. The installed control runs
first and has no custom hooks. Keep receiver depth 8, 768 tokens, the
standard optimizer and 200 updates per arm.

Rehearse with `python3 -BS -m scripts.openbind.profiling.tpf_dual_seed dry "$WORKER"`.
Use `check` to verify the parent and placement. Use `submit` once on the
same idle eight-H100 worker. The jobs have one hour each. The second depends
on successful verification of the first. After both jobs succeed, run
`PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_dual_seed_pair "$ORIGINAL" "$TILES"`
inside the timing campaign. Validate the unrounded export locally with
`tpf_dual_seed.validate(record, original, tiles)`. Confirm 820,614 timed
tokens, 1,600 matched draws and heights, eight replay checks and 51,200
compiled calls per arm. The trial must show 596,544 eligible forwards and
166,400 wide backwards for each operation. Multiplication uses the installed
backward. Job 9310 supplies dispatch and learning rates. The seed-43 control
supplies timing and sample identity.

For the recorded pair use `tpf-dual-seed43-768` as the file prefix.
Save the validated export as `-pair.json`. Run the `paired_blocks --emit-reader`
script in the campaign with both job numbers in submission order, verify
against the pair and save `-pair-blocks.json`. Refresh `scorecard_allocations`
before rendering the scorecard. Use the preceding dual clock and power
commands with `--seed43` on every invocation. The first power export requires
`--seed43 --candidate-digest` to reconcile all rank intervals, blocks and
counters before binding the result as `MATRIX43`. Retain that digest for
all subsequent checks. Run `stack_clip_check dual43` with `--emit`,
`--check` and `--report` to compare clipping on corresponding draws.

Stage `tpf_dual_seed_quality "$EMPTY" "$CAMPAIGN" "$TIMING"` with the
unrounded pair. In that directory use
`bash scripts/openbind/profiling/tpf_dual_seed_quality.sh` with
`dry|check|submit CAMPAIGN WORKER` and `read CAMPAIGN EVAL_DIR JOB`.
Keep both endpoints, all ten evaluations and the verified timing export
together. Report cold allocation and steady throughput separately. Seed
and job order changed together.

### Check when differences start on training seed 43

Reuse the saved 768-token campaigns for 9729/9730, 9783/9784 and 9836/9837.
No new allocation is needed. Pipe local
`python3 -BS -m scripts.openbind.profiling.stack_seed_drift --emit`
to `python3 -BS -` in the remote profiling directory. The script runs the
three original readers separately, verifies their timing and clipping
records, and checks ordered draws, valid tokens, learning rates, runner
configuration and endpoint replay across all six jobs.

Pass the numeric output to the same local module with `--check` and compare
the result byte for byte with `stack-seed43-drift.json`. Use `--report` on
that file to reproduce `stack-seed43-drift.md`. Each row summarizes the
eight matched ranks at one update. The 0.0001 threshold describes the first
observed gap and does not determine quality acceptance.

### Time the two triangle projections together

Use only after the 9712 proof passes. Rehearse `python3 -BS -m scripts.openbind.profiling.tpf_tri_pair "$WORKER"`. Run `--check` before `--submit` at the same idle placement. Both 60-minute arms on eight H100s include the same private build and validation. Control uses installed projections. The trial replaces both width-128 projections. Both arms retain the installed width-64 paths and stock backward. Shadow comparisons are off.

In the completed campaign run `PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_joint_pair "$FIRST" "$SECOND"`. Pipe the result into the local `tpf_tri_pair --validate "$FIRST" "$SECOND"`. Require 571,584 wide forwards and 166,400 stock wide backwards in each arm, and substitution on the trial alone. Use the staged reader with `paired_blocks.py` to check all twelve blocks. Include full allocation and build time when estimating short-run gains.

For jobs 9714 and 9715, update the scorecard allocation table first. Pipe
`python3 -BS -m scripts.openbind.profiling.tpf_tri_clock --emit` through
`python3 -BS -` at the remote profiling root. Run `tpf_tri_clock --check`
locally on its output and save the result as `tpf-tri-768-clock.json`. Pass that
to `tpf_tri_clock --report`. Reconcile both rank steps against their verified
200-update summaries. Report the observed allocation change separately from
the estimated break-even for a cold or prebuilt trial.

Stage the panel locally with `python3 -BS -m scripts.openbind.profiling.tpf_tri_quality "$EMPTY" "$CAMPAIGN" "$TIMING"` using the campaign basename and unrounded validated timing JSON. From that directory use `bash scripts/openbind/profiling/tpf_tri_quality.sh check "$CAMPAIGN" "$WORKER"`, then `submit` and `read "$CAMPAIGN" "$EVAL_DIR" "$JOB"`. Verify all ten endpoint scores.

### Repeat the two projections on the second training seed

The launcher starts from a fresh 9714/9715 snapshot and preserves the original
optimizer and private builds. Parent 9662 and audits 9634/9635 supply seed 43.
The original dispatch and learning rates come from 9310. The first update
has three recycles on this seed. The independent input audit fixes the
expected heights on all eight ranks.

Run `python3 -BS -m scripts.openbind.profiling.tpf_tri_seed dry "$WORKER"`
locally. Use `check` to revalidate the parent and idle worker, then `submit`
once. Both jobs use the same eight GPUs for up to 60 minutes each. The
second depends on success of the first. Require verified exits for both.
Inside the completed campaign use
`PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_tri_seed_pair "$FIRST" "$SECOND"`.
Verify the numeric export locally using
`tpf_tri_seed.validate(record, first, second)` and the two assigned job
numbers. Keep the unrounded result as `tpf-tri-seed43-768-pair.json`.
Check that the trial substituted exactly 596,544 wide forwards. Both jobs
must show 166,400 stock wide backwards, all 820,614 timed valid tokens,
1,600 matched draws and eight replay records.

Recompute the 12 adjacent blocks with the staged reader and
`paired_blocks.py`. Save the result as `tpf-tri-seed43-768-pair-blocks.json`.
Refresh the scorecard’s allocation lengths. Compare the two timing effects
against their respective controls. The seeds use different draws.

For 9729 and 9730, repeat the allocation check above with `--seed43` on
each invocation of `tpf_tri_clock` (`--emit`, `--check` and `--report`).
Save the results as `tpf-tri-seed43-768-clock.json` and the matching Markdown
report. Run the [clipping check](#check-clipping-overlap-on-the-later-768-token-pairs)
with `stack_clip_check seed43`. Compare the paired effects on each schedule
separately. The six earlier controls only match the first schedule.

After verifying timing and allocation, set `TIMING` to the absolute path
of the validated JSON. Stage the panel in a fresh empty directory.

```bash
python3 -BS -m scripts.openbind.profiling.tpf_tri_seed_quality "$EMPTY" "$CAMPAIGN" "$TIMING"
cd "$EMPTY"
panel=scripts/openbind/profiling/tpf_tri_seed_quality.sh
bash "$panel" check "$CAMPAIGN" "$WORKER"
bash "$panel" submit "$CAMPAIGN" "$WORKER"
```

After the single-GPU job completes, use the returned directory and job
number in `bash "$panel" read "$CAMPAIGN" "$EVAL_DIR" "$JOB"`. Require five
matched evaluations per checkpoint before refreshing `stack_repeats`.

### Repeat the two-host decoder in reverse

Add `--decoder-first` to [the synchronous two-host decoder command](#compare-the-decoder-on-two-full-hosts). Use the same 8433 parent and 8431 audit. Both worker snapshots change their order guard only. Rehearse candidate then baseline and require the dependency to point to the candidate job. Use `--check` before `--submit`. The two 55-minute limits and full-node checks apply again. Feed `zip16_compare.py` the **baseline job first**, then the earlier decoder job. Check `decoder_first=true` and score both checkpoints before interpreting the difference from the first pair.

### Compare background delivery on two hosts

Rehearse after the 9392/9393 reference and 9372 decoder proof pass.

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --zip-wide-12 --zip16-pair \
    --zip16-receive --pairs 1 --parent-job 8433 --audit-job 8431 --node "$WORKERS"
```

Use a comma-separated pair of idle workers. Use `--check` before `--submit`. Checkpoints and the reference schedule are checked again in the private campaign before scheduling. The 55-minute control and dependent 55-minute receiver use the same cuEq implementation, graph replay, batched optimizer and wide decoder at depth 12. Only delivery changes.

After both jobs complete, feed the staged `zip16_receive.py` to `PYTHONPATH=candidate/src python3 -B -S - "$SYNC_JOB" "$RECEIVE_JOB"`. Check identical placement within the pair, 3,200 matched draws, per-rank decoder counters, handoff timing and resources on both hosts. Inspect both warmup and the final 180 updates. Compare against the single-host relative change. The two host counts use different inputs and parents.

To isolate delivery with the bounded reader, keep the same command above and append `--zip16-bounded`. The depth-12 preset still supplies the parent and schedule. Both arms use the decoder from 9392. Verify `zip16_bounded`, reference job 9392, zero receiver receipts in the control, 320 warmup and 2,880 timed deliveries across the 16 candidate ranks. Run `paired_blocks.py` on stdin in the same order. Require all 16 rank sums in each of the 12 blocks and compare the gains after dropping 15 and 30 contiguous updates. Compare both endpoints before promoting this change.

For the 9515/9516 pair run `bash scripts/openbind/profiling/zip16_quality.sh dry repeat-Vu3eMDlY "$WORKER" --zip16-bounded`. Keep the flag for `check` and `submit`. The 39-minute single-GPU job evaluates the same five seeds per endpoint. Use the staged `zip16_quality.py export --zip16-bounded` in the private evaluation directory. Confirm the two job IDs, reference, scores and paired deltas.

### Test sensitivity to slow timing blocks

Inside each verified delivery or ordered-index pair, feed `paired_blocks.py` to `PYTHONPATH=candidate/src python3 -B -S - "$CONTROL" "$TRIAL"` in role order. For the 768 pairs append the 9411 candidate source to PYTHONPATH for the separately pinned `receiver_pair.py` reader (SHA-256 starts with `5e4e0712`). Require both Slurm jobs completed. Reconcile both full means with the stored matched pair using `paired_blocks.verify(receipt, pair)`. Start from the same 180 timed updates in each arm. Recompute the longest cumulative rank for each included set of steps. Omit one or two adjacent blocks of 15 at every aligned position. Neither independent trials nor reruns with different queue histories are implied.

### Check layout copies following attention backward on 9359

Use the same verified rank-zero trace as the backward analysis. Run
`python3 -BS -m scripts.openbind.profiling.head_grad_trace --emit` locally.
Pipe it into `python3 -BS - "$attempt/rank-0/window.sqlite" 9359` in the
archive. Read twice. Use `--check` on the numeric result to reproduce
`head-grad-768-trace.json` and `--report` to reproduce the
[layout timing table](../../../docs/research/profiling/hopper-20261225/head-grad-768-trace.md).
Only count the copies following complete wide sequences on the same stream.
Keep previously measured BMM copies separate.

For the [BF16 additions](../../../docs/research/profiling/hopper-20261225/head-grad-768-accum.md),
use `head_grad_accum` with the same arguments. Check two independent
`--candidate-digest` outputs and reproduce `head-grad-768-accum.json` with
`--check`. Pass the checked JSON on standard input to `--report`. Match the
1,560 centers in the earlier neighbor table. Exclude the further additions
at different offsets. Gradient identity and summation order require a live
check before attempting a store or accumulation change.

Use the training environment and run
`python -B -m unittest scripts.openbind.profiling.test_head_grad_order`.
Require both tests to run without skips. The CPU test uses the real
triangle layer, an identity input normalization and a stand-in for the
CUDA provider. It captures individual input gradients without changing
the module graph. Reproduce the gate, V, K, Q and bias sequence on both
orientations and compare the full output, input gradient and six weight
gradients with an unobserved pass. Keep the same order in a detached GPU
replay before testing any fused backward. Remove the hooks before timing.

### Separate linear and quadratic backward costs

Run `python3 -BS -m scripts.openbind.profiling.index_backward_size` locally to
reproduce [the estimates](../../../docs/research/profiling/hopper-20261225/index-backward-size.md).
The pinned heights match all 1,600 validated 9310 chunks. Each phase run
checked the initial 44 updates against that schedule. Calibrate on five
rank-zero updates, remove them from the prediction check and use all 23
complete intervals to estimate the time to the final rank's next arrival.

### Locate repeated atom attention work

Run `python3 -BS -m scripts.openbind.profiling.backward_streams --emit` and
stream the result into the same immutable 9359 SQLite invocation as for
`head_grad_trace`. Repeat and compare the raw numeric outputs. Keep both
in temporary storage. Feed each to
`python3 -BS -m scripts.openbind.profiling.atom_attention_cost --collect`
and compare against `atom-attention-768-cost.json`. Feed the summary to
the same module with `--report` to reproduce the
[interval comparison](../../../docs/research/profiling/hopper-20261225/atom-attention-768-cost.md).
Each site uses a single stream. Verify that all 30 forward and replay
windows match and each softmax backward has seven full score-sized copies.
Keep additions and copies inside the wider interval when estimating savings.

### Locate the unassigned gaps on 9359

Use the same input and stream invocation as [the variable work check](#estimate-the-cost-of-variable-kernel-work), replacing `stack_step_cost.py` with `stack_host_waits.py` at both ends. Retain the JSON returned by `--check`. The five series entries cover 233–237. The GPU gap is split into six exclusive categories in each interval. DtoH completion during an adjacent synchronization is temporal evidence only. The profiled calls and the no-activity intervals overlap and cannot be added.

### Verify ordered indexing on the compiled 768 path

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --stack-index-check \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Rehearse, then use `--check` before `--submit` on one idle node. One 15-minute cap. Keep the original chunk, layout, gradient, finite, dispatch and input checks. Require 40 identical index tensors and RNG states across five updates on eight ranks, a nonzero ordered path and the same first-batch call count independently recorded by dispatch. Validate the aggregate with `suite.stack_index_proofs`. A verified diagnostic does not establish a speedup.

### Check batched indexing on eight ranks

After the synthetic 9720 result is verified, rehearse
`python3 -BS -m scripts.openbind.profiling.index_batch_live "$WORKER"`. Check
with `--check` and use `--submit` only with an idle node. The 15-minute
diagnostic compares the stock and candidate index tensors on the same
five draws per rank. Keep the prefix out of throughput comparisons.

From the completed campaign directory, feed the output of the local module
with `--emit` to `PYTHONPATH=candidate/src python3 -BS - "$JOB"`. Validate the
receipt with the same local module using `--validate "$JOB"` and save it
as `group-index-batch-768-live.json`. Require exact integers, original split
keys and RNG, 1,280 compiled calls, 6,240 gradient checks and nonzero fast
dispatch. Report the number of keys taking the fast path separately from
the number of ordered splits.

### Time ordered indexing with background delivery at 768

```bash
python3 -B scripts/openbind/profiling/rerun.py --stack-index-pair \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --pairs 1 --node "$WORKER"
```

Run the local rehearsal, then use `--check` before `--submit`. The two one-hour jobs run on the same idle eight-GPU host. The baseline uses the 9310 core and the indexed core must match the 9452 smoke. Both use background delivery and the original optimizer. Only the candidate counts calls to the new helper during first-batch dispatch. The complete per-call parity observer stays in the five-update smoke.

After both jobs succeed, run `PYTHONPATH=candidate/src python3 -B -S - "$CONTROL" "$INDEX"` with `stack_index_pair.py` on stdin from the private campaign. Require matching 1,600 draws and compiled heights, 51,200 compiled calls on each arm, the original learning rates, eight identical endpoint replay files, and complete sensor and delivery coverage. Compare timed throughput, all 200 updates, P95, preclip tails and loss variation.

### Align full collections at 384

```bash
python3 -B scripts/openbind/profiling/rerun.py S01 --zip-wide-12 \
    --zip-receiver-pair --zip-gc-schedule --pairs 1 --node "$WORKER"
```

This is a separate diagnostic from `--zip-gc-observe`. Keep one idle host for the control and dependent scheduled arm, 45 minutes each. Use `--check` before `--submit`. Both use background delivery and unchanged automatic GC. Both collect at 220 and twice at 400. The scheduled arm also collects after 232, 244 and every 12 updates through 388. All 16 process memory samples use the same steps. No extra rank barrier is introduced.

After both completions, feed `zip_gc_activity.py` to `PYTHONPATH=candidate/src python3 -B -S - "$CONTROL" "$SCHEDULED"` inside the campaign. The `pair` section uses the standard timed interval, including the terminal drains. Check delivery coverage, P95, clips and all-update cost alongside process RSS, anonymous memory, cgroup headroom and pressure. Missing cgroup gauges stay null. Shared counters cannot be summed across ranks. Full collection wall times can overlap on the eight processes. Exclude both jobs from the clean receiver variation panel.

### Repeat the reversed decoder quality panel

Use `bash scripts/openbind/profiling/zip16_quality.sh dry "$CAMPAIGN" "$WORKER" --decoder-first` with the reversed campaign. Retain the flag for `check` and `submit`. Job 9468 must be the decoder and 9469 the bounded control, both verified. The one-H100 cap is 39 minutes. Reproduce the export as for the original pair and verify `decoder_first` and the two job IDs. The sign remains decoder minus bounded.

After checking both exports, run `python3 -BS scripts/openbind/profiling/zip16_panel.py FIRST.json REVERSE.json` to compare the two paired changes and the two within-setting repeats. Add `--delivery zip16-bounded-receive-quality.json` to report 9545 separately and check the spread of the three synchronous controls. The order and worker placement changed together. The five seeds repeat evaluation of each fixed checkpoint.

Add `--depth zip16-bounded-depth-quality.json` to include the bounded reader pair at depths 16 (9602) and 12 (9603). The sign is depth 16 minus depth 12 even though the trial ran first. Include both options to check the repeat difference between the two depth-12 delivery checkpoints.

### Check a BF16 SiLU product on one H100

```bash
bash scripts/openbind/profiling/hopper_probe.sh dry gate-bf16 768 "$WORKER"
```

After verifying an idle host, use `submit` in place of `dry`. This isolated 30-minute probe takes no training inputs. It compares the output and both gradients for every finite BF16 first operand with unit and varying second operand and upstream gradients. Any bit mismatch on either sweep rejects the kernel and leaves the timing array empty. Check the Slurm completion, the manifest digest against the dry run and the `exact` field using `hopper_checks.py`. A completed probe can still be a negative result.

If the sweep passes, each mode uses 4 warmups and 20 alternating fresh-input pairs at shape 1 × 768 × 768 × 512. Compare forward-only, differentiable and checkpointed CUDA event intervals. Backward includes forced replay for checkpointed calls. Require independent output buffers, unchanged operands, exact gradients and unchanged RNG. The headline time excludes the upstream matrix products. Do not add a differentiable forward to the checkpointed time.

### Count the large gates on the compiled path

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --gate-check \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Run `--check` then `--submit` after preview. The 15-minute observation checks 40 rank-updates against the reference and uses the original kernels. Use `suite.gate_proofs` on the verified attempt. A mismatched layout or chain rejects blanket substitution even if collection completed. Counters cover the four MSA pair transitions and 48 trunk transitions. No inference about other activations, storage ownership or grid identity follows from these counts alone.

### Score the compiled 768 delivery pairs

```bash
bash scripts/openbind/profiling/stack_receive_quality.sh dry repeat-hPOFAmYe repeat-ryuFWOkn "$WORKER"
```

Use `check` then `submit`. This schedules one H100 for up to an hour to score jobs 9357/9358 and 9389/9390. Verify completion, the saved IDs, configuration, runner and `verified` marker in the private panel. Reproduce `result.json` with `PYTHONPATH=../repeat-ryuFWOkn/baseline/src python3 -B -S -m scripts.openbind.profiling.stack_receive_quality export`. Check 20 scores and report delivery minus control separately on each optimizer. All four training jobs share a seed.

### Verify and time the 768 BF16 gate

Use the same idle worker and 9310 reference as for the layout observation. First run the synthetic H100 sweep and the observation. Require all 40 layout receipts and no deviations for the selected sites.

```bash
d=scripts/openbind/profiling
args=(--experiment stack-compile --candidate-backend turbo --shared-prefetch 8 --turbo-runtime 8399 --crop 768 --node "$WORKER")
python3 -B "$d/rerun.py" --candidate-smoke --gate-parity "${args[@]}"
python3 -B "$d/rerun.py" --gate-pair --pairs 1 "${args[@]}"
```

Preview each command, then use `--check` and `--submit` separately. The first job has a 15-minute cap. Require `partial-verified`, all 40 prefix matches, unchanged dispatch and compiler receipts, and `suite.gate_trial_proofs(plan, attempt)`. Check the original and fused results at every call including no-grad passes and recomputation, both actual gradients and RNG state. The comparison requires successful live parity.

The timing pair launches two 200-update synchronous jobs capped at 60 minutes each. Both use the same core, schedule, resources and placement. The second depends on success of the first. Inside the private campaign, feed `gate_pair.py` to `PYTHONPATH=candidate/src python3 -B - "$UNFUSED_JOB" "$GATED_JOB"`. Require full gate coverage matched to each draw, all 1,600 samples, eight replay files and the original compiled heights. Read timing blocks with the local `paired_blocks.py --emit-reader` output on stdin and the same arguments. Report warmup separately.

### Test ordered attention additions at 768

```bash
d=scripts/openbind/profiling
args=(--experiment stack-compile --candidate-backend turbo --shared-prefetch 8 --turbo-runtime 8399 --crop 768 --node "$WORKER")
python3 -BS "$d/rerun.py" --candidate-smoke --adds-check --adds-control "${args[@]}"
python3 -BS "$d/rerun.py" --stack-adds-pair --pairs 1 "${args[@]}"
```

Rehearse each command, then run `--check` before `--submit`. The first command records the live backward autocast setting. Check all 40 rank-updates with `suite.adds_proofs`. Both original and fused detached replays must reproduce the sampled live results when using that setting. Disabling backward autocast in a separate stock replay is a diagnostic for the earlier Q gradient mismatch. Keep its results separate.

The timing pair requires the pinned 9513 control and 9310 dispatch reference. Both jobs use one eight-GPU worker, the same compiled snapshot, original optimizer and background delivery. The second starts only on success. Each has a one-hour limit. From the pair directory run `PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_adds_pair "$ORIGINAL_JOB" "$FUSED_JOB"`. Require matching replay on all eight ranks and 24 forward plus 24 recomputed calls per rank-update. Check the twelve 15-update blocks with `paired_blocks.py` on stdin using the same job order.

After jobs 9518 and 9519 pass, run `bash scripts/openbind/profiling/stack_adds_quality.sh dry repeat-YYSOKNYM "$WORKER"`, then `check` and `submit` on an idle worker. The single H100 has a 39-minute limit for ten evaluations. Re-export with `PYTHONPATH=../repeat-YYSOKNYM/baseline/src python3 -BS -m scripts.openbind.profiling.stack_adds_quality export` in the evaluation directory. Compare the five paired seed deltas with the delivery controls in `stack_panel.py`.

### Qualify a two-node or four-node placement

Run `bash scripts/openbind/profiling/placement_collective.sh dry "$FIRST_WORKER" "$SECOND_WORKER"` and then use `submit` on two idle hosts. This is a two-minute, 16-rank all-reduce test with the site's default transport and a three-minute deadline. Require Slurm success and feed `placement_collective.py` to `python3 -BS - "$JOB"` in the private collective directory. Verify the runner hash, 16 initialized ranks, IB traffic and all eleven timings with zero errors. Unsupported port-speed query counts are reported separately. Keep raw transport logs private. Exclude a failed pair from placement comparisons.

For 32 ranks use the same procedure with four distinct idle 8×H100 hosts.

```bash
bash scripts/openbind/profiling/placement_collective.sh dry --four-host \
    "$FIRST_WORKER" "$SECOND_WORKER" "$THIRD_WORKER" "$FOURTH_WORKER"
```

Use `check` immediately before `submit`. Keep this short test separate from multi-host timing windows. In the completed job directory run `python3 -BS - --four-host "$JOB" < "$READER"` with `READER` pointing to `placement_collective.py`. The four-host mode requires 32 distinct GPU assignments and all ranks on the requested workers. It checks the transport and collective arithmetic only. Training on more ranks requires its own replay audit and parent.

### Score the delivery plus indexing and kernel pairs

```bash
bash scripts/openbind/profiling/zip_index_quality.sh dry repeat-mtJHAMOj repeat-CUww7G3j "$WORKER"
bash scripts/openbind/profiling/stack_kernel_quality.sh dry repeat-BtMelrub repeat-L4wB1hI4 "$WORKER"
bash scripts/openbind/profiling/stack_extra_quality.sh dry repeat-4CI8dLJQ repeat-dAvTKQas "$WORKER"
```

Use `check` and then `submit` for each completed four-job group. Each panel uses one H100 for up to 60 minutes and the same preselected five evaluation seeds. Verify job identity, completion, configuration, runner manifest, all 20 scores, and the final marker. Reproduce the corresponding result from its private scoring directory and compare byte-for-byte with the saved export.

```bash
set -o pipefail
PYTHONPATH=../repeat-CUww7G3j/baseline/src python3 -B zip_index_quality.py export | cmp result.json -
PYTHONPATH=../repeat-L4wB1hI4/baseline/src:../repeat-BtMelrub/candidate/src python3 -B -S -m scripts.openbind.profiling.stack_kernel_quality export | cmp result.json -
PYTHONPATH=../repeat-dAvTKQas/baseline/src:../repeat-4CI8dLJQ/candidate/src python3 -B -S -m scripts.openbind.profiling.stack_extra_quality export | cmp result.json -
```

For 384, report indexed minus unindexed within each order. For 768, report packed minus stock and fused minus plain separately. These comparisons share the training seed. The two readers use different evaluator directories and must run separately.

### Partition verified allocation time

From a completed private campaign, feed the local `job_overhead.py` on stdin to `python3 -BS - --observe candidate candidate-stock 9409 candidate candidate-pack 9410`, substituting the exact ledger role, key and numeric job ID triples. Compare the Slurm allocation window, four UTC markers and verified summary. The reader accepts complete, clean jobs only. With `--observe` it also checks all rank boundaries and estimates the split using the observation file and checkpoint target modification times. These estimates are sensitive to clock offsets and file flush delays. Omit the option for scheduler and launcher accounting alone.

Rebuild the checkpoint quality comparison from the repository root with `python3 -B -S scripts/openbind/profiling/stack_panel.py`. It validates both complete local suites and the receiver and kernel panels when present. Use `--export-base` to recheck the complete suites and reproduce the numeric `stack-panel-base.json` receipt. The small standalone bundle omits the full training suites. Inside that bundle, use `python3 -BS -m scripts.openbind.profiling.stack_panel --verified-base` to rebuild the panel from the pinned aggregate scores and the other local exports.

The published partition reports also contain `boundaries`. To include that section, generate a standalone reader locally with `python3 -BS scripts/openbind/profiling/job_boundaries.py --emit-reader`. Feed it to the same private command without `--observe` and provide the full job group in the order listed in its JSON artifact. It checks the epoch and post-training records at each rank and exports intervals only.

### Check private compiler reuse on one H100

```bash
bash scripts/openbind/profiling/hopper_probe.sh dry compile-restart 4401 "$WORKER"
```

Use `submit` on an idle host and confirm the manifest. The 30-minute limit covers five child processes. Run the standard `hopper_checks.py` reader from the private result directory's parent after completion. This diagnostic uses separate, empty local cache roots B and C and two new processes reusing A after its seed process. Compare B/A then A/C. Require matching GPU and fixtures, 32 calls per check, one graph, unchanged RNG, exact eager references and the original 1e−5 compiled error limits. Reuse requires recorded local hits. Treat mixed results separately. Report synchronized first-call, repeat and process wall times, including the initial cache creation separately. No compiler artifacts leave private scratch.

### Check compiler isolation and startup at 384

Run the following from the repository root with PyTorch 2.10.0+cu128. The first two diagnostics use CPU and synthetic tensors only. Keep generated modules, caches and binaries in private scratch. The second program builds its own temporary function and accepts no external binary. Validation reads JSON using the standard library.

```bash
(
set -eo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TMPDIR=$(mktemp -d)
export TMPDIR
p=docs/research/profiling/hopper-20261225
python -B -m scripts.openbind.profiling.compile_rng_check | cmp - "$p/compile-rng-cpu.json"
python -B -m scripts.openbind.profiling.check_compile_handoff --cpu > "$TMPDIR/handoff.json"
python3 -BS -m scripts.openbind.profiling.check_compile_handoff --cpu --check < "$TMPDIR/handoff.json"
python3 -BS -m scripts.openbind.profiling.check_compile_handoff --cpu --check < "$p/compile-handoff-cpu.json" | cmp - "$p/compile-handoff-cpu.json"
python3 -BS -m scripts.openbind.profiling.zip_handoff_budget | cmp - "$p/zip-handoff-budget.md"
)
```

Use a fresh private TMPDIR. In the RNG check, hold the backend inside a trace, optionally draw on the main thread and compare the second draw with the uninterrupted sequence. Repetition disqualifies concurrent tracing during seeded work. The installed wheel may warn when inspecting gradients on views.

The handoff test stages the reuse patch, marks every variable height dimension on the example and references, then builds once. Two new processes load the same checked bytes. The second loses access to the first two working paths and cache. Require a rejected detached input, intact RNG state, exact stock versus eager, the masked identity, 32 calls per case, compiled errors within 1e−5 and identical fixtures, outputs and gradients across processes. Compare process and binding clocks separately. Hardware timings, counters and serialized hashes may vary between runs. Zero new graph captures can still involve wrapper generation. This does not establish CUDA portability, safety under different guards or the cost in a training rank.

### Check two BF16 projections with a fused gate

```bash
bash scripts/openbind/profiling/hopper_probe.sh dry projection-gate 768 "$WORKER"
```

Use `submit` only after the compiler and interpreter checks in `test_projection_gate.py`. Same cap and reader as above. Run four fixed tiles on the 768² × 128 BF16 input with two 512 × 128 weights. Require the observed binary's HGMMA instructions, no local loads, stores or register spills and exact reference outputs at both inputs. Static opcode counts do not measure utilization. Compare the forward output with two linear projections, SiLU and a multiply. The timed control already uses the isolated fused gate. Four warmups precede 20 alternating paired graph replays per tile. Preserve mismatches for inspection and exclude them from selection.

For the best exact tile with positive median saving and a majority of wins, run sustained control/fused/fused/control with two-second warmups and six-second timing windows, 25 NVML samples each. Check device identity, RNG state, both final outputs and all derived rates. Logical TFLOP/s includes the two products only. Estimate savings on the no-grad calls first. No assumptions about training backward or recomputation follow from this probe.

### Check retained activation endpoints at 384

Run `bash scripts/openbind/profiling/zip_suffix_quality.sh dry repeat-9WO6o0yK repeat-iOUqGxtm "$WORKER"`, then `check` and `submit` after all four checkpoints verify. One H100, 60-minute cap. Compare 9419 minus 9418 synchronously and 9456 minus 9455 with delivery. Verify the saved manifest and job marker, then reproduce the 20 scores with `PYTHONPATH=../repeat-iOUqGxtm/baseline/src python3 -B -S zip_suffix_quality.py export` inside the private scoring directory.

For the reversed pair use `bash scripts/openbind/profiling/zip_suffix_quality.sh dry repeat-wcau5nXw "$WORKER" --reverse` followed by `check` and `submit` on a verified idle worker. The runner checks both arms before evaluating 9486 minus 9487 over the same five seeds on one H100 for up to 39 minutes. Use the same verification procedure with `PYTHONPATH=../repeat-wcau5nXw/baseline/src`. Require `suffix_first` and exactly ten evaluations.

To measure retention with scheduled collection, run the following rehearsal.

```bash
d=scripts/openbind/profiling
python3 -BS "$d/rerun.py" S01 --zip-wide-12 --zip-suffix-pair \
    --zip-suffix-receiver --zip-suffix-gc --pairs 1 --node "$WORKER"
bash "$d/zip_suffix_quality.sh" dry repeat-2hEDSt6P "$WORKER" --scheduled
```

Use the standard placement check and submission procedure. Time both arms with delivery, automatic GC, collection every twelve steps, the common warmup drain and two terminal drains. Require 128 explicit timed collections and 1,440 timed deliveries per arm. Read 9527 then 9528 with `zip_suffix.py` and `paired_blocks.py`. Only after both pass, use the second command with `check` then `submit` on an idle worker. Verify the source manifest, including 16 collection receipts, and rerun the export with `PYTHONPATH=../repeat-2hEDSt6P/baseline/src`. Check the scheduled flag and ten evaluations. Rebuild `zip_panel.py` with the additional endpoints.

### Locate exposed time on the fast 384-token path

Append `--zip-suffix-phases` to the control-first scheduled retention command above. Use the same preflight and two serial 45-minute caps. The private overlay adds endpoint-calibrated current-stream clocks and a 100 ms device monitor. It preserves the leader's host counters. Keep this diagnostic separate from clean throughput.

In the completed campaign, feed the local `zip_phase_report.py` to the staged package on stdin.

```bash
PYTHONPATH=candidate/src python3 -BS - "$CONTROL_JOB" "$TRIAL_JOB" < "$READER"
```

Require verified jobs, matching draws and recycle counts, eight distinct GPU assignments, 1,440 timed rank updates and 128 timed explicit collections per arm. The reader reconciles exclusive spans against elapsed time, board energy and sampled gauges. Compare the sensitivity to a one-sample shift before interpreting short phases. Within each interval between gradient synchronizations, `latest_minus_mean_ms` is a signed contribution to arrival skew. `half_cost_ms` halves one phase across ranks and finds the new latest arrival. This estimate holds the other durations fixed and excludes the tail after the final synchronization. Do not sum the estimates. Require a fresh clean comparison and quality checks before adopting a change.

Rebuild the phase tables with `python3 -BS -m scripts.openbind.profiling.zip_phase_summary < "$EXPORT"` using the numeric result as `EXPORT`.

For jobs 9594 and 9595, save the validated JSON as `zip-wide-12-suffix-phases.json` next to the replay receipts. In the phase campaign, run the source printed by `python3 -BS -m scripts.openbind.profiling.zip_phase_size --emit` on stdin with `PYTHONPATH=candidate/src python3 -BS - 9594 9595`. Analyze the returned numeric data in the local checkout.

```bash
reader=scripts.openbind.profiling.zip_phase_size
python3 -BS -m "$reader" --analyze < "$RAW" > "$NUMERIC"
python3 -BS -m "$reader" --check < "$NUMERIC" > "$REPORT"
```

The comparison uses only updates 221–329 where the S06 shapes overlap. Equal valid-token counts are a necessary check. They cannot prove shape identity for individual draws. Read the three queue scenarios as sensitivity estimates. They include rank changes and assume the other execution costs remain fixed.

### Estimate the 384-token indexing budget

Use the existing 9594 and 9595 campaign. The index window reader verifies both source hashes, training receipts and phase clocks, then exports relative synchronization entries, post-rollout times and readiness offsets for the retained arm. The refill reader also verifies depth 12 and exports host wait starts relative to the first timed request span on each rank, the receiver interval and enclosing time left over. Both readers require the original staged package.

Generate each reader locally with `python3 -BS -m scripts.openbind.profiling.zip_index_budget --emit` or `python3 -BS -m scripts.openbind.profiling.zip_index_refill --emit`. Feed it on stdin to `PYTHONPATH=candidate/src python3 -BS - 9594 9595` in the completed campaign. Compare two independent copies of each export with the files below. Reproduce both estimates from the repository root.

```bash
set -eo pipefail
p=docs/research/profiling/hopper-20261225
python3 -BS -m scripts.openbind.profiling.zip_index_budget < "$p/zip-index-384-window.json" | cmp - "$p/zip-index-384-budget.md"
python3 -BS -m scripts.openbind.profiling.zip_index_refill | cmp - "$p/zip-index-384-refill.md"
python3 -BS -m scripts.openbind.profiling.zip_index_transfer | cmp - "$p/zip-index-384-transfer.md"
python3 -BS -m unittest scripts.openbind.profiling.test_zip_index_{budget,refill,transfer}
python -B -m unittest scripts.openbind.profiling.test_{group_index,index_batch,verify_index_batch}
```

The second estimate recomputes the first and also reads `zip-index-384-refill.json`. For each rank, hold the first 12 delivery times fixed. Later delivery times follow the change in the later of the preceding delivery and the refill 12 requests back. Keep the remaining time to readiness fixed, then add 20 or 50 ms as sensitivity cases. A 1% gain over both clean clocks at 384 requires at least 57.04 ms per timed update with no credit for warmup. Measure indexing separately before assuming that a fraction of the enclosing interval can be removed.

The third estimate checks the cost per table against the 768-token clocks before applying it to the 384-token queue. Compare the stock-first and batched-first paired savings per table on the [40-draw prefix](#check-batched-indexing-on-40-audited-384-token-draws). Keep all tables, including fallbacks. The projected 1% crossing ranges from 253 to 287 µs/table with 0 to 20 ms of added delivery service. Use this to prioritize a clean comparison. Synchronized repeats do not measure delivery costs or training throughput.

### Verify eager reuse at 384 tokens

```bash
python3 -B scripts/openbind/profiling/rerun.py --candidate-smoke --experiment graph-loop \
    --candidate-backend cueq --turbo-runtime 8399 --shared-prefetch 12 \
    --shared-readinto --graph-reuse-smoke --node "$WORKER"
```

Rehearse locally, then use `--check` and `--submit` on a single idle worker with eight H100s. The five-update diagnostic has a 15-minute limit. Training uses the stock loss and bounded depth-12 reader. After backward, the observer replays both isolated implementations under the observed precision settings, using the actual incoming gradient. Check 40 deliveries, the first 40 optimizer updates across ranks, 640 live gradient slices and 40 invariant preparations on the reuse path. All 16 checkpoint chunks and their recomputations must run on each branch.

After successful completion, feed `zip_reuse_report.py` on stdin from the campaign directory to `PYTHONPATH=candidate/src python3 -BS - "$JOB"`. Recheck the returned JSON with `zip_reuse_report.validate(data, job)` in the local checkout. Keep these observers out of the timing pair.

After confirming exact upstream parity, rehearse both orders of the clean comparison. The commands below are local.

```bash
d=scripts/openbind/profiling
python3 -BS "$d/rerun.py" S01 --zip-wide-12 --zip-reuse-pair --pairs 1 --node "$WORKER"
python3 -BS "$d/rerun.py" S01 --zip-wide-12 --zip-reuse-pair --pairs 1 --node "$WORKER" --reuse-first
```

Use the ordinary placement and preflight procedure. Each order is one separate pair of serial jobs capped at 45 minutes each on one eight-GPU worker. Both arms run the wide decoder, ordered delivery, scheduled collections and full checkpoint recomputation. Only the trial uses eager loss reuse. Check 1,600 preparations in the trial and zero in the control. Require the 128 explicit collections and all 1,440 timed deliveries per arm. Verify the archived patch, rank counts, attention dispatch and prefix evidence before interpreting timing.

From the private campaign, use the staged reader with `PYTHONPATH=candidate/src python3 -BS - "$CONTROL_JOB" "$TRIAL_JOB" < candidate/src/scripts/openbind/profiling/zip_suffix.py`. Feed the local `paired_blocks.py` on stdin with the same job order. Keep control first in analysis even when the trial ran first.

For the ten evaluations, rehearse `bash scripts/openbind/profiling/zip_reuse_quality.sh dry "$CAMPAIGN" "$WORKER" "$CONTROL_JOB" "$TRIAL_JOB"`. After both jobs pass, use `check` and `submit` on one idle H100 with a 39-minute limit. Recheck the job ID, verified manifest and all runner hashes. In the private evaluation folder rerun `PYTHONPATH="../$CAMPAIGN/baseline/src" python3 -BS zip_reuse_quality.py export` and compare to the saved result. Save only verified numeric results for the scorecard.

### Test a warp-level FP32 softmax against the ordered additions

Use `bash scripts/openbind/profiling/hopper_probe.sh dry bias-softmax 768 "$WORKER"`. Save the printed manifest hash. After checking placement, use `submit` for a single H100 with a ten-minute limit. The staged runner builds a temporary SM90 library and uses only synthetic operands. The control combines the two FP32 additions as in 9505, then calls native softmax. One candidate reads the strided bias directly. The other pays for packing it.

After successful accounting, from the probe root run `PYTHONPATH=. python3 -BS -m scripts.openbind.profiling.bias_softmax_report "$JOB" "$MANIFEST"`. Recheck with `bias_softmax_report.validate(data, job, digest)` locally. A mismatch is a diagnostic result without timing. For passing comparisons inspect all three cases, including checkpoint recomputation. The threshold is 50 ms projected across 24 checkpointed blocks on both event and wall clocks, with zero local memory and no increase in peak allocation. Keep this separate from the ordered-addition training speedup.

To check the strided version with actual upstream gradients, rehearse the detached five-update replay.

```bash
python3 -BS scripts/openbind/profiling/rerun.py --candidate-smoke --adds-check \
  --adds-control --softmax-check --experiment stack-compile --candidate-backend turbo \
  --shared-prefetch 8 --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Run with `--check` and then `--submit` on one idle eight-GPU host. Keep `--adds-control` to reproduce backward autocast. Require successful accounting. In the private campaign directory, feed the local `softmax_report.py` to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` on standard input. Validate the numeric export with `softmax_report.validate(data, job)` locally. Require all 40 rank updates, both sampled cases per update and zero mismatches. The live training computation is unchanged. Exclude observer time and memory from clean comparisons.

The timing comparison requires the archived 9608 replay and the 9310 compiled reference. Rehearse both ordered additions plus ordinary softmax and direct strided fusion on the same worker.

```bash
python3 -BS scripts/openbind/profiling/rerun.py --stack-adds-pair --stack-softmax --pairs 1 \
  --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
  --turbo-runtime 8399 --crop 768 --node "$WORKER" --receiver-loop
```

Keep `--receiver-loop` for batched optimizer work or omit it throughout for stock. Check placement before `--check` and `--submit`. Each arm has eight H100s for up to 60 minutes. The internal key `original` means ordered additions and native softmax here. The `fused` key means strided softmax. Keep both background receivers. After successful accounting run `PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_adds_pair "$ORDERED" "$STRIDED"` in the campaign. Check both explicit mode fields, 76,800 ordered calls on control and 76,800 direct calls with 38,400 backwards on trial. Read timing blocks with control first.

Rehearse `bash scripts/openbind/profiling/stack_softmax_quality.sh dry "$CAMPAIGN" "$WORKER" "$ORDERED" "$STRIDED" --receiver-loop` with the same optimizer option. Follow with `check` and `submit` on one idle H100 for at most 39 minutes. Recompute the export in its evaluation directory with `PYTHONPATH="../$CAMPAIGN/baseline/src" python3 -BS -m scripts.openbind.profiling.stack_softmax_quality export`. Check the runner manifest, both endpoints and all five paired seeds. Require `stack_softmax_pair` and the explicit modes on the panel.

### Screen an isolated BF16 sigmoid output gate

Run `bash scripts/openbind/profiling/hopper_probe.sh dry output-gate 768 "$WORKER"`. Save the digest of `hopper.sha256` as `MANIFEST`. After verifying placement, use `submit` on one idle H100. The six-minute job uses synthetic data. Once accounting confirms success, run the following in the private probe directory.

```bash
PYTHONPATH=. python3 -BS -m scripts.openbind.profiling.check_output_gate \
    --export "$JOB" --manifest "$MANIFEST"
```

Validate the exported record with `output_gate_receipt.validate` in the local checkout. Both sweeps cover every finite BF16 preactivation. Stop on any mismatched bits. Otherwise compare native, fused pointwise and two projection tiles. Check output and gradients including the FP32 leaf. Keep all four warmup and 24 timed observations per execution mode. Exclude tiles with spills, missing Hopper instructions or increased peak memory.

Use the 9310 schedule to project the no-grad and checkpoint costs. Checkpoint time already includes recomputation and backward. The uncaptured plain mode is a cross-check. Require at least 50 ms/update of projected savings before considering an isolated live parity test. Keep the projection separate from measured training gains.

For the follow-up gradient fusion, replace `output-gate` with `output-vjp` and `check_output_gate` with `check_output_vjp` in the commands above. Use its own manifest and `check_output_vjp.validate`. The trial changes the product and sigmoid derivatives in all three candidate arms. It keeps the native control, the paired order and the same thresholds. Check the pointwise backward cubin for spills and local memory operations. Reproduce the original job separately.

For the allocation follow-up use `output-leaf`, `check_output_leaf` and a fresh dry-run digest. Only the two projection candidates change from the previous screen. They keep a reference to the existing FP32 weight and form temporary BF16 copies for the forward and input gradient. Check peak allocation separately in all three modes. Require exact full-shape gradients and all prior checks.

### Check direct Q/K/V stores into the attention layout

```bash
d=scripts/openbind/profiling
bash "$d/hopper_probe.sh" dry head-projection 768 "$WORKER"
python3 -BS "$d/rerun.py" --candidate-smoke --head-check \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

The first command stages one H100 for up to ten minutes with `submit`. Use the pinned TPF gather in the control and three BF16 projections with FP32 master weights in both paths. Require exact outputs and four gradients on two synthetic inputs, verify HGMMA instructions and spills, and report 24 alternating pairs per tile. Time the native gather separately. Keep forward allocation and total allocation distinct.

After the synthetic check passes, use the second command with `--check` then `--submit` on an idle eight-GPU host. The 15-minute check keeps all stock outputs and live gradients. Verify the 40 rank-update records with `suite.head_proofs`, including 14,976 eligible calls, 640 FP32 bypasses and 120 detached input-gradient comparisons spanning all 104 sites. These input gradients include the three projections only. Check the combined gate and bias contributions separately before timing. Exclude all diagnostic runtimes from throughput.

Append `--head-joint` to the second command to change the 104 BF16 sites in the isolated five-update replay. Use only after the projection check passes. Keep the substitution active during recycles, the live forward and checkpoint recomputation. The control bypasses stay FP32. At the same rotating sites, compare the actual output, input gradient including gate and bias, and six weight gradients to detached stock and direct replays. Insist on bitwise equality, including signs of zeros. Preserve the backward autocast setting measured by the gradient hooks.

After synthetic 9598 passes, append `--output-leaf-check` to the `--head-check --head-joint` smoke command. This is a separate five-step diagnostic capped at 15 minutes on one eight-GPU worker. The live execution remains the Q/K/V substitution of 9530. Only the detached direct replay substitutes the sigmoid gate. Require both primary and recomputed gradients to remain covered by the existing smoke checks. From the completed campaign, feed `output_leaf_report.py` on stdin to `PYTHONPATH=candidate/src python3 -BS - "$JOB"`. Locally check the numeric aggregate with `output_leaf_report.validate(data, job)` and verify all 120 mixed input, 720 leaf-gradient and 120 output comparisons against both implementations. Do not count smoke duration as a throughput result.

Use the following timing command only after 9530 passes.

```bash
python3 -BS scripts/openbind/profiling/rerun.py --stack-head-pair \
    --pairs 1 --experiment stack-compile --candidate-backend turbo \
    --shared-prefetch 8 --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Rehearse locally, then add `--check`. Wait for an idle 1×8 worker before `--submit`. Two serial jobs have one hour each. The verifier checks the 9530 proof digest, both sets of 200 ordered draws on each rank, all deliveries, branch and gradient coverage, compiled shapes and final replay. From the private campaign root pass the staged `stack_head_pair.py` on stdin to `PYTHONPATH=candidate/src python3 -BS - "$ORIGINAL_JOB" "$DIRECT_JOB"`. Repeat with `paired_blocks.py` and retain the ordered 15-update block results. Metadata hooks are present on both arms. Count any overhead in the reported times.

### Test warpgroup instructions for the value product

```bash
bash scripts/openbind/profiling/hopper_probe.sh dry tpf-pv 8138 "$WORKER"
```

Keep the installed TPF wheel unchanged. Use `submit` for one H100, maximum 30 minutes. Both builds run in private scratch and target SM90a. Use the 768-token attention capture from 8138. Require the same TMA code path and all 64×64 tiles complete. The modified value product uses four warpgroup instructions with weights in registers and values in shared memory. Compare disassembly of the exact specialization in the wheel, rebuilt control and candidate. Check alignment, grid and output tensors including shadow and log-sum-exp, all four gradients, RNG states and call counts. Report clean CUDA events across four warmup and 24 measured trios with all six orders equally represented in the measured sample.

After completion check the manifest and run `python3 -BS -m scripts.openbind.profiling.hopper_checks results-JOB` in the staged directory. Compare forward and total against **both** controls. Keep the rebuilt code and the tensor capture private.

### Separate checkpoint publication from startup

Run `bash scripts/openbind/profiling/rank_clock.sh dry "$WORKER"` and record the source manifest. Use `check` for a read-only parent, runtime and placement check. Use `submit` on a verified idle worker. One 20-minute allocation runs the original five-update continuation twice on eight GPUs. Each arm gets fresh private scratch and runtime 8399. The second arm records rank-local clocks. Stop on a failed checkpoint, mismatched draw, learning rate, provenance, placement or decoded RNG state. Compare all four groups of tensor deltas separately.

Append `--controls` to all three commands to run two uninstrumented arms and measure replay variation. Use `--details` in a separate pair to time truncated-normal initialization on every rank and serialization on rank zero. Each mode has its own manifest. The detailed report verifies initializer call and element counts across ranks and checks the serialized file size against the resolved checkpoint. Initialization is nested in model construction. Save includes serialization, write, commit and any gaps between them. Compare the 40 paired draw records with the repeated controls before interpreting clock-related differences.

Use `--entry` to diagnose numerical differences between two otherwise identical replays. Both arms run the same observers. At the first model call compare the online state, model buffers, EMA, optimizer, scheduler and gradient manager for each rank. For all five steps compare complete CPU batches before transfer, tensors and metadata at model entry and the trainer random states. Each comparison pairs the same rank and observation point. Reading device contents synchronizes work, so exclude these timings from performance comparisons. The digests stay in the private allocation. The public report lists aggregate counts and mismatch locations. If any entry differs, stop before testing a new restore path and resolve what changed. Equality still leaves unobserved state and subsequent device execution to investigate.

Use `--boundary` for finer localization. Both arms perform the entry check, plus nine detached observations during the first update. Digests stay private. Accept the report only if the entry comparisons all match. A difference narrows the interval between observations. Timing and causal attribution need separate experiments.

Use `--reduce` for a detached repeatability check at the first aggregation on each rank. Both stock arms retain all entry and boundary checks. Verify 16 linked observations and eight repetitions per mode. Inspect disagreement within and between modes alongside the first mismatching boundary. The observer synchronizes work. Exclude these timings from throughput and keep any determinism setting local to the observer.

Use `--stable` for a separate diagnostic on live inputs after the detached check. Both arms use deterministic execution for precisely the two scatter additions at the first observed aggregation on step 6. The setting is process-wide during each call. Use the private one-trainer-per-process launcher. Verify 16 linked observations, 16 calls per arm across eight ranks and restoration before backward. Check which boundaries now agree and report any remaining differences. Do not count these runs toward throughput or use their outputs for training.

Use `--resume` only after the two stock `--entry` arms agree. The control uses stock initialization. The second arm consumes the same uniform draws and temporarily clears the affected FP32 parameters during construction. Use the original initializer for the 18 known constructor temporaries and verify each has expired before restore. All other 1,467 parameters must survive and pass the restore checks. Only automatic, strict, full checkpoint restoration from 8034 is allowed. Both arms require one load, byte equality for every affected parameter and its aliases before placement, and five model calls. The second arm also checks constructor random state, initialization order, first-forward state and every input and random state against the control before letting the forward proceed. Any failure rules out use. Compare the eight constructor times separately from the observed replay. Recheck endpoint variation against stock repeats. Do not use this mode for fresh runs, partial loads or throughput claims.

Use `--publish` to compare storage alone. Both arms use the same five-update replay, serialization, rank barrier and relative checkpoint link. The control times the existing scratch write, buffered exit and commit separately. Rank zero in the second arm writes once into the verified fresh private checkpoint directory, syncs the file, closes it and publishes it with a hard link that fails if the name exists. Verify temporary file cleanup, directory sync support, saved bytes and full readback. Compare rank-zero storage within total save time and other ranks' barrier durations. Do not add those overlapping waits to the save or count the saving per update. A post-publication error leaves a complete file but invalidates the trial.

In the private clock directory check Slurm completion, the job ID, the recorded source manifest digest and `sha256sum --quiet -c` on `source.sha256`, `verified` and `output.sha256`. Rebuild the numeric report with `PYTHONPATH="$PWD/src" python3 -BS -m scripts.openbind.profiling.rank_clock_report "$(cat id)" | cmp -s result.json -` with pipefail enabled. Expose only the checked report. Each rank's phases partition its own host duration. Write and commit are nested inside rank zero's save. Barrier times on other ranks overlap that save. The five updates are warmup, and the second arm may benefit from filesystem cache.

Use `--restart` to test strict restore and private checkpoint publication together. Both replays must pass the same five-update entry, resume and checkpoint checks. Compare `restart.control.through_verified_ns` with `restart.repeat.through_verified_ns` for the full common interval. Report the nested `srun_ns` separately. The later cleanup and repeat-only endpoint comparison are outside the measured interval. Five observed steps do not predict the steady cost of 200 updates.

### Verify scheduled collection periods and repeat cleanly

For jobs 9457/9458 generate the reader with `python3 -BS scripts/openbind/profiling/zip_gc_blocks.py --emit-reader`. Feed it to `PYTHONPATH=candidate/src python3 -BS - 9457 9458` in the private campaign. Recheck the resulting numeric file with `python3 -BS scripts/openbind/profiling/zip_gc_blocks.py --verify BLOCKS.json docs/research/profiling/hopper-20261225/zip-gc-schedule.json`. Drop whole periods to test sensitivity. The endpoint check uses `bash scripts/openbind/profiling/zip_gc_quality.sh dry repeat-3XqU5YcH "$WORKER"`, then `check` and `submit`. One H100, 39 minutes, ten evaluations. Verify the runner digest, manifest and Slurm status before reproducing `result.json` with `PYTHONPATH=../repeat-3XqU5YcH/candidate/src python3 -BS zip_gc_quality.py export`.

The two following commands rehearse independent 1×8 comparisons. Run each with `--check` before `--submit` on an idle worker. The second job depends on the first succeeding. Limit each job to 45 minutes.

```bash
python3 -BS scripts/openbind/profiling/rerun.py S01 --zip-wide-12 --pairs 1 --node "$WORKER" \
    --zip-receiver-pair --receiver-first --zip-gc-clean
python3 -BS scripts/openbind/profiling/rerun.py S01 --zip-wide-12 --pairs 1 --node "$WORKER" \
    --zip-suffix-pair --zip-suffix-receiver --suffix-first
```

For the clean collection pair both arms use a receiver. The scheduled arm runs first. Keep the two final drains and identical warmup drain, check automatic collection at all sample points and omit the custom GC callbacks and sync timers. For retention, both arms use a receiver and the retained suffix runs first. In each campaign use the appropriate `zip_receive.py` or `zip_suffix.py` reader on stdin to `PYTHONPATH=candidate/src python3 -BS - CONTROL_JOB TRIAL_JOB` after Slurm completion. Repeat with `paired_blocks.py`. Keep argument order independent of Slurm IDs.

For the untraced reverse pair use `bash scripts/openbind/profiling/zip_gc_quality.sh dry repeat-39cRGPrs "$WORKER" --clean` and retain the flag for `check` and `submit`. Require 16 rank records, two collections at the end of each run on each rank and aggregate explicit counts of 16 and 128. The same one-H100 and 39-minute limit applies. Repeat the export from the private evaluation directory with `PYTHONPATH=../repeat-39cRGPrs/candidate/src python3 -BS zip_gc_quality.py export` after verifying the runner manifest. Confirm `gc_clean`, five paired seeds, and scheduled 9482 minus control 9483.

To repeat the clean comparison in the opposite order, omit `--receiver-first` from the `--zip-gc-clean` command. The standard receiver now runs first. Both arms retain automatic GC, the same handoff, an identical warmup drain and two terminal drains. Check the submission order against the plan and read both orders as control then scheduled.

### Test the cost of rescanning long-lived Python objects

```bash
python3 -BS scripts/openbind/profiling/rerun.py S01 --zip-wide-12 --pairs 1 --node "$WORKER" \
    --zip-receiver-pair --zip-gc-clean --zip-gc-freeze
```

Use `--check` before `--submit` on one idle host. Each job has eight GPUs and a 45-minute limit. Both arms now use scheduled collections with background delivery. The second role freezes survivors after the step 220 collection and thaws them before the two final step 400 collections. The collector stays enabled. To reverse the order add `--receiver-first` throughout. Frozen cycles can live longer, so inspect RSS and peak GPU memory as well as time. Freezing is process-wide and limited to this benchmark.

Require both completions. In the private campaign use the staged reader with the control job first regardless of order.

```bash
PYTHONPATH=candidate/src python3 -BS - "$CONTROL" "$FROZEN" < candidate/src/scripts/openbind/profiling/zip_receive.py
```

Require `gc_freeze_384=true`. The keys `control` and `scheduled` identify ordinary and frozen collection here. Check 128 timed explicit drains per arm including both terminal passes on every rank. Inspect the total 200 updates, all 16 boundaries and the paired timing blocks. The wall times in `gc_wall` include transition costs. Multiple ranks can collect at once. The receiver and full update measures determine the net effect.

For the first pair set `CAMPAIGN=repeat-GiGVCReJ` (control 9609, frozen 9610). For the trial-first repeat set `CAMPAIGN=repeat-eWy9Ooxl` (control 9650, frozen 9649). Rehearse `bash scripts/openbind/profiling/zip_freeze_quality.sh dry "$CAMPAIGN" "$WORKER"`, then `check` and `submit` after both jobs pass on an idle worker. This uses one H100 for up to 39 minutes. In the evaluation directory verify its own archived runner manifest and reproduce the ten scores with `PYTHONPATH="../$CAMPAIGN/candidate/src" python3 -BS zip_freeze_quality.py export`. Check the frozen marker and subtract the control from the trial in both orders.

For the control-first pair run `bash scripts/openbind/profiling/zip_gc_quality.sh dry repeat-ZwMqyEmt "$WORKER" --clean`, then `check` and `submit` after both jobs pass. The campaign determines the pinned reader and order. Use its candidate source for the same export command. Confirm 9523 minus 9522. Rebuild the single-host 384-token panel with `python3 -BS scripts/openbind/profiling/zip_panel.py`. Keep the traced and clean comparisons separate. Compare variation across repeated training runs and across evaluation seeds separately.

For either clean pair stream `zip_gc_periods.py` to `PYTHONPATH=candidate/src python3 -BS - "$CONTROL" "$SCHEDULED"`. Validate the exported counts and timings with `python3 -BS scripts/openbind/profiling/zip_gc_periods.py --verify PERIODS.json PAIR.json`. Check 15 complete periods and both omission windows. The end of a period includes other GPU and host work. Counter power integrates energy over the rank windows. Compare it with the independently sampled gauge and inspect agreement before inferring a change in power.

### Verify packed attention inputs during the 768 replay

Rehearse `python3 -BS scripts/openbind/profiling/rerun.py --candidate-smoke --slot-check --slot-inputs --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 --turbo-runtime 8399 --crop 768 --node "$WORKER"`. Check the stage with `--check` and use `--submit` on one idle node. The 15-minute job runs all original kernels on steps 201–205. It retains at most 14,040 MiB of input copies in private CPU memory per rank plus one operand during replay. Guard 32 GiB of available cgroup memory, the original 8 GiB GPU margin and allocator counts. No input tensor is written to disk.

Revalidate the prefix and call `suite.slot_proofs(plan, attempt)` with the archived source. Expect 6,400 bitwise operand comparisons across 1,280 sets, including packed Q, K, V, mask and bias. Verify all 1,280 output, shadow and log-sum-exp sets plus launch order and RNG. Keep this job out of timing comparisons. Even a pass leaves replay substitution, full gradients and end-to-end timing to check separately.

### Check the two-host queue forecast on one CPU host

```bash
bash scripts/openbind/profiling/lead_cpu.sh dry "$WORKER"
```

Use the same command with `submit` after checking that the host is idle. Allow up to one hour for 16 tasks of four CPUs each on one host. No GPU request. Compare depths 12 and 16 in that order. Verify the manifest against the rehearsal, the job exit and the receipts with `python3 -BS scripts/openbind/profiling/lead_cpu.py "$FILE" --job "$JOB" --manifest "$DIGEST"`. Require 3,200 identical draws and all generator states. Each CPU rank gets the full recorded warmup after its first delivery. Missed fixed deadlines can overlap. Check elapsed blocking and consumer slip separately. There is no training barrier in this replay.

### Recheck an evaluator outlier

Use `panel_tail.py` on stdin from the verified panel directory with the same Python path as its export. For 9521 use the second baseline and then the first candidate. Compare the anonymous summary with the verified five-seed report. Each weighted contribution divides the metric weight across eligible targets. The largest decline and the remainder must sum to the worst paired seed delta. Keep all five seeds in the decision.

### Check the backward key and value products

```bash
bash scripts/openbind/profiling/hopper_probe.sh dry tpf-dkv 8138 "$WORKER"
```

Use `submit` for one idle H100, maximum 30 minutes. Rebuild in private scratch. Check the active backward specialization against the installed wheel and rebuilt control. Verify tensor bits and RNG, register counts, local instructions and theoretical block residency. Compare complete calls over 24 balanced timing trios. Inspect the manifest against the rehearsal before exporting with the staged `hopper_checks` reader. Grid sizes follow from pinned launch arguments. Driver occupancy is a capacity bound.

### Include capture cost at the active training precision

Run `bash scripts/openbind/profiling/hopper_probe.sh dry denoise-amp 768 "$WORKER"`. Use `submit` for a ten-minute isolated test on one idle H100. The original `denoise-graph` case keeps its precision context. The new case enters BF16 then FP32 autocast on every arm, using the same context check as `rollout-amp`. Compare eight balanced synthetic trials at two input lengths after warmup, including graph creation and reset. Confirm equal random states and compare relative output errors with stock repetition. This measures one sampler invocation with synthetic inputs.

### Test optimizer batching on sixteen GPUs at 768

Keep the compiled workload, 8433 parent and 8432 audit. First verify a new five-update replay of the optimizer on two full nodes.

```bash
d=scripts/openbind/profiling
opt=(--stack-16 --stack-16-optimizer --experiment stack-compile --candidate-backend turbo
     --turbo-runtime 8399 --shared-prefetch 8 --crop 768 --node "$WORKER_A,$WORKER_B"
     --parent-job 8433 --audit-job 8432)
python3 -BS "$d/rerun.py" "${opt[@]}" --candidate-smoke
```

Rehearse, then add `--check` before `--submit`. The replay is bounded to 20 minutes. From its root, run `PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack16_optimizer_smoke "$JOB"`. Require 80 exact optimizer comparisons, 240 SUMs, 391,200 EMA fields, 12,480 backward checks, and 2,560 compiled calls. Treat the marker time as diagnostic only.

For a passing replay, set `OPTIMIZER_SMOKE` to the stage-relative run directory. Preserve the separate compiled reference 9367. Use the same order of two idle nodes throughout the comparison.

```bash
python3 -BS "$d/rerun.py" "${opt[@]}" \
    --scale-after profiling/repeat-5vvY78bC/candidate/runs/compare-turbo-768-9367 \
    --optimizer-after "$OPTIMIZER_SMOKE"
```

Recheck placement for `--check` and `--submit`. The fresh compiled control runs first. Its successful verification releases the batched arm with a 75-minute limit per job. Both arms use background delivery. After both complete, run the staged reader in the private campaign.

```bash
PYTHONPATH=candidate/src python3 -BS - "$COMPILED" "$BATCHED" \
    < candidate/src/scripts/openbind/profiling/stack16_optimizer.py
```

Check 3,200 draws and heights, 102,400 compiled calls per arm, 16 replays, 2,880 timed handoffs per arm, and one first-batch clip dispatch on the trial only. Use the same role order for `paired_blocks.py`. Compare changes within this placement.

For a timing pair verified against 9622, rehearse `bash scripts/openbind/profiling/stack16_optimizer_quality.sh dry "$CAMPAIGN" "$WORKER" "$COMPILED" "$BATCHED"`. Use `check` before `submit` on an idle worker. Allow one H100 for up to 39 minutes. Verify accounting and the runner manifest, then use `PYTHONPATH="../$CAMPAIGN/baseline/src" python3 -BS -m scripts.openbind.profiling.stack16_optimizer_quality export` from the evaluation directory. Require all ten scores, the 9622 reference and background delivery. The deltas are batched minus compiled.

### Check background delivery on sixteen GPUs at 768

```bash
python3 -BS scripts/openbind/profiling/rerun.py --stack-16 --stack-16-delivery \
    --scale-after profiling/repeat-5vvY78bC/candidate/runs/compare-turbo-768-9367 \
    --experiment stack-compile --candidate-backend turbo --turbo-runtime 8399 \
    --shared-prefetch 8 --crop 768 --node "$WORKER_A,$WORKER_B" \
    --parent-job 8433 --audit-job 8432
```

Follow the local rehearsal with `--check`, then `--submit` for two idle 8-GPU nodes. Require the verified 9367 smoke and 9368 clean replay. The fresh synchronous control runs first. Its successful postcheck releases a dependent receiver run on the same two hosts. Limit each to 75 minutes. From the pair root, feed `stack16_delivery.py` to `PYTHONPATH=candidate/src python3 -BS - "$SYNC" "$RECEIVE"`. Check the two-job ledger, original 16-rank input audit, all 3,200 heights and 102,400 compiled calls in each arm, resource snapshots, handoffs and measured board placement. Job 9368 checks reproducibility and stays outside the speed ratio.

### Measure combined Hopper instructions on one H100

Run `bash scripts/openbind/profiling/hopper_probe.sh dry tpf-joint 8138 "$WORKER"`. Verify an idle host before `submit`. Cap this comparison at 30 minutes. The four arms use the installed wheel, a stock rebuild, the forward and backward warpgroup variants, and those variants plus the staged statistics and pitch change from 9420. Both modified arms share the same forward binary. Check the manifest against the rehearsal and run `python3 -BS -m scripts.openbind.profiling.hopper_checks "results-$JOB"` inside the private probe. Require equal bits and RNG plus instruction and residency checks before interpreting the 24 balanced orders.

After exporting the aggregate as `tpf-joint-768.json`, run `python3 -BS -m scripts.openbind.profiling.tpf_joint_impact` at the repository root. The 9359 trace checks the launch geometry and number of waves against five observed updates. The 9310 recycle fingerprint determines the timed counts. Apply the forward and backward deltas separately within each order, then take the median. Any subsequent live prototype must leave narrower template heads on their original path.

### Verify 384-token clipping and 768-token delivery

For the 384-token retention check, stream `zip_retention_variation.py` on stdin to `PYTHONPATH=profiling/repeat-2hEDSt6P/candidate/src python3 -BS -` at the private stage root. Compare the ten exported rows with the five paired timing receipts. Each row covers the same 1,600 draws including warmup. Recurrence counts use the same step and rank. Clip counts and loss changes complement the checkpoint panel.

For the 768-token two-host delivery pair, feed `receiver_activity.py` to `PYTHONPATH=candidate/src python3 -BS - 9551 9552` at the comparison root. Analyze each rank on its own clock. Once timing is verified, run `bash scripts/openbind/profiling/stack16_delivery_quality.sh dry repeat-SMAZjsTY "$WORKER"` locally. Use `check` then `submit` on one idle H100 for at most 39 minutes. Check the runner hash, private checkpoints and archived baseline scorer. Recompute with `PYTHONPATH=../repeat-SMAZjsTY/baseline/src python3 -BS -m scripts.openbind.profiling.stack16_delivery_quality export` inside the evaluation folder and compare to the saved result before exporting only the aggregate panel.

### Verify the 9553 kernels on live layouts

Use `bash scripts/openbind/profiling/hopper_probe.sh dry tpf-joint-build 768 "$WORKER"` for the isolated build rehearsal. On one idle H100 the calibration can run for up to 20 minutes. [Job 9556](../../../docs/research/profiling/hopper-20261225/tpf-joint-build-768.json) already supplies both executable hashes. Two builds must agree on raw instructions for every executable section after normalizing the two hexadecimal tags in each recognized anonymous namespace. Machine counters and resident block limits must match. Complete shared-library hashes are private to a build.

```bash
python3 -BS scripts/openbind/profiling/rerun.py --candidate-smoke --tpf-joint-check \
    --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
    --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

Check idle placement and run `--check` before `--submit`. This is one 20-minute allocation on eight H100s. The job compiles twice before launching ranks. Check the prefix as usual and run `suite.tpf_joint_proofs(plan, attempt)` in the staged source. The first five updates must cover 14,976 eligible forwards, 4,160 eligible backwards and 19,136 paired RNG checks. Only stock outputs reach the trainer. The narrower template branch must stay on stock for 2,304 forwards and 640 backwards. Never use this instrumented run as a throughput measurement.

### Replay archive overlap on CPU

Rehearse `bash scripts/openbind/profiling/lead_cpu.sh dry "$WORKER" --overlap`. With one idle worker, `submit` runs two sequential CPU-only 16-rank passes in an hour. Both use the wide decoder at depth 12, the 9516 clocks, and the same file planning after the crop. The candidate permits one thread per worker for bounded inflation and CRC, with 768 MiB total speculative payload. Decode objects on the original worker. Reject changed order, path mismatches, failed attempts, retries and fingerprint drift. Use `lead_cpu.py FILE --job JOB --manifest SHA256 --overlap` to revalidate. Check helper service during the available interval alongside foreground wait, CPU time, host memory and the two deadline distributions. The deadline clock is external, so it cannot measure a training speedup.

### Incremental comparisons after the 768-token addition trial

The following commands are local rehearsals. Supply the same arguments with `--check` before `--submit`. Each pair uses one idle eight-H100 worker, one hour per arm, a successful first job dependency, the same 200 updates and background delivery. The first workload below changes addition layout while holding the batched optimizer fixed. The second uses the original optimizer on both arms and changes only the attention implementation.

```bash
pair=(--pairs 1 --experiment stack-compile --candidate-backend turbo --shared-prefetch 8
      --turbo-runtime 8399 --crop 768 --node "$WORKER")
python3 -BS scripts/openbind/profiling/rerun.py --stack-adds-pair --receiver-loop "${pair[@]}"
python3 -BS scripts/openbind/profiling/rerun.py --stack-joint-pair "${pair[@]}"
```

Use the staged readers `stack_adds_pair` and `stack_joint_pair` respectively from the campaign root with `PYTHONPATH=candidate/src`. Pass the original and trial job numbers in order. Keep the 9513 upstream and 9571 live checks as separate prerequisites. For the batched optimizer require one clip dispatch per arm in the first update and zero on 9310. Both Hopper timing arms must build and validate the same CUDA libraries twice, check the same launch metadata and call the extension only once per site. The original arm uses the installed wheel. The trial uses the specialized kernels at width 32 while width 16 stays on the wheel. Build time counts toward allocation cost. Only updates 221–400 count toward steady-state throughput. Report the full rank ledger and the block sensitivity check before comparing endpoint scores.

### Test ordered additions with the standard optimizer and seed 43

Use the same compiled workload as 9518/9519, the step-200 parent 9662
and the 9634/9635 audits from the independent schedule below. Confirm
that 9310 and 9513 completed. Use one idle worker for both jobs.

```bash
python3 -BS -m scripts.openbind.profiling.stack_seed_plain "$WORKER"
python3 -BS -m scripts.openbind.profiling.stack_seed_plain "$WORKER" --check
```

After successful preflight recheck availability and replace `--check` with
`--submit` once. The original arm runs first and releases fused additions
only after verification. Each job uses eight H100s for up to one hour.
Check the ledger, dependency, successful exits and the two verified markers.
Both arms keep the original optimizer and use the same receiver at depth
eight. Require the placement patch and compiled core, no `receiver_loop`
field and zero batched rescale calls. Gradient clipping stays enabled.

From the campaign directory run
`PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_seed_pair "$ORIGINAL" "$FUSED"`.
Pipe stdout to the local
`python3 -BS -m scripts.openbind.profiling.stack_seed_plain --validate "$ORIGINAL" "$FUSED"`.
Save the checked result as `stack-seed43-plain-adds-768-pair.json`.
Require 820,614 timed tokens per arm, 1,600 matched draws and heights,
eight replay states, 51,200 compiled calls and 76,800 calls through the
correct additions path on each arm. Run the local `paired_blocks.py` on
stdin inside the campaign with the same job arguments and Python path.
Use `paired_blocks.verify` with the checked timing receipt before saving
`stack-seed43-plain-adds-768-pair-blocks.json`.

Stage from the complete training receipt using
`python3 -BS -m scripts.openbind.profiling.stack_seed_plain_quality "$EMPTY_DIR" "$CAMPAIGN" "$TIMING"`.
From that directory use `bash scripts/openbind/profiling/stack_seed_quality.sh`
with `dry`, `check` and `submit`, each followed by the campaign and idle worker.
Verify one H100, ten evaluations and a 39-minute limit. After completion use
`read "$CAMPAIGN" "$EVAL_DIR" "$JOB"`. Check both step-400 identities,
panel means and evaluation seeds before saving
`stack-seed43-plain-adds-768-quality.json`.

For jobs 9939 and 9940 in `repeat-HVoggdRJ`, pipe
`python3 -BS -m scripts.openbind.profiling.stack_seed_plain_replay --emit`
to `PYTHONPATH=candidate/src python3 -BS -` inside the campaign. Run
the local module with `--check` on its output. The private reader checks
each checkpoint digest, its ordered list of replay file hashes and all
16 step-400 identities and recycle states. The local check verifies the
counts only. It cannot establish resume parity.

Use the checked timing and
block files to prepare the power and clipping readers locally.

```bash
for kind in power clip; do
  python3 -BS -m "scripts.openbind.profiling.stack_seed_plain_$kind" --emit > "$PRIVATE/$kind.py"
done
```

Pipe each reader to `PYTHONPATH=candidate/src python3 -BS -` in that
campaign twice. Compare the outputs byte for byte before using them.
For a new power matrix, review the verified `--candidate-digest` before
setting `MATRIX`. Run the matching local module with `--check` on stdin
and save its stdout as `stack-seed43-plain-adds-768-{power,clip}.json`.
Use `--report` on the same checked input to generate each Markdown file.
Reconcile the Slurm timings with `scorecard_allocations`, then regenerate
`hopper_scorecard`, `power_activity`, `stack_seed_report` and `stack_repeats`.
The additions report compares the savings with the two optimizers on
the same retained blocks of each training seed.

### Repeat the 768-token addition comparison with training seed 43

The four local rehearsals below use placeholder IDs. They require the reference revision in the local Git history. Only the first command stages the CPU pilot. The remaining commands refer to the original pilot campaign and audits 9634 and 9635. Leave those inputs in place. The prior seed-43 parent 8529 has sixteen ranks and cannot supply eight replay states for this comparison.

```bash
d=scripts/openbind/profiling
bash "$d/stack_seed_prepare.sh" dry worker-0 worker-2
bash "$d/stack_seed_parent.sh" dry worker-0
bash "$d/stack_seed_compare.sh" dry worker-1
bash "$d/stack_seed_quality.sh" dry repeat-XXXXXXXX worker-2 9701 9702
```

Use `check` immediately before `submit` with an idle worker at each stage. The two CPU jobs each reserve 32 CPUs and 256 GiB for up to 75 minutes. After completion, `bash "$d/stack_seed_parent.sh" audits` verifies the CPU results without reserving a worker. Save the output as `stack-seed43-audits.json` and require the same JSON from the parent launcher's `check` before submission. Require 3,200 ordered input identities across 384 and 768 and 1,600 matching sampler identities between epoch 0 of seed 43 and epoch 1 of seed 42. This overlap comes from seeding with the training seed plus the epoch. It does not imply identical transformed tensors.

Run the 384-token cuEq parent once on eight H100s for up to 60 minutes. After successful verification, use `bash "$d/stack_seed_parent.sh" export "$PARENT_JOB"` and save the JSON as `stack-seed43-parent.json`. Require 1,600 matched samples, eight replay states, matching CPU evidence and checkpoint digest. Pass its path as the third argument to `stack_seed_compare.sh` for both `check` and `submit`. The two one-hour jobs use the same eight H100s with an after-success dependency. Both use background delivery and a batched optimizer. Only the ordered additions change.

From the campaign directory, run `PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_seed_pair "$ORIGINAL" "$FUSED"`. Require both 200-update trajectories, 1,600 heights, eight replay ranks, all 200 learning rates and 51,200 compiled calls per arm. The first update has three recycles. Check the resulting dispatch counts against the projection from 9310. The fresh seed-43 control supplies the timing reference. Save `stack-seed43-adds-768-pair.json` and the matched block summary alongside the pilot exports.

For the last command substitute the real campaign, idle worker and two job numbers. The limit is one H100 for 39 minutes. In the evaluation directory verify the runner checksums, then export with `PYTHONPATH="../$CAMPAIGN/baseline/src" python3 -BS -m scripts.openbind.profiling.stack_seed_quality export` to `stack-seed43-adds-768-quality.json`. Compare the two within-seed effects separately. The five evaluator seeds per checkpoint do not multiply the number of independent training runs.

After verifying the timing, block and quality receipts in the published directory, run `python3 -BS -m scripts.openbind.profiling.stack_seed_report` from the repository root to regenerate `stack-seed43-adds-768.md`. The report keeps training seeds separate and shows the effect of leaving out each evaluator seed.

Run `python3 -BS -m scripts.openbind.profiling.stack_repeats` to regenerate
`stack-repeats-768.md` beside the receipts. This compares the ordered
additions, incremental softmax and two-host optimizer pairs for each
training seed. It rechecks all six sets of timing blocks and allocation
lengths. The change in watts comes from board energy counters. The scorecard
uses the sampled power gauge. Read the two measurements separately.

For softmax panels 9664 and 9724, first verify the original evaluation job,
runner manifest and full quality export. From each evaluation directory
pipe `stack_softmax_spread.py` into `PYTHONPATH="$CAMPAIGN_ROOT/baseline/src" python3 -BS -`.
The reader rechecks all ten score receipts and both aggregate means.
Save the anonymous result as `stack-softmax-768-rmsd.json` or
`stack-seed43-softmax-768-rmsd.json`, respectively. The report checks
both digests and computes diagnostic omission ranges from grouped changes.
Include every observation in the published comparison.

For fusion panels 9572, 9624, 9704, 9952 and 9982, verify that the job
completed with exit 0:0 in the expected evaluation directory. Check the
runner list digest against `PANELS` in `adds_omissions.py` before verifying
its members with `sha256sum --quiet -c runner.sha256`. In that directory
stream the reader into `PYTHONPATH="$CAMPAIGN_ROOT/baseline/src" python3 -BS - "$JOB"`.
Read twice and compare. Join the five anonymous results into a JSON list in
job order and compare with `adds-omissions.json`. The columns are sorted
independently. Never infer cross-column correspondence by position.
Run `python3 -BS -m scripts.openbind.profiling.adds_omissions --report`
locally to reproduce the [case sensitivity check](../../../docs/research/profiling/hopper-20261225/adds-omissions.md).

### Check the independent 16-rank schedule at 768 tokens

The existing 384-token parent 8529, audit 8502 and continuation 9130 use training seed 43. Check the parent hash and all 16 replay files. Use `check_audit` with 16 ranks to match both 384-token epochs against 8502, then compare epoch-zero sampler identities to epoch one of 8431 and 8432. Crop hashes can differ across seeds or crop sizes.

For a missing 768-token schedule only, generate `python3 -BS scripts/openbind/profiling/stack16_seed_stage.py "$EMPTY_DIR"` locally. Copy that directory to a new private campaign under the existing stage's profiling directory. Verify the printed manifest digest and every entry from the campaign root. After checking the existing data, runtime and idle CPU placement, use `bash submit.sh --preflight-verified "$WORKER" "$DIGEST"` there with `STAGE` exported. This single audit uses 16 CPU tasks × four cores, 400 GiB, zero GPUs and a 100-minute limit. Preserve the submission lock and check Slurm before any retry.

For 9673, pipe the locally emitted `python3 -BS -m scripts.openbind.profiling.stack16_seed_audit --emit` to `PYTHONPATH="$CAMPAIGN/src" python3 -BS - 9673` in the private stage root. The campaign variable must point to the absolute directory containing the verified audit source. Validate locally with `python3 -BS -m scripts.openbind.profiling.stack16_seed_audit --validate 9673`. Save the verified aggregate as `stack16-seed43-audit.json` in the Hopper results directory. The reader checks both schedules, ordered identities, learning rates, replay hashes and all heights.

Rehearse `python3 -BS -m scripts.openbind.profiling.stack16_seed_smoke "$WORKER_A" "$WORKER_B"`. After audit verification, use `--check` and then `--submit` for two idle eight-H100 nodes. This is a five-update diagnostic with a 20-minute cap. Run the staged `stack16.py` reader as for 9367. Require 80 height and draw matches, 12,480 backward checks and 2,560 compiled calls. The first update has three recycles. Do not use 9368 as a timing control for this seed.

After this first check passes, repeat the rehearsal, placement check and submission with `stack16_seed_optimizer` on the same two workers. This second five-update check also starts at 8529 and uses audit 9673. The first pass is a manual prerequisite. Use the local module's `--emit` reader to verify the second result. Require 80 optimizer receipts, 240 SUM reductions, 391,200 EMA fields and the same draw, height and compilation checks. Exclude both diagnostics from timing.

For the timing pair, set `PLAIN` and `BATCHED` to the two stage-relative prefix run paths in that order. Replay the setup with

```bash
python3 -BS -m scripts.openbind.profiling.stack16_seed_pair \
    --scale-after "$PLAIN" --optimizer-after "$BATCHED" "$WORKER_A" "$WORKER_B"
```

Verify the output has one compiled control followed by one dependent batched job, each on the same two eight-H100 workers for at most 75 minutes. Use `--check` and then `--submit` separately. For the final reader keep the prefix arguments and replace the workers with `--emit`. Run the emitted code in the private candidate environment with both timing job IDs, control first. The reader rechecks the two prefix ledgers and the 9673 CPU digests. Require matching configuration, dispatch, 3,200 heights, 200 LR values, 16 replay states and identical device assignment in both arms. Retain all input waits on updates 221–400. Compare checkpoint quality before deciding whether to combine changes.

To measure timing sensitivity across the same 180 updates, use

```bash
python3 -BS -m scripts.openbind.profiling.stack16_seed_blocks \
    --emit "$FIRST" "$SECOND" --scale-after "$PLAIN" --optimizer-after "$BATCHED" |
    (cd "$CAMPAIGN" && PYTHONPATH=candidate/src python3 -BS -)
```

Verify the exported JSON against the unrounded timing report with `stack16_seed_blocks.verify(receipt, pair)`. This binds the two prefix jobs and the CPU schedule evidence to twelve 15-update blocks. The leave-out intervals measure sensitivity within this draw order.

### Check seed 43 on the wide 384-token reader

Recheck `stack_seed_parent.sh export 9662` against the saved parent receipt. Build a local snapshot with `python3 -BS -m scripts.openbind.profiling.zip_seed_parity build "$EMPTY"` in an empty directory. The command prints its manifest digest. In a fresh private copy at `profiling/parity-XXXXXXXX`, check the digest and the files it covers before running `bash submit.sh check "$WORKER" "$DIGEST"`. Use `submit` in place of `check` for the one-hour, CPU-only 32-core job. Require both 1,600-batch passes at depth 12 and no decoder fallbacks. After completion, pipe `bash submit.sh export "$JOB" "$DIGEST"` into the local `zip_seed_parity validate "$EMPTY" "$JOB" --receipt -` command. Keep only the validated summary. The initial 9330 CPU evidence covers seed 42.

### Bounded depth comparison across two hosts

```bash
python3 -BS scripts/openbind/profiling/rerun.py S01 --zip-wide-12 \
  --zip16-pair --zip16-receive --zip16-bounded --zip16-depth-pair \
  --pairs 1 --parent-job 8433 --audit-job 8431 --node "$WORKER_A,$WORKER_B"
```

Run `--check` before `--submit` on the same idle 2×8 placement. The qualification uses 9548 and the verified 9515/9516 pair. Both arms use bounded decoding and a background receiver. The iterator uses depth 16 first, then depth 12. The underlying configuration stays fixed for replay. Cap each job at 55 minutes. Pass job numbers in **submission order** to the staged `zip16_depth` reader. Use **control first**, depth 12 then 16, for `paired_blocks.py`. Confirm 3,200 rank updates and 2,880 timed deliveries per arm. Compare updates 221–370 and 371–400 separately, then check the full window, memory and file descriptor peaks. Align clocks only within a rank. The synthetic CPU deadline comparison alone cannot establish a training gain.

For 9602/9603, run the [stall reader](zip16_wait.py) against the completed pair. Set `OUTPUT` to a new file. The reader checks the staged digest, verifies both jobs and reconciles the aggregate clocks before splitting the timed window.

```bash
set -eo pipefail
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" \
    "cd '$OF3_STAGE/profiling/repeat-1qKyfuzZ' && PYTHONPATH=candidate/src python3 -BS - 9602 9603" \
    < scripts/openbind/profiling/zip16_wait.py > "$OUTPUT"
```

`wall_delta_s` is the depth-12 time minus depth-16 time on each arm’s slowest cumulative rank. The four categories sum to that delta over all 180 updates. Per-step maximum waits use a potentially different rank every step. Readiness measures arrival at the consumer after interprocess transfer. The worker has cumulative archive clocks only.

Save the verified result as `zip16-bounded-depth-waits.json` alongside the depth comparison. Run `python3 -BS -m scripts.openbind.profiling.zip16_wait --compare-cpu` locally to compare the same stall positions across the recorded CPU replays 9548 and 9557.

### Check how trainer speed affects two-host input stalls

For 9602 and 9603, stream `zip16_pace.py` from the repository to the same campaign as the stall reader. Use `PYTHONPATH=candidate/src python3 -BS - --extract` there. The public export keeps 16 ordered lists per depth, each with 200 relative request times, signed arrival offsets and waits in nanoseconds. From the repository root run `python3 -BS -m scripts.openbind.profiling.zip16_pace` to verify the saved matrices against the historical measurements and regenerate `zip16-bounded-depth-pace.md`. The projections vary how much of the largest delay reaches the next step. They cannot prove a trainer speedup.

For a CPU-only measurement run `bash scripts/openbind/profiling/zip16_service.sh dry "$WORKER"` followed by `check` and then `submit` on an idle worker. The launcher uses 16 ranks with four CPUs each, 512 GiB, no GPUs and up to one hour. Keep the digest, folder and job ID. Both arms use the same bounded ZIP decoder, one ordered worker and depth 16. The trial starts one helper after planning the current draw, reserves up to 768 MiB per rank and validates CRC before consuming staged bytes. Foreground misses keep the bounded path. The first delivery anchors the clock. Later deadlines replay job 9602's requests relative to its first delivery. The final zero interval has no following request.

After successful completion verify the manifest and all source hashes in the job directory. Validate `lead-JOB.json` locally with `python3 -BS -m scripts.openbind.profiling.zip16_service validate "$JOB" "$MANIFEST" < "$RESULT"`. Require the 3,200 matched batches, both tensor totals, 16 generator states, matching archive volumes, zero native decoder calls, zero retries and no helper errors. Check service on ranks 8 and 9, peak RSS and file descriptors. Report fetch blocking separately from missed deadlines. The second arm may benefit from warmer files. Both arms replay historical waits with independent rank clocks. A matched training experiment is needed to establish throughput.

Replace `validate` with `report` to reproduce the [CPU comparison](../../../docs/research/profiling/hopper-20261225/zip16-bounded-service.md). Run `python3 -BS -m scripts.openbind.profiling.zip16_effective` offline for the [clock sensitivity](../../../docs/research/profiling/hopper-20261225/zip16-bounded-service-effective.md). It validates the 9548 and 9648 CPU clocks, the 9602 and 9603 training records and archive volumes against 9557. Check whether per-draw estimates agree with rank and time-window ratios. Compare the magnitude against transferring different queue depths from 9548 while leaving the decoder unchanged.

### Compare full allocation time

With the same verified pair receipts present, `python3 -BS -m scripts.openbind.profiling.scorecard_allocations --jobs` prints the explicit list for `sacct -nXP -j "$IDS" -o JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NNodes,AllocTRES`. Set `TZ=UTC LC_ALL=C SLURM_TIME_FORMAT=standard` for the query. Stream the records into the local module without arguments. Save only the validated numeric output as `scorecard-allocations.json` in the report directory. Confirm that all previous entries remain unchanged before adding a pair. Regenerate the scorecard. The elapsed ratio measures the same 200 updates including launch and validation, independent of the queue. The residual also includes cleanup, so avoid attributing its entire change to initialization.

### Compare full jobs against historical TurboPairFormer

From the original checkout with the two hybrid campaigns present, pipe
the UTC scheduler output below to local
`python3 -BS -m scripts.openbind.profiling.tpf_progress --collect`.
Use the existing authorized login environment for the scheduler query.

```bash
TZ=UTC LC_ALL=C SLURM_TIME_FORMAT=standard sacct -nXP -j 9052,9096,9569,9626 \
  -o JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NNodes,AllocTRES
```

Save the verified aggregates as `tpf-progress.json` in the Hopper results.
Run the same local module with `--report` on that file to regenerate the
comparison in either checkout. The first tables compare training stacks across
runs. Both 768-token rows use 9096. The second uses the 10012/10013
optimizer timing receipt and the scorecard allocation ledger for 10013.
Keep the original four-job scheduler export unchanged. The single-H100
comparison rechecks jobs 9553 and 9708 and recomputes
the median full-call times and paired wins from the samples. The training
tables check the paired timing, clipping threshold, block sums and allocation
lengths of 9573/9574, 9714/9715 and the 9729/9730 repeat when available.
Keep these tests separate from the historical training records.

### Compare a full 48-block pass with installed TurboPairFormer

Use `python3 -BS -m scripts.openbind.profiling.tpf_stack_probe worker-N`
for local rehearsal with an existing worker number. The snapshot checks the
9219 stack harness and the 9711 CUDA instructions. Adding `--submit` starts
one 20-minute job on one H100 after the idle checks. The temporary build
stays inside that job. There are no checkpoints or external inputs.

Pipe the local module's `--emit` output into
`PYTHONPATH=. python3 -BS - results-JOB` from the new private campaign after
Slurm reports success. Pipe the result into the original local module with
`--validate JOB`. Save the validated output as `tpf-stack-768.json`.

The benchmark times one 768-token checkpointed forward and backward through
48 blocks with synthetic weights, activations and upstream gradients. Both
arms retain the installed attention. Only the trial redirects the two
width-128 multiplication projections. Two initial draws check outputs,
unchanged inputs, RNG, replay order and gradients against a repeat control.
The 16 timed pairs after two warmup pairs balance both orders. Report both
orders, the ratio of median times and the median of paired savings. The
power estimate uses total counter energy divided by the measured interval.
Activity and clocks are snapshots at the end of each pass. Keep these
results separate from multi-GPU update timing and allocation cost.

For interactions, use the same procedure with `tpf_stack_combo_probe` and
save `tpf-stack-combo-768.json`. It builds the 9556 attention extensions in
separate temporary storage and checks both sets of binaries. After two
warmup rounds, each group of four rounds puts each variant in each timing
position once and balances the order of successive variants. Compare
both changes together against the installed package and against each
change alone. For every round, the extra time saved by combining changes is
the sum of the two separate trial times minus the installed and combined
times. Report the median of those differences. The measurement includes
routing checks only on paths that use the corresponding extensions.

To observe activity throughout each pass, follow the same procedure with
`tpf_stack_trace_probe` and save `tpf-stack-trace-768.json`. The diagnostic
repeats the four variants. A separate process uses the existing phase
observer on the assigned GPU. The runner brackets generation-two garbage
collections on the host without changing the collection policy. Each pass
includes only readings taken between its two wall-clock boundaries. Weight
samples by time to the midpoints between neighboring readings. Flag forwards
at least 100 ms above the median for that arm. Compare collection overlap
against the control and keep every pass. Use the earlier timing runs as
the primary throughput measurements.

Run `tpf_stack_swap_probe` the same way to exchange only the installed and
combined positions in the 16 timed rounds. The two warmup rounds, each
draw and the other two arms stay fixed. Save `tpf-stack-swap-768.json`.
Compare collection locations by round and position. Pool the elapsed time
of the two diagnostics by arm before computing throughput. The two runs
share synthetic inputs and should be interpreted as an order check.

### Estimate queued auxiliary work

Use the same immutable 9359 SQLite file as the host-wait check. Pass both validated reference files `stack-compile-768-kernels.json` and `stack-compile-768-host-waits.json` to `stack_aux_queue.py --emit`. Pipe the emitted source into `python3 -BS - "$SQLITE" 9359`. Validate its JSON locally with `stack_aux_queue.py --check` and both reference files in the same order. Count the union of remaining device intervals only after each submitting API returned. Intersect that work with each blocking API before capping by the later gap. The first synchronization following the final attention launch identifies a potential boundary, subject to verification in the live code. Avoid adding the different estimates.

### Time final indexing within the post-rollout interval

Use `python3 -BS -m scripts.openbind.profiling.index_clock_probe "$WORKER"`
for a dry rehearsal. Repeat with `--check` then `--submit` on the same idle
worker. Limit the 768-token receiver prefix to 44 updates on eight H100s and
25 minutes. The private observer adds one nested current-stream interval.
The candidate core must match 9310.

Pipe `python3 -BS -m scripts.openbind.profiling.index_clock_probe --emit` to
`PYTHONPATH=candidate/src python3 -BS - "$JOB"` from the completed campaign.
Verify the numeric output with local `index_clock_probe --validate "$JOB"`
and save as `stack-compile-768-index-clock.json`. Run the same module with
`--report "$JOB"` on that file. The reader requires 352 ordered draws, 11,264
compiled calls and 192 timed rank windows. It estimates how much earlier the
latest rank could enter gradient synchronization if indexing were shorter.
Hold further work if either host or stream estimates less than 100 ms even
with indexing free. Larger ceilings still require an end-to-end test.

### Compare batched indexing on the same worker

Use the verified 9720 synthetic run and 9721 five-update replay. Rehearse
`python3 -BS -m scripts.openbind.profiling.index_batch_clock "$WORKER"`
on the worker used for 9718. Repeat with `--check`, then `--submit` only
when idle. Both actions check the two earlier receipts. The 44-update
prefix uses one eight-H100 worker with a 25-minute limit. Verify both
allocations used the same worker in Slurm before comparing clocks.

Pipe local `python3 -BS -m scripts.openbind.profiling.index_batch_clock --emit`
into `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the completed
campaign. Run `index_batch_clock --validate "$JOB"` locally on the result
and save its output as `group-index-batch-768-clock.json`. This checks
dispatch in each of 192 rank updates as well as the original replay.
Pipe the file into `python3 -BS -m scripts.openbind.profiling.index_batch_compare "$JOB"`.
Compare each rank's change in duration to its original arrival margin.
Only proceed to an uninstrumented pair if the reselected last rank
advances by at least 100 ms on average for both the inner index call and
its enclosing span, on both the host and stream clocks. The four estimates
overlap and do not measure end-to-end speedup.

For 9723 repeat the local comparison with `--balance` after the job number.
Save the resulting `group-index-batch-768-balance.md`. This applies the earlier
height rule and the same 200 ms per donor, 50 ms per participant assumptions
separately to each verified arrival clock. Each omission drops one full update.

### Verify batched indexing over 200 updates

Rehearse `python3 -BS -m scripts.openbind.profiling.index_batch_pair "$WORKER"`.
Both `--check` and `--submit` require the 9720 synthetic result, 9721
replay and 9723 timing screen. Run them in that order on the same idle
eight-H100 worker. The original indexing job runs first. The batched
job depends on its success. Each has a 60-minute limit. Both use the
compiled loss, original optimizer and depth-eight background delivery.
The candidate counts four accepted decisions and eight ordered splits
on the first batch only. The timed updates have no indexing observer.

After both allocations complete, run the staged reader from the private
campaign with `PYTHONPATH=candidate/src python3 -BS - "$CONTROL" "$INDEX" < candidate/src/scripts/openbind/profiling/stack_index_pair.py`.
Verify the timing JSON with `index_batch_pair.validate(data, (control, index))`
locally. Require all 1,600 draws, compiled heights, 51,200 compiled calls
and eight endpoint replay states to match. Save the numeric result as
`group-index-batch-768-pair.json`. Check the 12 timing blocks, both
allocations and checkpoint endpoints before combining with other changes.

Use the unrounded timing JSON to prepare the checkpoint comparison with
`python3 -BS -m scripts.openbind.profiling.index_batch_quality "$EMPTY_DIR" "$CAMPAIGN" "$TIMING"`.
From that directory, run `bash scripts/openbind/profiling/index_batch_quality.sh dry "$CAMPAIGN" "$WORKER"`.
Repeat with `check`, then `submit` on the same idle worker. The baseline
evaluator runs both step-400 checkpoints over five evaluation seeds on one
H100 within 39 minutes. After successful completion, run the same script
with `read "$CAMPAIGN" "$EVAL_DIR" "$JOB"`. Validate the aggregate against
the scorecard and save as `group-index-batch-768-quality.json`.

### Reverse the seed-42 indexing order

Rehearse `python3 -BS -m scripts.openbind.profiling.index_batch_reverse "$WORKER"`.
The launcher checks the old plan before reversing the dependency and
binding the new plan. Check for active submissions and pending requests
on the same worker. Use `--check` before `--submit`. Each arm has one hour
and eight H100s. The indexed job must verify against 9310 before Slurm
releases the control. The ledger lists the indexed job first.

After checking Slurm placement and completion, read **control then indexed**
using `PYTHONPATH=candidate/src python3 -BS - 9874 9873 < candidate/src/scripts/openbind/profiling/stack_index_pair.py`
in `repeat-gPt0JyV5`. Pipe to local `index_batch_reverse --validate 9874 9873`
and save the full precision output as `group-index-batch-768-reverse-pair.json`.
Use the same argument order for the emitted `paired_blocks` reader, verify
the blocks locally, and refresh the allocation table. Use the prefix
`group-index-batch-768-reverse` for the resulting files.

For clipping and board activity use `index_reverse_clip` and
`index_reverse_power`. Pipe each module's `--emit` to
`PYTHONPATH=candidate/src python3 -BS -` in the campaign. For the power
export use `--candidate-digest` first to reconcile both ranks and timing
blocks and check the matrix digest. Pass each export through the local
module's `--check` before saving the numeric record. Use `--report` on
stdin for the Markdown. Repeat the power report after the panel arrives.

Stage the panel with
`python3 -BS -m scripts.openbind.profiling.index_reverse_quality "$EMPTY_DIR" repeat-gPt0JyV5 "$TIMING"`.
Inside that directory, use `bash scripts/openbind/profiling/index_reverse_quality.sh`
with `dry`, then `check`, then `submit` followed by the campaign and one
idle worker. Check the single H100, 39-minute limit and ten evaluations.
Use `read repeat-gPt0JyV5 "$EVAL_DIR" "$JOB"` after completion. Verify the
panel against the timing roles before saving and updating the scorecard.

### Check ordered additions on two nodes

Rehearse locally from the repository root. Select two distinct idle workers
from the current cluster, ideally the original 9367/9368 placement.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_{adds16_proof,adds16_smoke,adds16_launch}
python3 -BS -m scripts.openbind.profiling.adds16_launch "$FIRST_WORKER" "$SECOND_WORKER"
```

Run the second command with `--check`. Once the parent, audit and runtime
pass, recheck the queue and use `--submit` once. This checks updates
201–205 on 16 H100s, capped at 20 minutes. The reference configuration
uses synchronous input delivery, audit 8432, seed 42, depth eight, parent
8433 and the original optimizer. The 9513 observer replays two positions
per draw with the live incoming gradient. Position one is fixed. The
second cycles across the remaining 23 using all sixteen ranks.

Verify the Slurm exit, ledger, worker list, source hashes and
`partial-verified` marker. Inside the campaign, run
`PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.adds16_smoke "$JOB"`.
Pipe the result through local
`python3 -BS -m scripts.openbind.profiling.adds16_launch --validate "$JOB"`
and save `stack16-adds-768-smoke.json`. Check 80 draws and heights, 2,560
compiled calls, 12,480 backward checks, 320 BF16 hooks and 3,360 exact
tensor comparisons. Disabling autocast serves as a separate diagnostic.
Exclude this instrumented job from throughput comparisons.

### Time ordered additions on two nodes

Use the verified 9953 aggregate from the preceding check. Both runs use the
compiled 9367 workload with background delivery at depth eight, training seed
42 and the original optimizer. Rehearse locally from the repository root.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_{adds16_pair,adds16_pair_launch,adds16_pair_rank,adds16_pair_check,adds16_pair_power}
python3 -BS -m scripts.openbind.profiling.adds16_pair_launch "$FIRST_WORKER" "$SECOND_WORKER"
```

Run the launcher with `--check`. After checking idle placement and pending
requests, use `--submit` once. Both allocations are limited to 75 minutes
on the same 16 H100s. The fused job runs first. The original job depends
on successful verification. Confirm both exits, worker lists, run markers,
plan digest and job ledger. Use the original job ID first when reading results.

From the private campaign, run the staged reader and pipe its aggregate
output to the local checker.

```bash
PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.adds16_pair "$ORIGINAL" "$FUSED"
python3 -BS -m scripts.openbind.profiling.adds16_pair_check "$ORIGINAL" "$FUSED"
```

Save the validated timing file as `stack16-adds-768-pair.json`. Stream the
local `paired_blocks.py` to `PYTHONPATH=candidate/src python3 -BS - "$ORIGINAL" "$FUSED"`
in the same campaign. Pass the output through the same local checker with
`--blocks "$TIMING_FILE"` and save `stack16-adds-768-pair-blocks.json`.
Check all 3,200 draws and heights, the 16 endpoint replay matches, 102,400
compiled calls and 153,600 addition calls per job. Verify the warmup and
timed receiver counts of 320 and 2,880. Compare p95, the twelve 15-update
blocks, the 200-update totals, full allocation time, GPU activity, counter
power, clipping and evaluation results before considering adoption.

For campaign `repeat-tXQccV6O`, job 9955 is the original and 9954 the
fused trial. From the repository root use `python3 -BS -m` with
`scripts.openbind.profiling.adds16_pair_power` and
`scripts.openbind.profiling.adds16_pair_clip` and the argument
`--emit "$CAMPAIGN"`. Run each emitted reader in the private campaign
with `PYTHONPATH=candidate/src python3 -BS -`. Repeat each read and
compare the results before publishing. For power, reconcile the 5,760
timed rank updates with the timing blocks and pin the reviewed
`--candidate-digest` result as `MATRIX`. Each local reader takes the same
aggregate on stdin with `--check` or `--report`.

For the panel use an empty directory and both completed, verified jobs.

```bash
python3 -BS -m scripts.openbind.profiling.adds16_pair_quality "$EMPTY" "$CAMPAIGN" "$TIMING_FILE"
cd "$EMPTY"
runner=scripts/openbind/profiling/adds16_pair_quality.sh
bash "$runner" dry "$CAMPAIGN" "$WORKER"
bash "$runner" check "$CAMPAIGN" "$WORKER"
```

Recheck idle placement before using `submit` once. One H100 evaluates the
two step-400 checkpoints in ten evaluations capped at 39 minutes. Use
`bash "$runner" read "$CAMPAIGN" "$EVAL_DIR" "$JOB"` after completion.
Both training runs came from the candidate tree. The evaluator uses
the archived baseline environment and reports fused minus original.

Run `python3 -BS -m scripts.openbind.profiling.adds16_transfer --history`
for the earlier 9552, 9627 and 9888 controls. Omit `--history` to compare
the completed training jobs and evaluations. The numerical comparison
uses `adds16_variation --emit` from the same module directory. Stream that
program to `python3 -BS -` in the private profiling directory containing
the campaigns. Pass the output through `--check` locally. Use `--report`
on the checked aggregate. Use `--history` with emit and check to compare
only the archived controls.

### Audit H100 placement and synchronization

These checks reuse archived jobs. They allocate no GPUs. From the repository
root, run the CPU checks and rebuild the hardware reports.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_{power_slots,power_placement,index_sync_budget}
python3 -BS -m scripts.openbind.profiling.power_slots
python3 -BS -m scripts.openbind.profiling.power_placement --report < docs/research/profiling/hopper-20261225/power-placement-768.json
python3 -BS -m scripts.openbind.profiling.index_sync_budget
```

To reproduce the placement receipt, pipe the output of
`python3 -BS -m scripts.openbind.profiling.power_placement --emit`
to `python3 -BS -` in the private profiling directory. Pipe the result
through the same local module with `--check` and compare to the saved JSON.
The first pass checks how physical assignments line up across eight
jobs. Only the overlap counts and rank averages leave the private stage.

For each sync comparison, use the two completed clock jobs. Use 9718 in
`repeat-6ZMkrb83` and 9723 in `repeat-TtRPBYOP`. Stream the output of
`python3 -BS -m scripts.openbind.profiling.index_sync_budget --emit "$JOB"`
to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the respective campaign.
Use the same local module with `--check "$JOB"` on that output and compare to
`group-index-batch-768-sync-$JOB.json`. Both original receipts must reproduce.
The split is based on current-stream timestamps from one host. Do not use
the difference between clocks on separate hosts to estimate waiting time.

### Reconcile GPU activity and synchronization at 768 tokens

Use the campaigns above and 10007 in `repeat-sYBxo1eF`. For each completed
profile stream `python3 -BS -m scripts.openbind.profiling.index_phase_windows --emit "$JOB"`
to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` inside its own campaign.
Check two separate exports with `--candidate-digest "$JOB"` and compare the
output of `--check "$JOB"` with `index-phase-windows-$JOB.json`. The source
hash must reproduce the previous phase and sync receipts. The matrix
contains durations by rank, with no clock origins. Use `index_phase_report`
and `index_sync_carryover` locally without arguments to rebuild the two
reports. The carryover estimate holds common synchronization time fixed.

For the same three jobs, repeat the phase export with `index_sampler_entry`.
Use `--emit "$JOB"`, `--candidate-digest "$JOB"` and `--check "$JOB"`
as above, with `--report` for the combined Markdown. Each export must
reproduce the registered window matrices, including all 192 sampler durations.
In a training environment with PyTorch on CPU, run
`python -B -m unittest scripts.openbind.profiling.test_sampler_staging`.
The synthetic check uses two short padded inputs, one block and 20 iterations.
It requires the pinned sampler source from the pilot revision. It does not
establish CUDA behavior, input eligibility or timing.

For rank-zero job 9359 in `repeat-wV0sDoIB`, use the verified
`candidate-phases` attempt. Recheck its Slurm exit and partial marker.
Run the following from the local checkout for both `stack_sampler_sync` and
`stack_sampler_queue`, substituting the appropriate module for `$READER`.

```bash
python3 -BS -m "scripts.openbind.profiling.$READER" --emit
```

Stream the source to `timeout 180 nice -n 10 python3 -BS - "$attempt/rank-0/window.sqlite" 9359`
in the private campaign. The SQLite connection is immutable and read-only.
Compare two independent `--candidate-digest` results on the returned JSON.
Save `--check` and `--report` on the same input as JSON and Markdown under
`stack-sampler-sync` and `stack-sampler-queue`. Both readers reproduce the
complete kernel summary. The queue model additionally requires each
device-to-host copy to close its submission group on a single stream.
Use these results to screen timing hypotheses only.

For `sampler_atom_cost`, run `--emit` twice against that same immutable 9359
trace as above. Compare both outputs byte for byte. In the full workspace,
pass one to `--collect`. That step also reads six archived 384-token databases
under `docs/research/profiling/observability-20261225` and checks the digests.
The portable suite includes the resulting counters. Regenerate the report
without access to the original databases as follows.

```bash
dir=docs/research/profiling/hopper-20261225
python3 -BS -m scripts.openbind.profiling.sampler_atom_cost --report \
    < "$dir/sampler-atom-cost.json" | cmp - "$dir/sampler-atom-cost.md"
python3 -BS -m unittest scripts.openbind.profiling.test_sampler_{landmarks,atom_cost}
```

### Check batched indexing with ordered additions

Use the five-update prefix to check the interaction before timing it.
This combines the 9721 indexing path with the 9513 gradient checks. Run
the unit tests with PyTorch installed for the checkpointed backward test.

```bash
python3 -B -m unittest scripts.openbind.profiling.test_index_adds_smoke
python3 -BS -m scripts.openbind.profiling.index_adds_smoke "$WORKER"
```

Check that the plan covers only the eight-rank candidate prefix through
205. Use an idle H100 worker without competing requests. Run the second
command with `--check`, then with `--submit` once. The cap is 15 minutes.
Check Slurm completion, placement, manifests, ledger and prefix verification.
Pipe local `python3 -BS -m scripts.openbind.profiling.index_adds_smoke --emit`
to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in that private campaign.
Pass the result to the same local module with `--validate "$JOB"`.

Require the original 8058 input schedule, the 9721 indexing decisions, 40
rank updates and 1,920 fused calls including checkpoint recomputation.
Two calls per rank update must pass the random state and numerical checks.
The prefix uses synchronous delivery. It cannot establish throughput with
background delivery or checkpoint quality.

### Check sampler eligibility on the indexed and fused prefix

Use an environment with PyTorch and the project dependencies for CPU tests.
From the suite root, run the following in Bash.

```bash
python -B -m unittest scripts.openbind.profiling.test_sampler_{mask,schedule,gather,staging,probe,atoms,transfer,parent,fast}
python3 -BS -m unittest scripts.openbind.profiling.test_sampler_smoke
reader=scripts.openbind.profiling.sampler_smoke
python3 -BS -m "$reader" "$WORKER"
```

The dry rehearsal checks the 9968 control receipt. Expect the same candidate
core beginning `8dee4ec3`, both helper manifests beginning `14c7efd0`, a
single eight-rank marker job through 205 and a 15-minute cap. It delivers
each original sample to training. It separately repeats stock and replays
the candidate with the same starting random states. The extra forwards,
scalar reads, device comparisons and CPU metadata checks invalidate timing.

After reserving an idle worker through the usual checks, use the last command
with `--check`, then `--submit` once. Check the Slurm exit, ledger, worker,
manifests, partial verification and prefix receipt. Pipe local
`python3 -BS -m "$reader" --emit` to
`PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the private campaign.
Verify two identical exports with `--validate "$JOB"`. Use `--coverage "$JOB"`
on the same input to count eligibility, compare both errors against the
original output and check eight schedule builds and 32 hits.

The candidate also reuses the atom encoder's single and pair conditioning.
It recomputes the coordinate projection at each step. The two atom stacks
have distinct normalizations of the pair tensor. Cache each independently
and drop all tensors on sampler exit. For each of 19 hits, check all three
encoder outputs and both normalized tensors against fresh calculations on
the same noisy input. Require 2,280 and 1,520 byte comparisons respectively
over the prefix. The 800 gather checks include those fresh references.
Without references the cache would leave one gather per rollout. The
reported cache size sums tensor payloads. Measure peak memory independently.

The diagnostic checks the packing on CPU, verifies the transferred bytes
and binds each of the four returned tensors to its sampler view. Require
40 verified transfers. An optional extra transfer before stopping has no
sampler and does not count. The separate timing adapter in `sampler_fast.py`
uses only CPU checks and metadata at transfer, then the original schedule
factory on first use. The parent CPU tests cover both paths with and without
atom reuse. Keep the adapter outside clean training until CUDA replay passes.

Require all 9968 checks, matching RNG states, exact schedules and scalar
decisions. A relative L2 error greater than 0.01 fails the CUDA diagnostic
for either replay. Review smaller differences against stock repeats before
timing. Full coverage requires 40 omitted masks and 800 gathers with matching
shape, dtype, stride and bytes. A recorded fallback is valid diagnostic
evidence. Reassess incomplete coverage before testing a combined speedup.
Any timing trial must charge preparation, retain fallback counters, measure
the following synchronization and independently verify the real schedule
factory calls under training.

### Measure the effect through the next wait

Rehearse with the same 10007 placement and indexed, fused training core.

```bash
reader=scripts.openbind.profiling.sampler_clock
python3 -BS -m unittest scripts.openbind.profiling.test_sampler_{clock,clock_report}
python3 -BS -m "$reader" "$WORKER"
```

Require one eight-rank `candidate-phases` job capped at 25 minutes, ending
at update 244 with helper manifests beginning `51d2f9d0`. Review two
identical five-update exports, including numerical errors and coverage.
Register the validated JSON as `sampler-768-smoke.json` and bind its digest
in `sampler_clock.PROOF`. The timing script refuses remote checks and
submission without this evidence. On the same idle worker run the last
command with `--check` and then `--submit` once.

Check the successful Slurm exit, ledger, manifests, placement and partial
verification. Pipe `python3 -BS -m "$reader" --emit "$JOB"` to
`PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the private campaign.
Compare two independent exports with `--candidate-digest "$JOB"`. Bind
`RESULT` and use `--validate "$JOB"` before reporting with
`python3 -BS -m scripts.openbind.profiling.sampler_clock_report "$JOB"`
on standard input. Check indexed calls, documented fallbacks, actual
normalization counts and peak cache payload across all 352 rank updates.
The 24 measured updates include the first downstream alignment. Inspect
the 23 full intervals between gradient synchronizations, both ways of
reselecting the last rank and the effect of the recorded control outlier.
Report both last arrival to last arrival and last exit to last exit. The
latter includes any tail at the end of update 244. Repeat without the
intervals ending at 240 and 241. Compare the first 40 rank records with
10039, including masks, transfers, geometry, schedule use and cache hits
and payloads. The report estimates the savings from the full group of
sampler and adjacent operations under both sets of offsets. Compare with
92.73 ms needed for a 1% gain on 9981, and check the influence of dropping
one additional interval. Compare sampler energy-counter power with the
direct gauge and report the entire 24-update window separately.
Confirm any apparent gain in a separate matched training pair.

Run `python3 -BS -m scripts.openbind.profiling.sampler_tails` offline for
the outlier counts, cadence comparison and sensitivity to dropping intervals.
For the separate rank 0 trace, generate the reader with
`python3 -BS -m scripts.openbind.profiling.stack_step_collectives --emit`
and pipe it to `python3 -BS - window.sqlite` in the original 9359 trace
directory. Repeat once and use the same local module without arguments to
verify each export on stdin. Compare with `stack-step-collectives.json`.
Each event contains the update, host phase at issue, adjacent phase names
for unassigned calls, operation and GPU time in nanoseconds. The reader
requires agreement with the complete archived kernel summary. These five
windows have no direct measurement of the delay on other ranks.

### Time ordered additions with batched indexing

Use the [combined prefix](../../../docs/research/profiling/hopper-20261225/index-adds-768-smoke.json)
to qualify timing. Both arms use the same eight GPUs, standard optimizer,
compiled loss, batched indexing and depth-eight background delivery.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_index_adds_{rank,pair,check}
python3 -BS -m scripts.openbind.profiling.index_adds_pair "$WORKER"
```

Confirm the original then fused roles, both on the candidate tree. Recheck
the idle placement and pending requests, use the second command with
`--check`, then `--submit` once. Verify both IDs, 60-minute limits and the
after-success dependency. Monitor to completion. Require verified markers
for both jobs and check the stored source hashes against the rehearsal.

In the private campaign, use `PYTHONPATH=candidate/src python3 -BS - "$A" "$B"`
with the staged `stack_adds_pair.py` on stdin. Pass the result through local
`python3 -BS -m scripts.openbind.profiling.index_adds_check "$A" "$B"` before
saving the timing JSON. Repeat with `paired_blocks.py` on the worker and
`--blocks "$TIMING"` added to the local check. Use the same argument order.
Verify the first dispatch on both sides, 76,800 addition calls on the
intended branch per arm, all eight replays and 1,600 matched draws.
Report full-job throughput alongside timed steps 221–400. Keep quality,
clipping and activity checks separate from this timing decision.

Save the pair and block receipts under `index-adds-768-pair.json` and
`index-adds-768-pair-blocks.json`. For activity and clipping, use the same
two-pass readback as for 9955 and 9954, replacing the modules with
`index_adds_power` and `index_adds_clip`. Each takes `--emit "$CAMPAIGN"`.
Reconcile the unbound activity matrix with `--candidate-digest` before
setting its pin. Then use `--check` and `--report` on the same exports.

Prepare the panel from the repository root after verifying both checkpoints.

```bash
python3 -BS -m scripts.openbind.profiling.index_adds_quality "$EMPTY" "$CAMPAIGN" "$TIMING_FILE"
cd "$EMPTY"
runner=scripts/openbind/profiling/index_adds_quality.sh
bash "$runner" dry "$CAMPAIGN" "$WORKER"
bash "$runner" check "$CAMPAIGN" "$WORKER"
```

Recheck placement, then use `submit` once. Verify completion of all ten
evaluations on one H100 within 39 minutes. Use
`bash "$runner" read "$CAMPAIGN" "$EVAL_DIR" "$JOB"` for readback.
Validate against both job IDs and all three smoke IDs before saving
`index-adds-768-quality.json`. After updating allocation times and registering
the pair on the scorecard, run the local `index_adds_interaction` module to
compare the incremental saving with the original indexing path.

### Compare clipping across the indexed controls

Stream `python3 -BS -m scripts.openbind.profiling.index_adds_variation --emit`
into `python3 -BS -` in the private profiling archive. Recheck the two sets
of six aggregates byte for byte. Pass one to the local `--check` and
`--report` options to reproduce the [indexed control ranges](../../../docs/research/profiling/hopper-20261225/index-adds-768-variation.md).
The three baselines share seed 42 and the batched indexing path. The
comparisons reuse checkpoints and cannot establish numerical equivalence.

### Measure the phase split with indexing and fusion

Rehearse after the 9968 replay. Use the clean timing comparison to decide
whether to profile this combination. This diagnostic uses the 9723 setup
with ordered FP32 fusion, eight H100s on one worker and a 25-minute limit.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_index_sync_budget
python3 -B -m unittest scripts.openbind.profiling.test_index_adds_clock
python3 -BS -m scripts.openbind.profiling.index_adds_clock "$WORKER"
```

Check idle placement and pending requests. Run the last command with
`--check`, then `--submit` once. Verify the Slurm exit, placement, ledger,
helper digests, branch counts and partial verification marker. Pipe
`python3 -BS -m scripts.openbind.profiling.index_adds_clock --emit "$JOB"`
to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the private campaign.
Check the two independent exports with `--candidate-digest "$JOB"` and
compare the full files. Confirm the ledger and branch coverage before
pinning the reviewed digest as `RESULT` in the local reader. Validate
with `--validate "$JOB"` before saving. Use `--report "$JOB"` on the
validated JSON. Check 352 draws, 11,264 compiled calls, 16,896 fused calls
and indexing decisions in all 192 timed rank updates against 9723.
Each rank update can include more than one indexing decision.

Compare the projected earlier arrival from a 2% backward reduction with
halving the whole interval between the latest gradient sync entry and exit.
Include the rank that finishes last after each intervention. Do not add
the estimates. Use separate matched uninstrumented jobs to measure gains.

### Check batched optimizer work with indexing and fusion

Use one idle eight-H100 worker and the same input and gradient checks as
9968. This five-update prefix also checks the three optimizer changes
used by 9335. Rehearse locally first.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_index_optimizer_receipts scripts.openbind.profiling.test_index_optimizer_smoke
python3 -BS -m scripts.openbind.profiling.index_optimizer_smoke "$WORKER"
```

Verify that the plan ends at 205 with one job and a 15-minute cap. Check
capacity, add `--check` and then use `--submit` once. Verify Slurm, worker,
manifests, dispatch and the prefix marker. Pipe the local module's `--emit`
output into `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the campaign.
Run the local module with `--validate "$JOB"` on the returned JSON and
compare two reads. Require 40 optimizer and reset receipts, 120 SUMs,
195,600 EMA fields, 6,240 native gradient checks, 1,280 compiled calls
and 1,920 fused calls. Check the observed clipping masks. A prefix with
zero clipped draws cannot exercise rescaling above the threshold. Run
`python3 -B -m unittest scripts.openbind.profiling.test_index_optimizer_clip`
with the training dependencies to compare the pinned implementations on
small CPU tensors near and above the threshold. This prefix uses synchronous
delivery.

### Time optimizer batching with indexing and fusion

The [10011 replay](../../../docs/research/profiling/hopper-20261225/index-optimizer-768-smoke.json)
qualifies this comparison. Both arms use the same 768-token workload,
batched indexing, ordered FP32 fusion and depth-eight background delivery.
Only the gradient manager and EMA implementation differ.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_index_optimizer_rank scripts.openbind.profiling.test_index_optimizer_pair
python3 -BS -m scripts.openbind.profiling.index_optimizer_pair "$WORKER"
```

Check the two-job ledger, a single idle worker and no competing requests.
Use `--check` then `--submit` once. The standard optimizer runs first,
followed by the batched optimizer after success. Both use eight H100s on
the same host, with a 60-minute cap per job. Check both Slurm exits,
verification markers, manifests, source and timing worker digests.
Use `index_optimizer_pair.stage` on a fresh temporary path. Stream
its `stack_optimizer_pair.py` to the following command in the campaign.

```bash
PYTHONPATH=candidate/src python3 -BS - "$CONTROL" "$BATCHED"
```

Compare two independent reads.

Require 1,600 matching draws, 51,200 compiled calls per arm, 76,800 fused
calls per arm and equivalent input replay and learning rates. On rank
zero check eight index calls and four successful batched checks on the
first draw. Only the batched arm must call the rescaling helper once.
Compare the twelve 15-update blocks, including input waits. Report the
full allocation separately and keep opt-in pending checkpoint evaluation.

For 10012 and 10013, pipe the timing export through
`python3 -BS -m scripts.openbind.profiling.index_optimizer_check 10012 10013`.
Stream `paired_blocks.py` through the same campaign reader command and add
`--blocks "$TIMING"` to the local check. Require identical repeated exports.
Use `index-optimizer-768-pair.json` and `index-optimizer-768-pair-blocks.json`
for the checked reports. Reconcile the Slurm allocation ledger before
running `python3 -BS -m scripts.openbind.profiling.index_optimizer_interaction`.

Use `index_optimizer_power` and `index_optimizer_clip` separately. Run each
with `--emit` and pipe to `PYTHONPATH=candidate/src python3 -BS -` inside
the campaign. Compare two independent `--candidate-digest` results before
binding the respective `MATRIX` and `PIN` values. Both `--check` and
`--report` read the export from standard input. Only the replay checks
gradient bytes. The full runs report scalar norms and clipping decisions.
Stage the checkpoint reader in an empty private directory with
`python3 -BS -m scripts.openbind.profiling.index_optimizer_quality "$EMPTY" repeat-ruUrHbsv "$TIMING"`.
Use its generated `index_optimizer_quality.sh` with `dry`, then `check` and
one `submit` on one idle GPU. Keep the 39-minute cap. Require both
checkpoint digests and all ten paired evaluation records before publishing.
After validating the two independent exports, save the matching panel as
`index-optimizer-768-quality.json`. Run the timing report again with
`python3 -BS -m scripts.openbind.profiling.index_optimizer_interaction --quality`.
This adds a comparison with the earlier standard optimizer run 9981 and
the selection range when removing one evaluation seed at a time. Only
10012 is the matched control. The training seed is shared across all three.

### Rehearse the reversed optimizer pair on seed 43

Run `python3 -BS -m scripts.openbind.profiling.index_optimizer_seed dry`
and `python3 -BS -m unittest scripts.openbind.profiling.test_index_optimizer_seed`.
This local rehearsal validates the 9662 parent, both schedule audits, the
first timing pair, power and clipping receipts and the 10036 checkpoint
panel. Expect plan `3724cbc5` and snapshot `a7f74240`. Simulated job 100
uses optimizer batching. Job 101 is the original optimizer with a success
dependency. Keep compiled then batched order for analysis, with 820,614
timed tokens for each arm. Reversing order and changing the training seed
together tests repeatability without isolating the order effect.

Check the two pending jobs and the full extraction path locally.

```bash
python3 -BS -m scripts.openbind.profiling.index_optimizer_seed_stage dry
python3 -BS -m unittest scripts.openbind.profiling.test_index_optimizer_seed_{stage,check,launch}
python3 -BS -m unittest scripts.openbind.profiling.test_{paired_blocks,stack16_seed_blocks}
runner=scripts.openbind.profiling.index_optimizer_seed_launch
python3 -BS -m "$runner" dry "$WORKER"
```

The reader rehearsal is local only. The final launcher checks the two
source trees, both helper manifests and the audited parent. Verify the
simulated 1×8 placement, 60-minute cap per arm and after-success dependency
before using `check` on an idle worker. Use `submit` once on that worker.
Require the batched job first and the compiled control second, two clean
Slurm exits, independent verification markers and no other jobs in the
campaign. Preserve role order when reading the results.

In the private campaign, run
`PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_optimizer_pair "$COMPILED" "$BATCHED"`.
Stream the local `paired_blocks.py` to Python with the same working
directory, environment and job order. Compare two independent exports
of both records and validate them locally.

```bash
reader=scripts.openbind.profiling.index_optimizer_seed_check
python3 -BS -m "$reader" "$COMPILED" "$BATCHED" < "$TIMING"
python3 -BS -m "$reader" "$COMPILED" "$BATCHED" --blocks "$TIMING" < "$BLOCKS"
```

Both arms require 24 indexed calls and 12 batch checks on the first draw,
51,200 compiled calls and 76,800 fused additions. Require one batched clip
call on the trial and none on the control. Check all 1,600 matched draws
and heights, all replay ranks, the LR schedule and endpoint checks.

Use the prefix `index-optimizer-seed43-768` for jobs 10042 and 10041.
Save the checked `-pair.json` and `-pair-blocks.json` in the results directory.
Repeat the power and clipping procedure for the first seed with
`index_optimizer_seed_power` and `index_optimizer_seed_clip`. The readers
use the campaign `repeat-H11LoxFL` and the seed 43 draw schedule. Bind
the respective `MATRIX` and `PIN` only after two matching exports. Save
`--check` output as `-power.json` and `-clip.json` and use `--report` for
the corresponding Markdown files.

Stage the step 400 checkpoint comparison with the verified timing file.

```bash
python3 -BS -m scripts.openbind.profiling.index_optimizer_seed_quality \
    "$EMPTY_DIR" repeat-H11LoxFL "$TIMING"
cd "$EMPTY_DIR"
panel=scripts/openbind/profiling/index_optimizer_seed_quality.sh
bash "$panel" dry repeat-H11LoxFL "$WORKER"
```

Use `check` before one `submit` on an idle GPU after both training jobs
finish. Keep the 39-minute cap. After verification use `read` with the
campaign, evaluation directory name and job ID. Return to the repository
root to check two independent exports using
`index_optimizer_seed_quality.validate(result, timing, job)`. The staged
module with the same name runs the evaluator.
Require both checkpoint hashes and all ten results for the same five
evaluation seeds. After comparing both exports, bind the evaluator ID and
`tpf_dual_power.digest(result)` under the compiled and batched job tuple in
`index_optimizer_seed_report.PANELS`. Save the verified file with suffix
`-quality.json`.
After reconciling the allocation ledger and verifying the timing, blocks,
power and clipping records for both seeds, run
`python3 -BS -m scripts.openbind.profiling.index_optimizer_seed_report`.
The archived panels are 10036 and 10055. Compare the signed changes per
training seed, pooled token rate, control variation and sensitivity to
omitting each evaluation seed, both separately and jointly.

### Measure concurrent Hopper compilation

Run `python3 -BS -m scripts.openbind.profiling.tpf_concurrent_prefix serial "$WORKER"`
locally. Check the private pilot and idle worker before adding `--check`
and then `--submit` once. The 20-minute job runs five shadow updates with
the original outputs. After success repeat on the same worker in
`concurrent` mode with fresh scratch. Avoid overlap with timed comparisons.
Each attempt has its own private builder with a 360-second deadline,
16 of the allocated CPU threads and visibility of one assigned GPU.
Its resources are shared with the ranks during the concurrent build.
The trainer keeps its original resource assignment.

For each mode, require a clean Slurm exit, verified prefix marker, matching
worker and one ledger entry. Stream the mode's `--emit` reader to
`PYTHONPATH=candidate/src python3 -BS - "$JOB"` in that campaign and
validate locally with the same mode and `--collect "$JOB"`. Compare two
independent reads. All eight masks must be disjoint and cover the 64
allocated threads. Report the last epoch arrival, exposed wait, verification
and release, and first install time separately. Use concurrent
`cold_to_release_s` minus serial `rank_setup_s` as the estimated marginal
charge including coordinator startup and the gate. Report the difference
through installation as a sensitivity check. The 22.09-second budget
applies to the two historical seeds. A shorter delay qualifies a clean
timing follow-up only. Shadow results alone cannot establish throughput.

Once the two reads agree for each job, pass the verified outputs to
`python3 -BS -m scripts.openbind.profiling.tpf_concurrent_report SERIAL.json CONCURRENT.json`.
The reader rechecks the 40 draws in each job, the clocks and the archived
200-update training pairs. It adds only the difference in release-to-install
time for the sensitivity check. Historical training already included the
first installation. No speedup is credited for a negative incremental cost.
The release-to-install interval includes preparation of the first batch.
Report any disagreement between seeds separately for each budget.

### Time concurrent compilation through 200 training updates

Rehearse the 9811/9812 order with the new startup procedure on seed 42.

```bash
runner=scripts.openbind.profiling.tpf_overlap_pair
python3 -BS -m unittest scripts.openbind.profiling.test_tpf_overlap_{rank,pair,clock}
python3 -BS -m "$runner" "$WORKER"
```

Verify plan `3159e2b0`, helpers `74bb99b9` and wrapper `f8028230`.
This checks shadow run 9799 and both five-update startup measurements,
10037 and 10038. Require an idle eight-GPU worker, the existing 8051 parent
and the 8399 runtime. Use `--check` before one `--submit`. Confirm a one-hour
cap on each allocation, tiles first and installed operators second on the
same worker with an after-success dependency. The trial compiler shares
two CPU threads with each rank. Keep its separate 360-second limit. The
installed arm skips the compiler and custom hooks.
Bind `hopper_scorecard.OVERLAP.jobs` to the confirmed original and trial IDs,
in that order. Recheck the generated jobs against the ledger. The current
pair is original 10058 and tiles 10057, in campaign `repeat-dC9JWLpN`.

After successful verification and manifest checks, run the local reader
with `--emit`. Stream the output to
`PYTHONPATH=candidate/src python3 -BS - "$ORIGINAL" "$TILES"` in the private
campaign directory. Check the result locally with
`python3 -BS -m "$runner" --validate "$ORIGINAL" "$TILES"`. Collect the same
jobs with `paired_blocks.py`. Use control first for both readers. Compare
two reads independently and check all 1,600 draws and heights, eight replay
ranks, 51,200 compiled calls and 810,930 timed valid tokens per arm.
Save the verified timing as `tpf-overlap-768-pair.json` and verify the blocks
against it. Reconcile Slurm allocation times before publishing results.

Use `scripts.openbind.profiling.tpf_overlap_clock` with
`--emit "$CAMPAIGN" "$ORIGINAL" "$TILES"` and pipe the reader to
`PYTHONPATH=candidate/src python3 -BS -` in the same campaign. Repeat once
and compare. Use the same clock arguments locally with `--check` and
`--report` on stdin. Measure full allocation throughput directly. Report
timed throughput for updates 221–400, wait at the last rank, and time to
the first completed installation on all ranks separately. The compiler
runs during rank initialization, so summing those durations double-counts
time. Require a 1% gain across complete allocations and review quality,
power, clipping and replay before recommending a repeat in reverse order.
Stress the measured gain by moving each Slurm duration by one second in
opposite directions. This is a sensitivity check for clock resolution.

With the pair and blocks in place, run
`python3 -BS -m scripts.openbind.profiling.tpf_overlap_power --emit`
and `python3 -BS -m scripts.openbind.profiling.stack_clip_check overlap --emit`.
Stream each to `PYTHONPATH=candidate/src python3 -BS -` in the campaign
directory twice and require identical results. Check the two power exports
with `--candidate-digest` before binding `MATRIX`. Use `--check` followed
by `--report` for each module. Keep the `overlap` argument for clipping.

Stage the concurrent trial checkpoint evaluation after training.

```bash
panel=scripts.openbind.profiling.tpf_overlap_quality
python3 -BS -m "$panel" "$EMPTY_DIR" "$CAMPAIGN" "$TIMING"
```

From that directory use
`bash scripts/openbind/profiling/tpf_overlap_quality.sh dry "$CAMPAIGN" "$WORKER"`.
Use `check` before one `submit` on a single idle GPU. After successful
completion, `read` takes the campaign, evaluation directory name and
evaluation job ID. From the original checkout, pipe each of two exports
to `python3 -BS -m "$panel" --validate "$QUALITY_JOB" "$TIMING"` and
compare the results. Require two checkpoint hashes, ten startup files
and five matched evaluation seeds. Use the prefix `tpf-overlap-768` for
all clock, power, clipping and quality records.
The verified checkpoint job for 10058 → 10057 is 10059. Its canonical
result digest starts with `94ad458a`. The original and trial panel together
contain 10 evaluations.

Run `python3 -BS -m scripts.openbind.profiling.tpf_overlap_transfer` to
estimate the budget for adding both kernels to the faster optimizer stack.
The historical rows use 10037 and 10038. When the validated concurrent
clock is present, rerun it with the updated Slurm ledger and save
`tpf-overlap-768-transfer.md`. Net time outside the 180 timed updates
already includes startup. A combined trial requires a separate replay.

### Reverse the concurrent compilation comparison

Keep the standard optimizer and the 9836 → 9837 seed-43 schedule. Rehearse
in an isolated directory and verify the offline launch guards.

```bash
m=scripts.openbind.profiling
python3 -BS -m "$m.tpf_overlap_seed_stage"
python3 -BS -m "$m.tpf_overlap_seed" dry "$WORKER"
python3 -BS -m unittest scripts.openbind.profiling.test_tpf_overlap_seed{,_stage,_clock,_power,_quality}
```

Verify plan `e7a41a41`, helper digest `716721b3`, snapshot `4e7faee9`,
prebuild `f8028230`, parent 9662 and CPU audits 9634/9635. Review the
10058 → 10057 comparison and checkpoint panel first. On an idle worker,
use `check` before one `submit`. Confirm two one-hour limits, installed
original first and concurrent trial after success on the same eight GPUs.
Bind `hopper_scorecard.SEED_OVERLAP.jobs` to those IDs in that order.
The authorized comparison in `repeat-lTx0wnfM` lists original 10085,
then trial 10086.

From the verified campaign directory run the staged
`candidate/src/scripts/openbind/profiling/stack_dual_seed_pair.py` as stdin
to `PYTHONPATH=candidate/src python3 -BS - "$ORIGINAL" "$TILES"`.
Check with `python3 -BS -m "$m.tpf_overlap_seed" --validate "$ORIGINAL" "$TILES"`
in the original checkout. Use the same job arguments for `paired_blocks.py`.
Compare independent reads, verify 1,600 draws, 820,614 timed valid tokens,
both allocation receipts and all twelve block deltas. Use the prefix
`tpf-overlap-seed43-768` for the timing, block, clock, power, clipping and
checkpoint files. Follow the seed-42 procedure above with the modules
`tpf_overlap_seed_clock`, `tpf_overlap_seed_power`, `stack_clip_check overlap43`
and `tpf_overlap_seed_quality`. Do not reuse the seed-42 power digest.
Check each training seed separately before pooling throughput by elapsed
seconds. This comparison changes launch order and training seed together.
The verified reverse panel is 10109, with canonical digest `fdbebc7f`.
Regenerate `tpf_progress --report` from `tpf-progress.json`. Its final
table reuses 10057 and 10086 with earlier controls on the same training
seed to check sensitivity to run variation.

### Rehearse the Hopper kernels with indexed inputs, fusion and optimizer batching

The 10011 prefix and 10038 compiler can be checked together on a disposable
local snapshot. Test both the callbacks and the independent reader.

```bash
m=scripts.openbind.profiling
python3 -BS -m "$m.tpf_optimizer_prefix_stage" "$WORKER"
python3 -BS -m unittest "$m.test_tpf_optimizer_prefix_stage" "$m.test_tpf_optimizer_prefix"
```

Check plan `48d32949`, the helper manifest, four pinned sources and one
five-update job. After reviewing both checkpoint panels and checking the
queue, use `python3 -BS -m "$m.tpf_optimizer_prefix" --check "$WORKER"`
before a single `--submit "$WORKER"` on an idle worker. Both modes rebuild
the private plan and check the original 10011 and 10038 evidence and both
concurrent timing pairs. Only submission allocates eight H100s for up to
20 minutes. The two Hopper shadows return the installed values. Each
rank has separate addition, fusion, joint kernel, optimizer, indexing and
startup records. Run the exported reader from `tpf_optimizer_prefix --emit`
as stdin to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` inside the
verified campaign. Use `--collect "$JOB"` on the result and `--validate "$JOB"`
on the saved receipt. Check two independent exports before publication.
The prefix excludes background delivery and cannot measure training speed.
Job 10110 completed on worker 6 in 343 seconds. Recheck its archived
receipt with `python3 -BS -m "$m.tpf_optimizer_prefix" --validate 10110`
using `tpf-optimizer-768-prefix.json` on stdin. The two verified exports
have SHA-256 prefix `bcd9f5a9`. None of the 40 draws clipped.

### Check trainer collections at 768 tokens

Reproduce the exploratory 13.5-update timing analysis locally with
`python3 -BS -m scripts.openbind.profiling.trainer_cadence`. After pinning
the power matrix for 9955 and 9954, use `--prospective` to apply the
fixed-period test to those jobs. Fit the phase with 221–310 only and
compare 311–400 against matched recycle counts and a half-cycle shift.

Use an idle eight-H100 worker for the separate 44-update diagnostic.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_{gc768_launch,gc768_analysis,gc768_probe}
python3 -BS -m scripts.openbind.profiling.gc768_launch "$WORKER"
```

Use the launch command with `--check` to verify the stage, then
`--submit` once after rechecking the queue. The 25-minute job retains
the compiled 9310 workload, standard optimizer, background delivery and
the 221–244 phase clock. It records Python collections on all eight
ranks without changing the thresholds or initiating a collection.

Verify Slurm completion, placement, source manifests, prefix marker and
ledger. Pipe local `python3 -BS -m scripts.openbind.profiling.gc768_probe --emit`
to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the campaign root.
Pass the result through the same local module with `--validate "$JOB"`
then use `--report "$JOB"` to summarize it. Keep raw clocks private.
Only use the diagnostic for attribution. Use a clean matched training
pair to establish speed.

### Check indexing on two nodes

First run the local 16-rank rehearsal and tests from the repository root.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_{index16_proof,index16_smoke,index16_launch}
python3 -BS -m scripts.openbind.profiling.index16_launch "$FIRST_WORKER" "$SECOND_WORKER"
```

Use two distinct idle workers on the existing stage. Run the second command
with `--check`, then with `--submit` after checking for pending work.
The launcher checks both workers and submits one 20-minute maximum job.
The private snapshot starts from 9367, revalidates 9367/9368 and applies the
9721 batched indexing patch. Keep seed 42, depth eight, synchronous delivery,
the standard optimizer, audit 8432 and parent 8433. The verifier runs both
paths on the same inputs. Use this run for correctness only.

After a successful Slurm exit and a `partial-verified` marker, check the
worker list, ledger, helper and launcher digests against the rehearsal.
From the private campaign, read the verified aggregate with
`PYTHONPATH=candidate/src python3 -BS - "$JOB" < candidate/src/scripts/openbind/profiling/index16_smoke.py`.
Pipe through local `python3 -BS -m scripts.openbind.profiling.index16_launch --validate "$JOB"`
before saving `group-index-batch-768-2x8-smoke.json`. Check all 80 draws,
index and random state comparisons, dynamic heights, 2,560 compiled calls,
12,480 gradient comparisons and both levels of fallback counts. Require
accepted batches. The number of tables depends on the draws.

### Check indexing on two nodes with the second training seed

Use the 9695 compiled prefix, parent 8529 and independent CPU audit 9673.
The archived 9130 schedule supplies the learning rates and recycles.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_{index16_seed_smoke,index16_seed_export}
python3 -BS -m scripts.openbind.profiling.index16_seed_smoke "$FIRST_WORKER" "$SECOND_WORKER"
```

The second command rehearses locally. Use `--check` on two idle workers,
then `--submit` after checking the queue. The same 20-minute limit applies.
Check successful Slurm exit, the partial verification marker and digests.
From the completed campaign use the same staged `index16_smoke.py` reader
as for seed 42. Pipe stdout through the **seed-43** local validator
`python3 -BS -m scripts.openbind.profiling.index16_seed_smoke --validate "$JOB"`.
Save the numeric export as `group-index-batch-768-2x8-seed43-smoke.json`.
Require the 16×5 matrix of index lengths to match the ordered CPU heights.
Use the observed rank-zero split count for this schedule. The dual-path
observations synchronize both methods and cannot measure a speedup.
Job 9891 passed with six split calls and three successful batch checks
on rank zero at update 201. Its aggregate digest is pinned by the pair.

### Reverse the indexing comparison on the second training seed

Use the independent 9891 result above. This comparison keeps the original
compiled loss, standard optimizer and background delivery at depth eight.
Both arms count the input groups, successful completions and actual splits
on the first batch. Only the indexed trial has batch checks.

```bash
python3 -BS -m unittest scripts.openbind.profiling.test_{index16_seed_rank,index16_seed_pair,index16_seed_check}
python3 -BS -m scripts.openbind.profiling.index16_seed_pair "$FIRST_WORKER" "$SECOND_WORKER"
```

Rehearse first, check idle capacity and pending work, then run the second
command with `--check` before `--submit`. Require one 75-minute maximum job
on two 8-GPU workers followed by the control on those same workers with a
success dependency. Read the completed pair in **control, indexed** order,
opposite the submission ledger. Check both successful exits, verification
markers, source digests and placement.

In the private campaign use
`PYTHONPATH=candidate/src python3 -BS - "$CONTROL" "$INDEXED" < candidate/src/scripts/openbind/profiling/index16_pair.py`.
Locally check stdout with
`python3 -BS -m scripts.openbind.profiling.index16_seed_check "$CONTROL" "$INDEXED"`
before saving `group-index-batch-768-2x8-seed43-pair.json`. Reuse the campaign
command with the local `paired_blocks.py` on stdin and add `--blocks "$TIMING"`
to the local check. Require all 3,200 matched draws, heights and 200 learning
rates, 16 endpoint replay states, 1,623,053 timed tokens and 102,400 compiled
calls per arm.

For the recorded trial, `CONTROL=9893` and `INDEXED=9892` in `repeat-ay26zoDj`.
Save the verified blocks with suffix `-pair-blocks.json`. Use the local
`index16_seed_clip` and `index16_seed_power` modules with `--emit`, streaming each
into `PYTHONPATH=candidate/src python3 -BS -` in that campaign. Read each
export twice and require matching bytes. For power, check `--candidate-digest`
against the 5,760 board updates, two job IDs, allocation roles, seed-43 schedule
and timing blocks before binding `MATRIX`. Run `--check` on each numeric export
and `--report` on the checked JSON. Name results with prefix
`group-index-batch-768-2x8-seed43` and suffixes `-clip` and `-power`.

With both seeds' power exports pinned, run
`python3 -BS -m scripts.openbind.profiling.index16_tails` offline. Save stdout
as `group-index-batch-768-2x8-tails.md`. Check that each p95 matches the
original summary. The sliding windows sum each rank's own elapsed times before
taking the maximum. They are a diagnostic for uneven rank timing boundaries.

Stage a single checkpoint comparison from the validated timing receipt.

```bash
python3 -BS -m scripts.openbind.profiling.index16_seed_quality "$EMPTY_DIR" repeat-ay26zoDj "$TIMING"
```

From that directory use `bash scripts/openbind/profiling/index16_seed_quality.sh`
with `dry`, then `check`, then `submit`, each followed by `repeat-ay26zoDj` and the
idle worker. Confirm one H100 and a 39-minute cap. After successful accounting
and ten evaluations use `read repeat-ay26zoDj "$EVAL_DIR" "$JOB"`. Verify the
step-400 panels, 9891 evidence and training IDs with `index16_seed_quality.validate`
before saving `group-index-batch-768-2x8-seed43-quality.json`.
The recorded readback arguments were `read repeat-ay26zoDj zip-eval-nXmjU4RG 9927`.

### Time indexing on two nodes

Use the [five-update check](#check-indexing-on-two-nodes) before timing.
The pinned comparison takes 9367/9368 and 9887 as references. Both arms
keep depth 8, background input delivery, the same compiled loss and the
standard optimizer. Only the trial applies the batched indexing patch.
The numerical observer is absent from both timed paths.

```bash
python3 -BS -m scripts.openbind.profiling.index16_pair_launch "$FIRST_WORKER" "$SECOND_WORKER"
```

The default is a local rehearsal. Confirm the two workers are idle and
check the live queue before using `--check`, then `--submit`. Expect two
jobs on those same workers. Each uses 16 H100s for at most 75 minutes.
The second job depends on a successful control. Verify the submission
ledger, plan, helper and patch hashes, placements, verification markers
and completed Slurm states before exporting results.

For `repeat-RPzKIkJA`, read the control before the indexed trial. In the
campaign run `PYTHONPATH=candidate/src python3 -BS - 9888 9889 < candidate/src/scripts/openbind/profiling/index16_pair.py`.
Pass stdout through local `python3 -BS -m scripts.openbind.profiling.index16_pair_check`.
Save the full-precision output as `group-index-batch-768-2x8-pair.json`.
Feed the local `paired_blocks.py` to the same campaign interpreter on stdin
using the same two job arguments. Pipe its output through the local checker
with `--blocks "$TIMING"` to obtain `group-index-batch-768-2x8-pair-blocks.json`.
Reconcile all records using `scorecard_allocations` before regenerating the
scorecard. Require all 3,200 draws and chunk heights, 102,400 compiled calls,
1,611,690 timed tokens, 16 replay matches and the 0/20 first dispatch counts.

For the clip and activity reports, use modules `index16_pair_clip` and
`index16_pair_power`. Pipe each module's local `--emit` into
`PYTHONPATH=candidate/src python3 -BS -` in the campaign. Check the power
matrix against the timing, block, node and counter totals using
`--candidate-digest` before binding its digest. Use `--check` on both
exports before saving the JSON, then `--report` on the verified records for
the Markdown. Use `group-index-batch-768-2x8` plus `-clip` or `-power`.

To compare the numerical differences with ordinary control variation, pipe
local `python3 -BS -m scripts.openbind.profiling.index16_variation --emit`
to `python3 -BS -` in the private parent profiling directory. This reads the
three campaigns for jobs 9551/9552, 9627/9628 and 9888/9889 with their
original helpers. Only the six aggregate comparisons leave the stage.
Pass that output through the local module with `--check`, save as
`group-index-batch-768-2x8-variation.json`, then use `--report` on the
checked JSON. The original 16 replay files per job must still be available.
The archived digests are fixed for this comparison.

For the panel stage a fresh private evaluation from the local checkout.

```bash
python3 -BS -m scripts.openbind.profiling.index16_pair_quality "$EMPTY_DIR" repeat-RPzKIkJA "$TIMING"
```

Inside that directory use `bash scripts/openbind/profiling/index16_pair_quality.sh`
with `dry`, `check` and `submit`, each followed by the campaign name and one
idle worker. Verify the one-H100 39-minute limit. After all ten evaluations
finish, use `read repeat-RPzKIkJA "$EVAL_DIR" "$JOB"`. Validate both step-400
checkpoint identities, the full panel and its timing roles before saving
`group-index-batch-768-2x8-quality.json` and refreshing the scorecard.
For the recorded evaluation use `read repeat-RPzKIkJA zip-eval-C9z1y7b0 9890`.
Finally run `python3 -BS -m scripts.openbind.profiling.index16_transfer`
locally and save the Markdown beside the receipts as
`group-index-batch-768-2x8-transfer.md` after both seeds have complete panels
and Slurm times. This compares the five indexing trials, sums elapsed seconds
on two hosts and checks each trial against earlier controls on the same seed.

### Check batched indexing activity by recycle count

No GPU job is needed. For seed 42 use `repeat-3hMdWFoA` with 9725 and 9726.
For seed 43 use `repeat-86pcNKOy` with 9783 and 9784. Run
`python3 -BS -m scripts.openbind.profiling.index_batch_power --seed "$SEED" --emit`
locally. Pipe into `PYTHONPATH=candidate/src python3 -BS -` inside the
corresponding campaign, then through the local module with
`--seed "$SEED" --check`. The export contains per-update board metrics
without board IDs. Compare with `group-index-batch-768-power.json` or
`group-index-batch-768-seed43-power.json`. The reader checks the timing,
energy, activity and sensor counts as well as all 15-update blocks.
Run the module with `--report` to regenerate `group-index-batch-768-power.md`.

### Repeat batched indexing on training seed 43

Use the same one-node placement and optimizer as 9725 and 9726. Rehearse
`python3 -BS -m scripts.openbind.profiling.index_batch_seed dry "$WORKER"`.
Use `check` then `submit` for a fresh comparison only after confirming
the first timing pair and panel 9731. The launcher requires parent 9662,
audits 9634 and 9635, the earlier dispatch and prefix checks and eight idle
H100s. Each arm has one hour. The trial depends on successful verification
of the control. Rank zero counts the input groups, completed outer calls and
successful splits within the first batch on each arm. The seed-43 first
draw must have 12 groups, one complete call and 24 splits on both paths.
The trial must also record 24 ordered splits and 12 successful batch checks.
Fail at batch end on any mismatch. Seed 42 retains its 8/4 checks. The
original 9744 run failed its final verification because the old reader used
the seed-42 counts. Exclude that pair from the scorecard.

After both jobs complete, read the anonymous timing record in the campaign
using `PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.stack_index_seed_pair "$CONTROL" "$INDEX"`.
Validate the export locally with
`index_batch_pair.validate(data, (control, index), seed43=True)`.
The control supplies the input order. Job 9310 supplies the dispatch and
learning rate reference. Require 820,614 timed valid tokens, all 1,600 draws
and heights and all eight endpoint replay records. Save as
`group-index-batch-768-seed43-pair.json`. Recheck blocks and allocations
as above. Use `stack_clip_check index43` for the separate clipping check.

Pass `--seed43` to the local `index_batch_quality` staging command above.
The same shell commands verify the guard files and use the original
evaluation schedule. Save the validated scores under
`group-index-batch-768-seed43-quality.json` and rerun `stack_repeats`.

### Time the auxiliary embedding boundary on all eight ranks

```bash
python3 -BS scripts/openbind/profiling/rerun.py --candidate-phases \
  --threaded-receive --aux-queue --experiment stack-compile \
  --candidate-backend turbo --shared-prefetch 8 --turbo-runtime 8399 \
  --crop 768 --node "$WORKER"
```

This local rehearsal uses the compiled receiver setup. Repeat with `--check` before `--submit` on an idle worker. The 25-minute cap covers one 44-update prefix, recording updates 221–244. Only the two new clock spans change. Verify the original 9310 dispatch, draw order, receiver deliveries, clock calibration and nested span order. From the campaign root, run `PYTHONPATH=candidate/src python3 -BS -m scripts.openbind.profiling.aux_queue_clock JOB`. Save the verified numeric summary. Compare host and calibrated stream arrivals. Subtract the smaller of the outstanding stream delay and the following host interval independently for each rank, then select the latest adjusted arrival. A second estimate also caps the removable time at the interval before the following host call starts. Each estimate ignores contention, synchronization dependencies and implementation overhead.

### Check the paired endpoints and recurrence of clipping

After the archived 9518/9519 or 9573/9574 training pair is verified, rehearse respectively with `bash scripts/openbind/profiling/stack_adds_quality.sh dry repeat-YYSOKNYM "$WORKER"` or `bash scripts/openbind/profiling/stack_joint_quality.sh dry repeat-zFI9jDEl "$WORKER"`. Run the same command with `check` before `submit`. Each uses at most one H100 for 39 minutes. Require both checkpoint hashes, ten evaluations on the same five seeds and the complete training and dispatch checks. The five seeds probe evaluator variation on a fixed pair of checkpoints.

For retention the reverse panel uses `bash scripts/openbind/profiling/zip_suffix_quality.sh dry repeat-2mTT7rwC "$WORKER" --scheduled-reverse`. Pass `--include-reverse` to the archived retention variation reader on stdin at the stage root to include 9570/9569 after both jobs complete. Verify the original ten job rows and first five pair deltas against the existing export. The two new fields count intersections across identical update and rank positions. Treat rare clips in stock replays as part of the uncertainty.

### Compare warm stock restart with the guarded restart

Use `bash scripts/openbind/profiling/rank_clock.sh dry "$WORKER" --restart-recheck` then `check` before `submit`. A single 20-minute allocation uses the verified 8034 parent and runtime 8399 on eight H100s. Allow room for three private checkpoints. The sequence is stock, guarded restart, then stock again in a fresh output directory. All three checkpoint comparisons follow the final verification marker. Recheck `source.sha256`, `verified`, and `output.sha256`, then use the staged rank clock reader exactly as for `--restart`. Require the same initial state, random streams, constructor order and draws. Compare through-verification time and subtract the five-update wall time to isolate the overhead estimate. Keep optimizer and endpoint deltas visible.

### Check whether queued work can overlap a host call

```bash
python3 -BS scripts/openbind/profiling/rerun.py --candidate-smoke --aux-overlap \
  --experiment stack-compile --candidate-backend turbo --shared-prefetch 8 \
  --turbo-runtime 8399 --crop 768 --node "$WORKER"
```

This diagnostic follows 9575. Use `--check` before `--submit`. Limit to one idle eight-H100 worker for 15 minutes. Record readiness immediately before the auxiliary embedding, issue one duplicate no-grad call after submission of that embedding and join the private stream at the ordinary call site. Only the normal serial results enter training. Require 40 exact comparisons, identical random states, no fallbacks, no allocator retries and at least 8 GiB outside the allocator reservation. This is a five-update smoke with synchronous input delivery. Keep the 44-update receiver clock separate.

After successful Slurm completion, from the campaign directory feed `aux_overlap_report.py` on stdin to `PYTHONPATH=candidate/src python3 -BS - "$JOB"`. Recompute the summary locally with `aux_overlap_report.summarize(job, report["per_rank_update"])`. Check host time including contention against the serial reference. Event intersections can include idle GPU time. Never convert an intersection directly to a throughput gain.

### Repeat checks for the new matched pairs

Run `python3 -BS -m scripts.openbind.profiling.zip_gc_endpoints` from the repository root to regenerate `zip-gc-endpoints.md`. Keep each job order and its own control together. A pending panel has no quality delta. Compare the five selection differences and the range of means when omitting each evaluator seed. This range checks sensitivity within a training run.

For 9588/9589 run `bash scripts/openbind/profiling/stack_adds_quality.sh dry repeat-AoONs8T5 "$WORKER" --receiver-loop`. For the two-host depth experiment use `bash scripts/openbind/profiling/zip16_depth_quality.sh dry "$CAMPAIGN" "$WORKER" "$D16_JOB" "$D12_JOB"`. After successful training replace `dry` by `check`, then `submit` on an idle worker. Each panel evaluates two checkpoints on one H100 with a 39-minute cap. Confirm the staged driver and per-run manifest before collecting numerical results. Depth deltas are depth 16 minus depth 12 even though 16 ran first.

To quantify clipping across the same six runs as the power chart, use the following read-only comparison with a new destination file.

```bash
set -eo pipefail
reader=scripts.openbind.profiling.stack_receiver_variation
python3 -BS -m "$reader" --emit |
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" \
      "cd '$OF3_STAGE' && PYTHONPATH=profiling/repeat-YYSOKNYM/candidate/src python3 -BS -" |
    python3 -BS -m "$reader" --validate > "$OUTPUT"
```

The 15 pair comparisons share checkpoints and sample positions. Treat the observed range as descriptive. Check capped and raw gradient norms separately and keep rare clipped cases in the main estimate.

For the head-major layout comparison, use `--emit --head` and `--validate --head` with `repeat-SW3UlWB1/candidate/src`. Save the result separately as `stack-variation-768-head.json`. Controls 9358, 9459, 9490, 9518 and 9543 used background delivery with the standard optimizer. Only 9543 used the same boards as 9544. Check the largest preclip difference against the ten overlapping control pairs and inspect how that draw changes the signed mean.

For the optimizer and ordered-addition comparison, use `--emit --receiver-loop` and `--validate --receiver-loop` with `repeat-AoONs8T5/candidate/src`. Use a new output file. Retain the six-run result as `stack-variation-768-receiver.json` alongside `stack-loop-adds-768-pair.json` for local verification. The comparison uses three delivered controls with the batched optimizer, jobs 9390, 9491 and 9588. Job 9491 ran on different GPUs. Compare the 9588 → 9589 change against the three overlapping control pairs.

For the combined attention kernels, use `--emit --joint` and `--validate --joint` with `repeat-zFI9jDEl/candidate/src`. Save as `stack-variation-768-joint.json`. The six controls add 9573 to the five used for the head-major test. Only 9573 uses the same boards as 9574. Reconcile the old control distances against the head-major report.

### Check clipping overlap on the later 768-token pairs

After the timing pair is verified locally, use the commands below with
`CASE=triangle` for 9714/9715 or `CASE=index` for 9725/9726. Pipe the first
command into `PYTHONPATH=candidate/src python3 -BS -` at the root of the
corresponding verified campaign. Pipe the result to the second command
locally. Save its output as `tpf-tri-768-clip.json` or
`group-index-batch-768-clip.json`. Supply that file on stdin to the third
command to regenerate the adjacent Markdown.

```bash
python3 -BS -m scripts.openbind.profiling.stack_clip_check "$CASE" --emit
python3 -BS -m scripts.openbind.profiling.stack_clip_check "$CASE" --check
python3 -BS -m scripts.openbind.profiling.stack_clip_check "$CASE" --report
```

The reader verifies the staged plan, helper manifest, timing reader, complete
timing result and both scalar summaries. It exports only aggregate distances
and overlap counts. The report reuses the six standard optimizer controls from
the attention comparison above. Their 15 distances share endpoints.

For the six-run power check that includes 9588/9589, use a new output path and keep the original power report and matched pair receipts in the results directory.

```bash
set -eo pipefail
reader=scripts.openbind.profiling.stack_power_adds
python3 -BS -m "$reader" --emit |
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" \
    "cd '$OF3_STAGE' && PYTHONPATH=profiling/repeat-AoONs8T5/candidate/src python3 -BS -" |
    python3 -BS -m "$reader" --validate > "$OUTPUT"
```

For a sample fraction pool the raw counts. For a balanced contrast give every board and update equal weight. Counter watts use joules divided by duration, whereas the gauge integral uses the adjacent samples at the edges. The separate placement in 9491 is context only. Pair boards only within one placement.

For [workload height and power](../../../docs/research/profiling/hopper-20261225/stack-power-768-height.md) use the same pipeline with `reader=scripts.openbind.profiling.stack_power_height`, `repeat-Lga1wyV4/candidate/src` and a fresh output. This checks all 1,600 heights and the exact board order against 9358 on seven runs. Validation compares every sensor window from the five earlier runs with the archived matrices and reconciles both new runs with the softmax receipts. Only the anonymous matrices and heights are retained locally. Run `python3 -BS -m scripts.openbind.profiling.stack_power_height` to render the report offline. Omitting one board at a time tests dependence on a single device. Assignment stayed fixed across runs.

For [energy by sync interval](../../../docs/research/profiling/hopper-20261225/stack-power-768-sync.md) run `python3 -BS -m scripts.openbind.profiling.stack_power_sync --emit`. Stream the generated code to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the campaign directory for 9333 (`repeat-C102lSFb`) or 9349 (`repeat-Xiuah8FE`). Pass its output into `python3 -BS -m scripts.openbind.profiling.stack_power_sync --validate "$JOB"` locally. Require agreement with the arrival, phase, sensor and shape evidence before comparing slopes. Keep the final optimizer tail separate. Running the module with no arguments reads both archives offline.

### Measure occupied tiles in the 768-token phase probe

Rehearse with `python3 -BS -m scripts.openbind.profiling.tile_probe "$WORKER"`. Use `--check` and then `--submit` on an idle eight-H100 worker with no pending reservation. The 25-minute diagnostic runs 44 updates of the original compiled workload in a private checkout. Only the launcher and tracing helpers change. It adds one aggregate count transfer and RNG checks per update. Exclude those clocks from speed comparisons. The observer counts occupied 16, 32, 64 and 128-wide squares. Neither input values nor tile coordinates leave the worker.

After a successful Slurm exit on the requested eight GPUs, stream the output of `python3 -BS -m scripts.openbind.profiling.tile_probe --emit` to `PYTHONPATH=candidate/src python3 -BS - "$JOB"` in the private campaign. Pipe the resulting JSON into `python3 -BS -m scripts.openbind.profiling.tile_probe --validate "$JOB"` locally. Require 352 draws matching 9310, 11,264 compiled calls, fixed reference metadata and unchanged RNG around each observation. Check every height against the independent clean-run matrix.

Use `python3 -BS -m scripts.openbind.profiling.tile_probe --report 9667 < docs/research/profiling/hopper-20261225/stack-tiles-768-coverage.json` offline. It uses archived 9333 and 9349 arrival times and includes edge padding. All timing estimates assume the four measured kernels can skip work in proportion to tile area. They exclude the cost of identifying tiles. Any resulting candidate needs its own replay, gradient checks and clean matched timing.

Once the 9676 receipt is pinned, rehearse `bash scripts/openbind/profiling/zip_seed_compare.sh dry "$WORKER"`. Use `check` and then `submit` on the same idle worker. Both continuations have eight H100s for up to 45 minutes each, with control first. In the campaign root read both jobs with the staged `zip_receive.extract`. Keep its full unrounded JSON. Run `python3 -BS -m scripts.openbind.profiling.zip_seed_freeze_quality "$EMPTY" "$CAMPAIGN" "$TIMING"` with the campaign basename. In that new directory use `bash zip_freeze_quality.sh check "$CAMPAIGN" "$WORKER"`, then `submit` and finally `read "$CAMPAIGN" "$EVAL_DIR" "$JOB"` for the checked paired evaluation.

### Repeat the incremental 768-token softmax test

The one-node experiment reuses parent 9662 and the 9608 detached upstream check. That check used seed 42. Rehearse `python3 -BS -m scripts.openbind.profiling.stack_seed_softmax "$WORKER"` and use separate `--check` and `--submit` calls for two 60-minute arms. In the campaign root run the staged `stack_seed_pair` reader as for ordered additions. Feed its unrounded output to the local `stack_seed_softmax --validate "$FIRST" "$SECOND"`. Require 76,800 ordered calls in the first arm and 76,800 strided softmax calls plus 38,400 backwards in the second.

Build the evaluation with `python3 -BS -m scripts.openbind.profiling.stack_seed_softmax_quality "$EMPTY" "$CAMPAIGN" "$TIMING"` using a campaign basename and full-precision timing file. In that new tree, use `bash scripts/openbind/profiling/stack_seed_quality.sh check "$CAMPAIGN" "$WORKER"`, then `submit` and `read "$CAMPAIGN" "$EVAL_DIR" "$JOB"`. Require all five evaluation seeds and both checkpoint hashes.

### Recheck gradient clipping on the 768-token comparisons

Use the original completed two-arm campaign and its unrounded local timing JSON. Run `python3 -BS -m scripts.openbind.profiling.stack_clip_audit --emit FIRST` locally. Pipe that reader to `PYTHONPATH=candidate/src python3 -BS -` in the campaign root. Use 9588 and 9669 for ordered additions, 9625 and 9705 for incremental softmax when both endpoints are ready. Check the streamed JSON locally with `python3 -BS -m scripts.openbind.profiling.stack_clip_audit --check FIRST`. Replace the timing file's `-pair.json` suffix with `-clips.json` for this result. Retain only verified aggregates, the schedule digest and the numeric rows where at least one arm crosses the threshold.

Generate the comparison with `python3 -BS -m scripts.openbind.profiling.stack_clip_audit --report`. Each pair must match all draws including warmup. The first comparison also reproduces the earlier control study. Never align draws across training seeds.

For the independent two-node optimizer comparison, give `stack16_seed_quality` both prefix arguments from `stack16_seed_pair`, plus `--training "$TIMING" "profiling/$CAMPAIGN" "$WORKER"`. Pass the original training JSON. Default is a rehearsal. Use `--check` before `--submit`. Require all five evaluation seeds and both checkpoint hashes.
