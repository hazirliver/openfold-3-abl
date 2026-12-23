# Did my change make training faster?

Use a full checkout of the profiling branch with Python 3.12, Git, Bash and SSH access to the existing verified Soperator stage. The stage supplies the runtime, data, audits and checkpoint. Set `OF3_HOST` to your SSH destination and `OF3_STAGE` to the absolute private directory containing `pilot.env`. Keep both out of Git.

[Original S02 result](../../../docs/research/profiling/h100-20261223/results/S02.md) · [Other runs](../../../docs/research/profiling/h100-20261223/RUNS.md) · [How the launcher works](README.md)

## Try S02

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

## Which batch script runs?

[launch.sh](launch.sh) adapts [pilot.sbatch](../pilot.sbatch) for each job. The [rank script](rank.sh) runs the Nsight command. To read the exact script Slurm received, run this inside the printed experiment directory on the cluster.

```bash
cat "$(tail -1 candidate/plan/S02)/job"
```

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
