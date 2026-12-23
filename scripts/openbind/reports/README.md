# Build the charts and reports

[Published study](../../../docs/research/profiling/h100-20261223/) · [Run training](../profiling/RERUN.md) · [All tools](../)

## Rebuild the H100 profiling reports offline

From the repository root, use Python 3.12 with no extra dependencies for the offline analysis.

```sh
python3 scripts/openbind/profiling/rebuild.py
for folder in profiling analysis reports; do
    PYTHONPATH=. python3 -m unittest discover -s "scripts/openbind/$folder" -p 'test_*.py' || exit 1
done
```

The [study](../../../docs/research/profiling/h100-20261223/README.md) includes the inputs and outputs. The build uses sanitized measurements and checks the independent calculations. The packaged HTML includes the charts, flamegraph data and counter rows. To regenerate the PDF and PNG collection with Matplotlib and NumPy installed, run the following command.

```sh
python3 scripts/openbind/reports/briefing.py
python3 scripts/openbind/profiling/rebuild.py
```

The counters and trace extractors document how the measurements were obtained. The original capture commands in the result notes describe the private experiment and depend on its runtime, training data, checkpoint, helper scripts and Slurm configuration. This public bundle supports offline analysis. It excludes private infrastructure, native traces, tensors, weights and training inputs. Parent references in the pilot summary use one consistent public alias. The private archive digest is a verification receipt.

The guide uses the committed chart files for dependency-free rebuilds. The figure build used Matplotlib 3.11.2. To refresh the standalone SVGs, run `python3 scripts/openbind/reports/stacks.py /path/to/flamegraph.pl` with [Brendan Gregg’s FlameGraph](https://github.com/brendangregg/FlameGraph) and Perl before rebuilding. The renderer used here has SHA-256 `088f82e6848a4f12a56e1e8e8170ee6761fccf12e5615cd64630f6b087c99ea7`. All exported frames are retained. The Speedscope files are aggregated samples, so use the left-heavy view. Sample order has no chronological meaning.

## GPU profiles

The [GPU guide](../../../docs/research/profiling/h100-20261223/gpu.md) explains the controls. The offline builder checks every Nsight window against the original exports. It verifies wall time, summed work and the union of device activity to the nanosecond. It also checks the folded stacks and Speedscope weights against all eight profiles.

To regenerate the standard bundle with the same FlameGraph renderer or redraw the timeline with Matplotlib and NumPy, run these commands before rebuilding.

```sh
python3 scripts/openbind/reports/gpu_views.py /path/to/flamegraph.pl
python3 scripts/openbind/reports/gpu_plot.py
```

The archived Nsight SQLite and PyTorch Chrome traces remain private. The extractor accepts one original file per invocation in a separate private working directory. It assumes the original campaign directory names and infers each Nsight case from the backend, rank and update numbers. Review the exported symbols and model labels before release.

Times in exports/gpu are nanoseconds. Stacks store a frame list and summed duration. Bins record the time covered by any GPU activity, non-NCCL kernels, NCCL, memory operations and host input waits in that order. Each launch example gives the bin number, stack index, CUDA API entry, device start and clipped duration of the longest linked event starting in that bin. Times are relative to the update boundary. Submission can precede the boundary. The PyTorch profile contains only aggregated kernel paths.
