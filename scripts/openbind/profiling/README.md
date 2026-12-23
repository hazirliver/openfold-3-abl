# Rebuild the H100 profiling reports

From the repository root, use Python 3.12 with no extra dependencies for the offline analysis.

```sh
python3 scripts/openbind/profiling/rebuild.py
PYTHONPATH=. python3 -m unittest discover -s scripts/openbind/profiling -p '*test*.py'
```

The [study](../../../docs/research/profiling/h100-20261223/README.md) includes the inputs and outputs. The build uses sanitized measurements and checks the independent calculations. The packaged HTML includes the charts, flamegraph data and counter rows. To regenerate the PDF and PNG collection with PyMuPDF installed, run the following command.

```sh
python3 scripts/openbind/profiling/briefing.py docs/research/profiling/h100-20261223/visuals
```

The counters and trace extractors document how the measurements were obtained. The original capture commands in the result notes describe the private experiment and depend on its runtime, training data, checkpoint, helper scripts and Slurm configuration. This public bundle supports offline analysis. It excludes private infrastructure, native traces, tensors, weights and training inputs. Parent references in the pilot summary use one consistent public alias. The private archive digest is a verification receipt.
