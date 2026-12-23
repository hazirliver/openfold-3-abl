# CUPTI activity capture

The build commands below require the private campaign files `cupti.cpp` and `cupti.py`. The public branch includes the [activity extractor](../analysis/cupti_extract.py) and [recorded results](../../../docs/research/profiling/h100-20261223/reports/cupti.md).

Compile and smoke-test on an allocated GPU worker with the pinned runtime activated and a new private output directory. Keep these files on the private stage. The library uses the [NVIDIA CUPTI 13.0 Activity API](https://docs.nvidia.com/cupti/13.0.0/api/group__CUPTI__ACTIVITY__API.html). It checks the installed API version against its headers. CUDA 13.0 uses Kernel10, Memcpy6 and Memset4 records.

```bash
set -eu
umask 077
d=scripts/openbind/profiling
g++ -O2 -std=c++17 -fPIC -shared -I/usr/local/cuda/include \
  -I/usr/local/cuda/extras/CUPTI/include "$d/cupti.cpp" \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcupti -o "$C/cupti.so"
python "$d/cupti.py" smoke "$C/cupti.so" "$out"
```

Use a dedicated process and one capture per rank. Initialize `Capture(out,library_path).start()` after warmup, call `push(tag)` and `pop()` in a try/finally on the launching thread, then `stop()`. Use tags such as `u236/r0/c2/grad/template`. Stop synchronizes the selected GPU and flushes pending activities. Count that disturbance when comparing with unprofiled controls. Child threads do not inherit external correlation IDs. A capture may have untagged records from those threads or launches outside marker scopes. Missing correlation never implies zero work.

## Files and schema

* `buffers.bin` stores a little-endian uint64 payload length followed by each original activity buffer. Pointer values in raw records are process-local. The collector resolves names before releasing the buffer. It limits saved payload to 2 GiB, counts further buffers as truncated, and makes the capture incomplete on any truncation.
* `symbols.tsv` maps kernel ID to name and `phases.json` maps external ID to tag.
* `activity.tsv` uses the schema below. Times are CUPTI nanoseconds. Record order can differ from execution order. Correlations are local to a single process and capture.

| Code | Fields after code |
| --- | --- |
| V | API version, build API version, build CUDA version |
| R, D | runtime or driver correlation ID, start, end, callback ID, thread, process, return value |
| X | correlation ID, external ID |
| K | correlation ID, start, end, device, context, stream, symbol ID, grid x y z, block x y z |
| C | correlation ID, start, end, device, context, stream, bytes, copy kind, runtime correlation ID |
| M | correlation ID, start, end, device, context, stream, bytes, value |
| U | unexpected record kind |
| Z | nonempty buffers, payload bytes, drops reported by CUPTI, truncated buffers, parse or drop query errors, flush or I/O failure |

## Offline verification

```bash
python3 scripts/openbind/profiling/cupti_test.py
python3 scripts/openbind/analysis/cupti_extract.py "$out" > "$out/summary.json"
```

Read `complete` as a check of raw buffer byte count, status and timestamp validity. Check joined and tagged coverage separately against K + C + M. Compare per-step counts only for the same rank, update, marker coverage and capture boundaries. The extractor joins an activity to a runtime or driver invocation by correlation ID, using the extra runtime ID for copies. It preserves stream counts by device, context and stream. API records do not themselves identify the stream or context. Latencies measure GPU start minus API **entry** in nanoseconds, including API call time and queued dependencies. Never add runtime and driver distributions or use them as exposed wall time. The smoke test expects a kernel, one device-to-host copy of at least 1 MiB, correlation coverage and at least one external phase tag.
