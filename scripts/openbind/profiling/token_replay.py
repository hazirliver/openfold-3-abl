"""Check the real 20-step sampler against transformer graph replay on 768.

Only called by the shadow sampler. No candidate tensor enters training.
"""

from unittest.mock import patch

from scripts.openbind.profiling.graph_depth import require
from scripts.openbind.profiling.sampler_probe import compare, exact, versions


class TokenReplay:
    tensors = ("a", "s", "z", "mask")

    def __init__(self, sampler):
        self.module = sampler.diffusion_module.diffusion_transformer
        self.call = self.module.forward
        self.cache = None
        self.key = None
        self.count = 0

    def replay(self, **kwargs):
        import torch

        inputs = {k: kwargs[k] for k in self.tensors}
        flags = {k: v for k, v in kwargs.items() if k not in inputs}
        require(
            not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()
            and all(x.is_cuda for x in inputs.values())
            and all(v is None or type(v) is bool for v in flags.values()),
            "Expected fixed inputs for no-grad rollout",
        )
        key = (
            tuple((x.device, x.shape, x.stride(), x.dtype) for x in inputs.values()),
            tuple(sorted(flags.items())),
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            torch.cuda.current_stream().cuda_stream,
            tuple(
                t.data_ptr()
                for t in (*self.module.parameters(), *self.module.buffers())
            ),
        )
        if self.cache is None:
            self.key = key
            self.cache = {k: x.clone() for k, x in inputs.items()}
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.call(**self.cache, **flags)
            side.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.output = self.call(**self.cache, **flags)
        else:
            require(key == self.key, "Recapture would be required")
            for k, x in inputs.items():
                self.cache[k].copy_(x)
        self.graph.replay()
        result = self.output.clone()
        if self.check:
            require(exact(result, self.call(**kwargs)), "Changed transformer output")
        self.count += 1
        return result

    def rollout(self, probe, sampler, data, start, end, output):
        import torch

        version = versions(sampler, data)
        row = {}
        for label in (
            "check",
            *(("graph", "eager") if len(probe.rows) % 2 else ("eager", "graph")),
        ):
            start.restore(probe.model)
            self.count = 0
            self.check = label == "check"
            begin, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            method = self.call if label == "eager" else self.replay
            with patch.object(self.module, "forward", method):
                begin.record()
                result = probe.stock(**data)
                stop.record()
            stop.synchronize()
            end.check(probe.model)
            require(versions(sampler, data) == version, "Replay modified inputs")
            row[label] = dict(
                ms=begin.elapsed_time(stop), calls=self.count, **compare(output, result)
            )
            del result
        return row
