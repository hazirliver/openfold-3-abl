"""One timing update with the unmodified dense gate kernel and metadata checks.

Uses the same source-locked bindings as the diagnostic. No numerical reference,
saved-tensor inspection, RNG snapshot or device synchronization is performed.
"""

if __package__:
    from scripts.openbind.profiling import gate_trial as trial
else:
    import gate_trial as trial


def validate(payload, crop=768):
    """Require the timing counts, excluding diagnostic receipts."""
    trial._require(type(crop) is int and crop == 768, "crop")
    return trial._validate(payload, crop, shadow=False)


class _Timing(trial._Scope):
    def _watch(self, site, node):
        trial._require(type(node) is self.op._Gate._backward_cls, "autograd route")

        def after(inputs, outputs):
            trial._require(len(inputs) == 2 and len(outputs) == 1, "backward arity")
            self._grad(site, outputs[0], *inputs)

        self.hooks.callback(node.register_hook(after).remove)

    def _step(self, site, phase, layer, x):
        a, b, pair = self._project(layer, x, phase)
        y = self.op.gate_bf16(a, b)
        self._output(site, phase, pair, y)
        if phase == "forward":
            self._watch(site, y.grad_fn)
        return y

    def close(self):
        try:
            return self._finish(shadow=False)
        finally:
            self.remove()


def install(model, crop=768):
    """Bind before a single update, close after backward, remove on abort."""
    return trial._live(model, crop, _Timing)
