"""One synthetic 768-token comparison after loading both restored extensions."""


def check_loaded(torch, builder, modules):
    """Run the numerical part of the joint probe inside a private worker.

    This function is copied verbatim into the worker. The caller has already
    loaded both verified artifacts and selected the single visible device.
    """
    from inspect import isbuiltin
    from types import SimpleNamespace

    from turbopairformer import _trimul as op

    def check(ok):
        if not ok:
            raise ValueError("Invalid restored triangle projection execution")

    out = builder.out
    protocol = builder.joint.PROTOCOL
    check(
        torch.cuda.device_count() == 1
        and (protocol["crop"], protocol["width"]) == (768, 128)
        and builder.sr.digest(op.__file__) == out.PYTHON
        and type(modules) is tuple
        and len(modules) == 2
        and modules[0] is not modules[1]
    )
    wheel = op._get_ext()
    check(builder.sr.digest(wheel.__file__) == out.WHEEL)
    calls = []

    def entry(module, name):
        native = getattr(module, name, None)
        stock = getattr(wheel, name, None)
        check(
            module is not wheel
            and native is not stock
            and isbuiltin(native)
            and isbuiltin(stock)
            and native.__name__ == stock.__name__ == name
        )

        def counted(*args, **kwargs):
            result = native(*args, **kwargs)
            calls.append(name)
            return result

        return counted

    restored = SimpleNamespace(
        trimul_in_fwd=entry(modules[0], "trimul_in_fwd"),
        trimul_out_fwd=entry(modules[1], "trimul_out_fwd"),
    )
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    values, dy = out.inputs(torch)
    inputs = (*values, dy)
    check(len(inputs) == 13 and values[0].shape == dy.shape == (1, 768, 768, 128))

    def versions():
        return [(t.data_ptr(), t._version) for t in inputs]

    before = versions()
    copies = [t.clone() for t in inputs]

    def backward(state):
        grads = op._trimul_backward_impl(wheel, dy, *state[1:])
        check(
            isinstance(grads, (list, tuple))
            and len(grads) == 13
            and grads[1] is None
            and grads[-1] is None
        )
        return (grads[0], *grads[2:-1])

    def forward_state(module, outgoing, save):
        state = op._trimul_forward_impl(module, *values, outgoing, save)
        check(
            isinstance(state, (tuple, list))
            and len(state) == 5
            and isinstance(state[1], (tuple, list))
            and len(state[1]) == 21
        )
        return state

    def compare(actual, expected):
        check(all(isinstance(t, torch.Tensor) for t in (*actual, *expected)))
        out.equal_bits(torch, actual, expected)
        return len(actual)

    forward = inference = backward_checks = saved = gradients = 0
    for outgoing in (False, True):
        for save in (True, False):
            ref = forward_state(wheel, outgoing, save)
            trial = forward_state(restored, outgoing, save)
            check(
                calls[-2:] == ["trimul_in_fwd", "trimul_out_fwd"]
                and len(calls) == 2 * (forward + 1)
                and trial[2:] == ref[2:]
            )
            forward += compare((trial[0],), (ref[0],))
            # Inference includes empty placeholders for unsaved intermediates.
            saved += compare(trial[1], ref[1])
            if save:
                expected = backward(ref)
                gradients += compare(backward(trial), expected)
                backward_checks += 1
                del expected
            else:
                inference += 1
            del trial, ref

    check(before == versions())
    checked_inputs = compare(inputs, copies)
    torch.cuda.synchronize()
    check(
        torch.equal(cpu, torch.get_rng_state())
        and torch.equal(gpu, torch.cuda.get_rng_state())
    )
    return dict(
        orientations=2,
        forward=forward,
        inference=inference,
        backward=backward_checks,
        input_calls=calls.count("trimul_in_fwd"),
        output_calls=calls.count("trimul_out_fwd"),
        output_tensors=forward,
        saved_tensors=saved,
        gradients=gradients,
        input_tensors=checked_inputs,
        rng_checks=2,
    )
