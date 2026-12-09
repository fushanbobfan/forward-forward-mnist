"""Checks of the simulated chip and of backprop's two backward rules on it.

    python test_chip.py
"""
import torch
from torch import nn

import bp
import chip


def test_zero_sigma_gains_are_exactly_one():
    for g in chip.gains(3, 0.0, [(784, 50), (50, 50)]):
        assert torch.equal(g, torch.ones_like(g))


def test_gains_fixed_per_chip():
    a = chip.gains(1, 0.5, [(20, 30)])[0]
    assert torch.equal(a, chip.gains(1, 0.5, [(20, 30)])[0])
    assert not torch.equal(a, chip.gains(2, 0.5, [(20, 30)])[0])


def test_aware_backward_is_the_exact_gradient():
    torch.manual_seed(0)
    x, w, b = torch.randn(8, 30), torch.randn(20, 30), torch.randn(20)
    gain = chip.gains(1, 0.5, [(30, 20)])[0].T.contiguous()
    gy = torch.randn(8, 20)
    xa, wa, ba = (t.clone().requires_grad_() for t in (x, w, b))
    nn.functional.linear(xa, wa * gain, ba).backward(gy)
    xc, wc, bc = (t.clone().requires_grad_() for t in (x, w, b))
    bp.ChipFn.apply(xc, wc, bc, gain, True).backward(gy)
    assert torch.allclose(xa.grad, xc.grad, atol=1e-5)
    assert torch.allclose(wa.grad, wc.grad, atol=1e-5)
    assert torch.allclose(ba.grad, bc.grad, atol=1e-5)


def test_nominal_backward_uses_the_stored_weights():
    torch.manual_seed(1)
    x, w, b = torch.randn(8, 30), torch.randn(20, 30), torch.randn(20)
    gain = chip.gains(1, 0.5, [(30, 20)])[0].T.contiguous()
    gy = torch.randn(8, 20)
    xc, wc, bc = (t.clone().requires_grad_() for t in (x, w, b))
    out = bp.ChipFn.apply(xc, wc, bc, gain, False)
    assert torch.allclose(out, nn.functional.linear(x, w * gain, b), atol=1e-5)
    out.backward(gy)
    assert torch.allclose(xc.grad, gy @ w, atol=1e-5)
    assert torch.allclose(wc.grad, gy.T @ x, atol=1e-5)


def test_zero_sigma_chip_net_equals_plain_net():
    x, y = torch.rand(64, 784), torch.randint(0, 10, (64,))
    nets = []
    for use_chip in (False, True):
        torch.manual_seed(5)
        if use_chip:
            gains = chip.gains(1, 0.0, [(784, 40), (40, 40)])
            model = bp.build_chip([40, 40], gains, aware=False)
        else:
            model = bp.build([40, 40])
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        nets.append((model(x).detach(), [p.grad.clone() for p in model.parameters()]))
    (o1, g1), (o2, g2) = nets
    assert torch.equal(o1, o2)
    assert all(torch.equal(a, b) for a, b in zip(g1, g2))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
