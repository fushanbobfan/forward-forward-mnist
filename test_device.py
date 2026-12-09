"""Checks of chip.Device and of its use in ff.py.

    python test_device.py
"""
import torch

import chip
import ff
import mnist


def test_zero_device_changes_nothing():
    d = chip.Device()
    w = torch.randn(20, 30)
    assert d.read(w) is w
    v = w.clone()
    dw = torch.randn(20, 30)
    d.write(v, dw, d.w_max(20))
    assert torch.equal(v, w + dw)


def test_read_noise_is_fresh_and_unbiased():
    d = chip.Device(read=0.5)
    w = torch.full((200, 300), 2.0)
    a, b = d.read(w), d.read(w)
    assert not torch.equal(a, b)
    assert abs(float(a.mean()) - 2.0) < 0.02 and abs(float(a.std()) - 1.0) < 0.02


def test_write_noise_is_unbiased():
    d = chip.Device(write=1.0)
    w = torch.zeros(300, 300)
    d.write(w, torch.full((300, 300), 0.01), None)
    assert abs(float(w.mean()) - 0.01) < 0.0005 and abs(float(w.std()) - 0.01) < 0.0005


def test_soft_bounds():
    d = chip.Device(bound=10.0)
    w_max = d.w_max(100)
    assert abs(w_max - 1.0) < 1e-12
    w = torch.tensor([1.0, 1.0, 0.0, 0.0, -1.0, -1.0])
    d.write(w, torch.tensor([0.1, -0.1, 0.1, -0.1, 0.1, -0.1]), w_max)
    # At the upper bound a step up does nothing and a step down is doubled; at zero both are unchanged.
    assert torch.allclose(w, torch.tensor([1.0, 0.8, 0.1, -0.1, -0.8, -1.0]))
    w = torch.tensor([0.9])
    d.write(w, torch.tensor([5.0]), w_max)
    assert float(w) <= w_max


def test_zero_device_ff_matches_chip_only_bit_for_bit():
    torch.set_num_threads(4)
    x, y = mnist.load()["train"]
    nets = []
    for device in (None, chip.Device()):
        gen = torch.Generator().manual_seed(17)
        net = ff.FFNet([200, 200], dict(ff.DEFAULTS), gen)
        net.mult = chip.gains(1, 0.5, [w.shape for w in net.W])
        net.device = device
        with torch.no_grad():
            for k in range(20):
                net.train_batch(x[k * 100:(k + 1) * 100], y[k * 100:(k + 1) * 100], 1.0, gen)
        nets.append(net)
    a, b = nets
    assert all(torch.equal(p, q) for p, q in zip(a.W + a.b, b.W + b.b))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
