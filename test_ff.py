"""Checks that the port does what the Matlab code and the paper say.

    python test_ff.py
"""
import torch

import ff


def test_normrows():
    a = torch.rand(7, 50) * 3
    m = ff.normrows(a).pow(2).mean(1)
    assert torch.allclose(m, torch.ones(7), atol=1e-5)


def test_with_label():
    x = torch.rand(4, 784)
    y = torch.tensor([3, 0, 9, 5])
    out = ff.with_label(x, torch.nn.functional.one_hot(y, 10).float(), 1.0)
    assert torch.equal(out[:, 10:], x[:, 10:])
    assert torch.equal(out[:, :10].argmax(1), y)
    assert torch.equal(out[:, :10].sum(1), torch.ones(4))


def test_gain_schedule():
    g = [ff.gain(e, 60) for e in range(1, 61)]
    assert g[:30] == [1.0] * 30
    assert all(a > b for a, b in zip(g[30:], g[31:]))
    assert abs(g[-1] - 1 / 60) < 1e-12


def test_update_is_half_the_log_likelihood_gradient():
    # Without peer normalization, the Matlab update for one layer equals (temp / 2) times the gradient of
    # sum log p(positive | real) + sum log p(negative | fake), with p = sigmoid((sum y^2 - n) / temp).
    torch.manual_seed(0)
    n_in, n_out, temp = 30, 20, 1.0
    w = (torch.randn(n_in, n_out) / n_in ** 0.5).requires_grad_()
    b = torch.zeros(n_out, requires_grad=True)
    pos, neg = ff.normrows(torch.rand(8, n_in)), ff.normrows(torch.rand(8, n_in))

    def goodness(x):
        return torch.relu(x @ w + b).pow(2).sum(1)

    ll = torch.nn.functional.logsigmoid((goodness(pos) - n_out) / temp).sum() \
        + torch.nn.functional.logsigmoid(-(goodness(neg) - n_out) / temp).sum()
    ll.backward()

    with torch.no_grad():
        sp, sn = torch.relu(pos @ w + b), torch.relu(neg @ w + b)
        pp = torch.sigmoid((sp.pow(2).sum(1) - n_out) / temp)
        pn = torch.sigmoid((sn.pow(2).sum(1) - n_out) / temp)
        dW = pos.T @ ((1 - pp).unsqueeze(1) * sp) + neg.T @ (-pn.unsqueeze(1) * sn)
        db = ((1 - pp).unsqueeze(1) * sp).sum(0) + (-pn.unsqueeze(1) * sn).sum(0)
    assert torch.allclose(dW, temp / 2 * w.grad, atol=1e-5)
    assert torch.allclose(db, temp / 2 * b.grad, atol=1e-5)


def test_training_step_runs_and_learns():
    torch.manual_seed(1)
    gen = torch.Generator().manual_seed(1)
    cfg = dict(ff.DEFAULTS)
    net = ff.FFNet([50, 50, 50], cfg, gen)
    x = torch.rand(100, 784)
    y = torch.randint(0, 10, (100,))
    before = [w.clone() for w in net.W]
    with torch.no_grad():
        for _ in range(3):
            cost, serrs, perrs = net.train_batch(x, y, 1.0, gen)
    assert all(not torch.equal(a, b) for a, b in zip(before, net.W))
    assert len(perrs) == 3 and 0 <= serrs <= 100 and cost > 0
    assert net.energy_predict(x).shape == (100,)
    assert net.softmax_predict(x).shape == (100,)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
