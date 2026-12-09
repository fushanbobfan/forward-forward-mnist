"""A simulated analog chip for the in-situ experiments (Hinton 2022, Section 9).

Every hidden weight is stored with a fixed gain error that the learner never sees:
w_eff = w * (1 + sigma * eps), eps ~ N(0, 1), drawn once per chip. The learner writes w and measures
the chip's activities; the softmax or output layer and all biases are digital and exact.

`Device` adds cycle-to-cycle effects on top of the fixed gains:
- read noise: every forward pass reads w_eff * (1 + read * xi) with fresh xi ~ N(0, 1);
- write noise: every intended change dw is written as dw * (1 + write * xi) with fresh xi;
- soft bounds: a change towards the bound +-w_max shrinks in proportion to how close the weight already
  is, dw * (1 - w / w_max) going up and dw * (1 + w / w_max) going down, so updates are asymmetric and
  depend on the weight; weights are kept within [-w_max, w_max]. w_max = bound / sqrt(fan_in).
With every setting at zero a Device changes nothing.
"""
import math

import torch


def gains(chip, sigma, shapes):
    """Per-weight gains of chip number `chip` for weight matrices with (fan_in, fan_out) shapes."""
    out = []
    for l, shape in enumerate(shapes):
        g = torch.Generator().manual_seed(9_000_000 + 1000 * chip + l)
        out.append(1 + sigma * torch.randn(tuple(shape), generator=g))
    return out


class Device:
    def __init__(self, read=0.0, write=0.0, bound=0.0, seed=0):
        self.read_sigma, self.write_sigma, self.bound = read, write, bound
        self.gen = torch.Generator().manual_seed(8_000_000 + seed)

    def w_max(self, fan_in):
        return self.bound / math.sqrt(fan_in) if self.bound else None

    def read(self, w_eff):
        """The weights one forward pass actually uses."""
        if not self.read_sigma:
            return w_eff
        return w_eff * (1 + self.read_sigma * torch.randn(w_eff.shape, generator=self.gen))

    def write(self, w, dw, w_max):
        """Apply the intended change dw to the stored weights w, in place."""
        if self.write_sigma:
            dw = dw * (1 + self.write_sigma * torch.randn(dw.shape, generator=self.gen))
        if w_max is not None:
            up = (1 - w / w_max).clamp(min=0)
            down = (1 + w / w_max).clamp(min=0)
            dw = torch.where(dw > 0, dw * up, dw * down)
        w.add_(dw)
        if w_max is not None:
            w.clamp_(-w_max, w_max)
