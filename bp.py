"""Backpropagation baseline for the Forward-Forward runs.

A fully connected ReLU net with the same hidden layers, trained with plain cross-entropy on the same
50,000 / 10,000 / 10,000 split and without regularizers. Hinton (2022, Section 3.1) puts such a net at
about 1.4% test error after about 20 epochs on permutation-invariant MNIST.

    python bp.py --hidden 1000 1000 1000 --epochs 20 --tag bp_3x1000
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
from torch import nn

import chip
import ff
import mnist

ROOT = Path(__file__).resolve().parent


def build(hidden, normrows=False):
    """ReLU net; with normrows=True every layer's input is RMS-normalized per row, as in FF."""
    layers, n = ([RowNorm()] if normrows else []), 784
    for h in hidden:
        layers += [nn.Linear(n, h), nn.ReLU()] + ([RowNorm()] if normrows else [])
        n = h
    layers.append(nn.Linear(n, 10))
    return nn.Sequential(*layers)


class RowNorm(nn.Module):
    def forward(self, x):
        return ff.normrows(x)


class ChipFn(torch.autograd.Function):
    """Linear layer on the simulated chip. Forward runs through w * gain. Backward sends the error down
    through w * gain when the chip is known ("aware"), or through the stored w when it is not
    ("nominal"); the weight update is the measured outer product, written to w."""

    @staticmethod
    def forward(ctx, x, w, b, gain, aware):
        weff = w * gain
        ctx.save_for_backward(x, w, gain, weff)
        ctx.aware = aware
        return nn.functional.linear(x, weff, b)

    @staticmethod
    def backward(ctx, gy):
        x, w, gain, weff = ctx.saved_tensors
        gx = gy.mm(weff if ctx.aware else w)
        gw = gy.t().mm(x)
        if ctx.aware:
            gw = gw * gain  # the exact gradient with respect to the stored weight
        return gx, gw, gy.sum(0), None, None


class ChipLinear(nn.Module):
    def __init__(self, linear, gain, aware):
        super().__init__()
        self.weight, self.bias = linear.weight, linear.bias
        self.register_buffer("gain", gain)
        self.aware = aware
        self.device = None  # optional chip.Device: noisy reads here, imperfect writes in main()

    def forward(self, x):
        gain = self.gain if self.device is None else self.device.read(self.gain)
        return ChipFn.apply(x, self.weight, self.bias, gain, self.aware)


def build_chip(hidden, gains, aware):
    """ReLU net whose hidden layers sit on the chip; gains come in FF's (fan_in, fan_out) orientation."""
    layers, n = [], 784
    for h, g in zip(hidden, gains):
        layers += [ChipLinear(nn.Linear(n, h), g.T.contiguous(), aware), nn.ReLU()]
        n = h
    layers.append(nn.Linear(n, 10))
    return nn.Sequential(*layers)


@torch.no_grad()
def count_errors(model, x, y, batch=1000):
    wrong = 0
    for i in range(0, len(x), batch):
        wrong += int((model(x[i:i + batch]).argmax(1) != y[i:i + batch]).sum())
    return wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", default=[1000, 1000, 1000])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--normrows", action="store_true", help="RMS-normalize each layer's input, as FF does")
    ap.add_argument("--chip", type=int, default=None, help="train and test through simulated chip N (chip.py)")
    ap.add_argument("--chip_sigma", type=float, default=0.0)
    ap.add_argument("--backward", choices=["nominal", "aware"], default="nominal")
    ap.add_argument("--read_noise", type=float, default=0.0, help="chip.Device read noise")
    ap.add_argument("--write_noise", type=float, default=0.0, help="chip.Device write noise")
    ap.add_argument("--bound", type=float, default=0.0, help="chip.Device soft bound, in units of 1/sqrt(fan_in)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    dims = "x".join(map(str, args.hidden))
    with_device = bool(args.read_noise or args.write_noise or args.bound)
    if with_device and args.chip is None:
        ap.error("device effects need --chip")
    if with_device:
        tag = args.tag or (f"bpdev_{dims}_s{args.seed}_c{args.chip}_sig{args.chip_sigma:g}_{args.backward}"
                           f"_r{args.read_noise:g}_w{args.write_noise:g}_b{args.bound:g}")
        sub = "device"
    elif args.chip is not None:
        tag = args.tag or f"bpchip_{dims}_s{args.seed}_c{args.chip}_sig{args.chip_sigma:g}_{args.backward}"
        sub = "insitu"
    else:
        prefix = "bpnorm_" if args.normrows else "bp_"
        tag = args.tag or f"{prefix}{dims}_s{args.seed}"
        sub = ""

    sums = mnist.fetch()
    data = mnist.load()
    xtr, ytr = data["train"]
    xv, yv = data["valid"]
    if args.chip is None:
        model = build(args.hidden, args.normrows)
    else:
        shapes = list(zip([784] + args.hidden[:-1], args.hidden))
        model = build_chip(args.hidden, chip.gains(args.chip, args.chip_sigma, shapes), args.backward == "aware")
    chip_layers = [m for m in model if isinstance(m, ChipLinear)]
    device = chip.Device(args.read_noise, args.write_noise, args.bound, args.seed) if with_device else None
    for m in chip_layers:
        m.device = device
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: ff.gain(k + 1, args.epochs))
    loss_fn = nn.CrossEntropyLoss()

    log = dict(tag=tag, algorithm="backpropagation (Adam, cross-entropy)", hidden=args.hidden,
               normrows=args.normrows,
               epochs=args.epochs, batch=args.batch, lr=args.lr, seed=args.seed, mnist_md5=sums,
               torch=torch.__version__, python=platform.python_version(), cpu=platform.processor(),
               threads=args.threads, history=[])
    if args.chip is not None:
        log["chip"] = dict(chip=args.chip, sigma=args.chip_sigma, backward=args.backward)
    if with_device:
        log["device"] = dict(read=args.read_noise, write=args.write_noise, bound=args.bound)
    out_path = ROOT / "results" / sub / f"{tag}.json"
    out_path.parent.mkdir(exist_ok=True)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(xtr), generator=gen)
        total = 0.0
        for k in range(0, len(xtr), args.batch):
            idx = order[k:k + args.batch]
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            if device is None:
                opt.step()
            else:
                # Adam computes the intended change digitally; the chip writes it imperfectly.
                before = [m.weight.detach().clone() for m in chip_layers]
                opt.step()
                with torch.no_grad():
                    for m, w0 in zip(chip_layers, before):
                        dw = m.weight - w0
                        m.weight.copy_(w0)
                        device.write(m.weight, dw, device.w_max(m.weight.shape[1]))
            total += loss.item() * len(idx)
        sched.step()
        model.eval()
        row = dict(epoch=epoch, train_loss=round(total / len(xtr), 5), valid_errs=count_errors(model, xv, yv),
                   seconds=round(time.time() - t0, 1))
        log["history"].append(row)
        print(json.dumps(row), flush=True)

    xt, yt = data["test"]
    e_test = count_errors(model, xt, yt)
    log["final"] = dict(test_errs=e_test, test_error_pct=round(100 * e_test / len(yt), 2),
                        valid_errs=count_errors(model, xv, yv), epochs_done=args.epochs,
                        seconds=round(time.time() - t0, 1))
    print(json.dumps(log["final"]), flush=True)
    out_path.write_text(json.dumps(log, indent=1))
    runs = ROOT / "runs" / sub
    runs.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), hidden=args.hidden, normrows=args.normrows, chip=log.get("chip"),
                    device=log.get("device")), runs / f"{tag}.pt")


if __name__ == "__main__":
    main()
