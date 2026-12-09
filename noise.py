"""Test error of trained nets when their weights are perturbed, as analog hardware would perturb them.

Section 8 of Hinton (2022) notes that a matrix-vector product is cheap in analog hardware, with weights
stored as conductances. Stored conductances vary from device to device, so this script asks how much
each trained net's test error grows when every weight is perturbed:
- "mult": w * (1 + sigma * eps), variation proportional to the weight;
- "add":  w + sigma * rms(W) * eps, variation proportional to the layer's typical weight;
with eps ~ N(0, 1) drawn independently per weight. Biases stay exact. Each noise draw k reuses the same
eps for a given layer across sigma levels and across nets of the same shape, so the curves differ by the
nets, not by the luck of the draw.

Nets: FF (goodness test, and the one-pass softmax test), backprop, and backprop with FF's row
normalization ("bpnorm"), which separates the effect of the learning rule from that of the normalization.
Scopes: "hidden" perturbs the hidden layers only; "all" also perturbs the output weights (the backprop
output layer, or FF's softmax weights). FF's goodness test has no output weights, so only "hidden" applies.

    python noise.py            # every saved net, about half an hour on 16 threads
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch

import bp
import ff
import mnist

ROOT = Path(__file__).resolve().parent
SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
NOISES = ["mult", "add"]


def eps(draw, index, shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(100003 * draw + index))


def perturb(w, noise, sigma, e):
    if sigma == 0:
        return w.clone()
    if noise == "mult":
        return w * (1 + sigma * e)
    return w + sigma * w.pow(2).mean().sqrt() * e


def ff_errors(saved, noise, sigma, draw, xt, yt):
    """Test errors of one perturbed FF net: goodness test, softmax with hidden-only and with all noise."""
    net = ff.FFNet(saved["hidden"], saved["config"], torch.Generator().manual_seed(0))
    net.W = [perturb(w, noise, sigma, eps(draw, j, w.shape)) for j, w in enumerate(saved["W"])]
    net.b = [b.clone() for b in saved["b"]]
    out = {}
    net.Wsup = {l: w.clone() for l, w in saved["Wsup"].items()}
    out[("goodness", "hidden")] = ff.errors(net.energy_predict(xt), yt)
    out[("softmax", "hidden")] = ff.errors(net.softmax_predict(xt), yt)
    net.Wsup = {l: perturb(w, noise, sigma, eps(draw, 100 + l, w.shape)) for l, w in saved["Wsup"].items()}
    out[("softmax", "all")] = ff.errors(net.softmax_predict(xt), yt)
    return out


def bp_errors(saved, noise, sigma, draw, xt, yt):
    """Test errors of one perturbed backprop net with hidden-only and with all noise."""
    model = bp.build(saved["hidden"], saved["normrows"])
    linears = [m for m in model if isinstance(m, torch.nn.Linear)]
    out = {}
    for scope in ("hidden", "all"):
        model.load_state_dict(saved["state"])
        with torch.no_grad():
            for j, lin in enumerate(linears):
                last = j == len(linears) - 1
                if last and scope == "hidden":
                    continue
                # eps is drawn in FF's (fan_in, fan_out) orientation, so hidden layers share FF's draws.
                index = 100 + j if last else j
                e = eps(draw, index, lin.weight.T.shape).T
                lin.weight.copy_(perturb(lin.weight, noise, sigma, e))
        out[("output", scope)] = bp.count_errors(model, xt, yt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--only", default=None, help="evaluate only nets whose tag starts with this")
    ap.add_argument("--sigmas", type=float, nargs="+", default=SIGMAS)
    ap.add_argument("--out", default="noise.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    xt, yt = mnist.load()["test"]
    records = []
    t0 = time.time()
    with torch.no_grad():
        for path in sorted((ROOT / "runs").glob("*.pt")):
            tag = path.stem
            # the 18 nets of run_seeds.sh; other runs in runs/ (more seeds, chip, device, 20 epochs) are not part of it
            if not re.fullmatch(r"(ff|bp|bpnorm)_(3x1000|4x2000)_s(17|18|19)", tag):
                continue
            if args.only and not tag.startswith(args.only):
                continue
            family, arch, seed = tag.split("_")
            saved = torch.load(path)
            fn = ff_errors if family == "ff" else bp_errors
            for noise in NOISES:
                for sigma in args.sigmas:
                    for draw in range(1 if sigma == 0 else args.draws):
                        for (readout, scope), errs in fn(saved, noise, sigma, draw, xt, yt).items():
                            records.append(dict(net=family, arch=arch, seed=int(seed[1:]), readout=readout,
                                                scope=scope, noise=noise, sigma=sigma, draw=draw, errors=errs))
            print(f"{tag} done at {time.time() - t0:.0f} s", flush=True)
    out = dict(sigmas=args.sigmas, noises=NOISES, draws=args.draws, n_test=len(yt), records=records)
    (ROOT / "results" / args.out).write_text(json.dumps(out, indent=1))
    print(f"{len(records)} records -> results/{args.out}")


if __name__ == "__main__":
    main()
