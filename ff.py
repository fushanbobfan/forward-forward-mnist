"""Supervised Forward-Forward on MNIST.

A PyTorch port of Hinton's ffnew.m, ffenergytest.m and ffsoftmaxtest.m (ffcode.zip, February 2023),
the reference code for "The Forward-Forward Algorithm: Some Preliminary Investigations"
(arXiv:2212.13345, Section 3.3). The update rules, peer normalization, hard negative labels, the
learning-rate schedule and both test procedures follow the Matlab code. Layer sizes and epochs are
arguments, so the released setting (3 x 1000) and the paper's (4 x 2000, 60 epochs) both run.

    python ff.py --hidden 1000 1000 1000 --epochs 60 --tag ff_3x1000
"""
import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch

import chip
import mnist

ROOT = Path(__file__).resolve().parent
NUMLAB = 10

# Values from ffnew.m. "first_used" is the 0-based index of the lowest hidden layer used by the
# softmax and by the goodness test (minlevelsup = minlevelenergy = 3 in the Matlab numbering).
DEFAULTS = dict(
    labelstrength=1.0,
    first_used=1,
    seed=17,
    wc=0.001,
    supwc=0.003,
    epsilon=0.01,
    epsilonsup=0.1,
    delay=0.9,
    lambdamean=0.03,
    temp=1.0,
)


def normrows(a):
    """Scale every row so that its squared activities average 1 per unit (ffnormrows.m)."""
    return a / (1e-30 + a.pow(2).mean(dim=1, keepdim=True).sqrt())


def with_label(x, labels, strength):
    """Overwrite the first 10 pixels with a label vector."""
    out = x.clone()
    out[:, :NUMLAB] = strength * labels
    return out


def gain(epoch, maxepoch):
    """Constant learning rate for the first half of training, then a linear decline (ffnew.m)."""
    if epoch <= maxepoch / 2:
        return 1.0
    return (1 + 2 * (maxepoch - epoch)) / maxepoch


class FFNet:
    def __init__(self, hidden, cfg, gen):
        self.sizes = [784] + list(hidden)
        self.cfg = cfg
        self.W = [torch.randn(a, b, generator=gen) / math.sqrt(a) for a, b in zip(self.sizes[:-1], self.sizes[1:])]
        self.b = [torch.zeros(n) for n in hidden]
        self.used = list(range(cfg["first_used"], len(hidden)))
        self.Wsup = {l: torch.zeros(hidden[l], NUMLAB) for l in self.used}
        self.wgrad = [torch.zeros_like(w) for w in self.W]
        self.bgrad = [torch.zeros_like(b) for b in self.b]
        self.supgrad = {l: torch.zeros_like(w) for l, w in self.Wsup.items()}
        self.meanstates = [torch.full((n,), 0.5) for n in hidden]
        # Optional per-weight gains of a simulated analog chip (insitu.py). Forward passes then run
        # through w * mult while every update is still written to the stored weights w.
        self.mult = None
        # Optional cycle-to-cycle effects of the chip (chip.Device): noisy reads and imperfect writes.
        self.device = None

    def forward_weights(self):
        ws = self.W if self.mult is None else [w * m for w, m in zip(self.W, self.mult)]
        if self.device is not None:
            ws = [self.device.read(w) for w in ws]
        return ws

    def goodness_prob(self, states, l):
        return torch.sigmoid((states.pow(2).sum(1) - self.sizes[l + 1]) / self.cfg["temp"])

    def neutral_norms(self, x):
        """Normalized hidden states for a neutral label (all ten label pixels at 0.1)."""
        norm = normrows(with_label(x, torch.full((len(x), NUMLAB), 1.0 / NUMLAB), self.cfg["labelstrength"]))
        norms = {}
        for l, (w, b) in enumerate(zip(self.forward_weights(), self.b)):
            norm = normrows(torch.relu(norm @ w + b))
            norms[l] = norm
        return norms

    def logits(self, norms):
        out = 0
        for l in self.used:
            out = out + norms[l] @ self.Wsup[l]
        return out

    def train_batch(self, x, y, epsgain, gen):
        c = self.cfg
        n = len(x)
        targets = torch.nn.functional.one_hot(y, NUMLAB).float()

        # Positive pass: raise the goodness of every layer for the image with its correct label.
        pos_dW, pos_db, pos_p = [], [], []
        norm = normrows(with_label(x, targets, c["labelstrength"]))
        for l, (w, b) in enumerate(zip(self.forward_weights(), self.b)):
            states = torch.relu(norm @ w + b)
            p = self.goodness_prob(states, l)
            dC = (1 - p).unsqueeze(1) * states
            self.meanstates[l].mul_(0.9).add_(0.1 * states.mean(0))
            # Peer normalization: pull each unit's mean activity towards the layer average. The
            # term is not gated by the ReLU, so units that are always off still get revived.
            dC = dC + c["lambdamean"] * (self.meanstates[l].mean() - self.meanstates[l])
            pos_dW.append(norm.T @ dC)
            pos_db.append(dC.sum(0))
            pos_p.append(p)
            norm = normrows(states)

        # Neutral-label pass: train the softmax and use it to pick hard negative labels.
        norms = self.neutral_norms(x)
        labin = self.logits(norms)
        probs = torch.softmax(labin, dim=1)
        logcost = float(-torch.log(1e-22 + (probs * targets).sum(1)).mean())
        softmax_errs = int((probs.argmax(1) != y).sum())
        dout = targets - probs
        for l in self.used:
            self.supgrad[l].mul_(c["delay"]).add_((1 - c["delay"]) * (norms[l].T @ dout) / n)
            self.Wsup[l].add_(epsgain * c["epsilonsup"] * (self.supgrad[l] - c["supwc"] * self.Wsup[l]))
        neg = torch.multinomial(torch.softmax(labin - 1000 * targets, dim=1), 1, generator=gen).squeeze(1)

        # Negative pass: lower the goodness for the same image with the chosen wrong label.
        pair_errs = []
        norm = normrows(with_label(x, torch.nn.functional.one_hot(neg, NUMLAB).float(), c["labelstrength"]))
        for l, (w, b) in enumerate(zip(self.forward_weights(), self.b)):
            states = torch.relu(norm @ w + b)
            p = self.goodness_prob(states, l)
            dC = -p.unsqueeze(1) * states
            self.wgrad[l].mul_(c["delay"]).add_((1 - c["delay"]) * (pos_dW[l] + norm.T @ dC) / n)
            self.bgrad[l].mul_(c["delay"]).add_((1 - c["delay"]) * (pos_db[l] + dC.sum(0)) / n)
            pair_errs.append(int((p > pos_p[l]).sum()))
            norm = normrows(states)

        for l in range(len(self.W)):
            self.b[l].add_(epsgain * c["epsilon"] * self.bgrad[l])
            dw = epsgain * c["epsilon"] * (self.wgrad[l] - c["wc"] * self.W[l])
            if self.device is None:
                self.W[l].add_(dw)
            else:
                self.device.write(self.W[l], dw, self.device.w_max(self.sizes[l]))
        return logcost, softmax_errs, pair_errs

    def energy_predict(self, x, batch=1000):
        """Run every label through the net and pick the one with the highest summed goodness."""
        out = []
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            act = torch.zeros(len(xb), NUMLAB)
            for lab in range(NUMLAB):
                onehot = torch.zeros(len(xb), NUMLAB)
                onehot[:, lab] = 1.0
                norm = normrows(with_label(xb, onehot, self.cfg["labelstrength"]))
                for l, (w, b) in enumerate(zip(self.forward_weights(), self.b)):
                    states = torch.relu(norm @ w + b)
                    if l >= self.cfg["first_used"]:
                        act[:, lab] += states.pow(2).sum(1)
                    norm = normrows(states)
            out.append(act.argmax(1))
        return torch.cat(out)

    def softmax_predict(self, x, batch=1000):
        """One pass with a neutral label, then the softmax learned during training."""
        out = []
        for i in range(0, len(x), batch):
            out.append(self.logits(self.neutral_norms(x[i:i + batch])).argmax(1))
        return torch.cat(out)


def errors(pred, y):
    return int((pred != y).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", default=[1000, 1000, 1000])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--testfreq", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="train on this many batches per epoch (smoke tests)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--chip", type=int, default=None, help="train and test through simulated chip N (chip.py)")
    ap.add_argument("--chip_sigma", type=float, default=0.0)
    ap.add_argument("--read_noise", type=float, default=0.0, help="chip.Device read noise")
    ap.add_argument("--write_noise", type=float, default=0.0, help="chip.Device write noise")
    ap.add_argument("--bound", type=float, default=0.0, help="chip.Device soft bound, in units of 1/sqrt(fan_in)")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    dims = "x".join(map(str, args.hidden))
    with_device = bool(args.read_noise or args.write_noise or args.bound)
    if with_device:
        tag = args.tag or (f"ffdev_{dims}_s{cfg['seed']}_c{args.chip}_sig{args.chip_sigma:g}"
                           f"_r{args.read_noise:g}_w{args.write_noise:g}_b{args.bound:g}")
        sub = "device"
    elif args.chip is not None:
        tag = args.tag or f"ffchip_{dims}_s{cfg['seed']}_c{args.chip}_sig{args.chip_sigma:g}"
        sub = "insitu"
    else:
        tag = args.tag or f"ff_{dims}_s{cfg['seed']}"
        sub = ""
    gen = torch.Generator().manual_seed(cfg["seed"])

    sums = mnist.fetch()
    data = mnist.load()
    xtr, ytr = data["train"]
    order = torch.randperm(len(xtr), generator=gen)  # fixed minibatches, as in the Matlab batchdata
    xtr, ytr = xtr[order], ytr[order]
    nbatches = len(xtr) // args.batch
    if args.limit:
        nbatches = min(nbatches, args.limit)
    xsub, ysub = xtr[:10000], ytr[:10000]  # ffenergytest.m estimates the training error on 10,000 cases

    net = FFNet(args.hidden, cfg, gen)
    if args.chip is not None:
        net.mult = chip.gains(args.chip, args.chip_sigma, [w.shape for w in net.W])
    if with_device:
        net.device = chip.Device(args.read_noise, args.write_noise, args.bound, cfg["seed"])
    log = dict(
        tag=tag,
        algorithm="forward-forward (supervised, Hinton ffnew.m port)",
        hidden=args.hidden,
        epochs=args.epochs,
        batch=args.batch,
        batches_per_epoch=nbatches,
        config=cfg,
        mnist_md5=sums,
        torch=torch.__version__,
        python=platform.python_version(),
        cpu=platform.processor(),
        threads=args.threads,
        history=[],
        checks=[],
    )
    if args.chip is not None:
        log["chip"] = dict(chip=args.chip, sigma=args.chip_sigma)
    if with_device:
        log["device"] = dict(read=args.read_noise, write=args.write_noise, bound=args.bound)
    out_path = ROOT / "results" / sub / f"{tag}.json"
    out_path.parent.mkdir(exist_ok=True)
    t0 = time.time()
    with torch.no_grad():
        for epoch in range(1, args.epochs + 1):
            g = gain(epoch, args.epochs)
            cost, serrs, perrs = 0.0, 0, [0] * len(args.hidden)
            for k in range(nbatches):
                xb, yb = xtr[k * args.batch:(k + 1) * args.batch], ytr[k * args.batch:(k + 1) * args.batch]
                c, s, p = net.train_batch(xb, yb, g, gen)
                cost += c / nbatches
                serrs += s
                perrs = [a + b for a, b in zip(perrs, p)]
            row = dict(epoch=epoch, gain=round(g, 4), train_logcost=round(cost, 5),
                       train_softmax_errs=serrs, pairwise_errs=perrs, seconds=round(time.time() - t0, 1))
            log["history"].append(row)
            print(json.dumps(row), flush=True)
            if epoch % args.testfreq == 0 or epoch == args.epochs:
                xv, yv = data["valid"]
                chk = dict(epoch=epoch,
                           train_energy_errs=errors(net.energy_predict(xsub), ysub),
                           valid_energy_errs=errors(net.energy_predict(xv), yv),
                           valid_softmax_errs=errors(net.softmax_predict(xv), yv),
                           seconds=round(time.time() - t0, 1))
                log["checks"].append(chk)
                print(json.dumps(chk), flush=True)
                out_path.write_text(json.dumps(log, indent=1))
        xt, yt = data["test"]
        xv, yv = data["valid"]
        e_test, s_test = errors(net.energy_predict(xt), yt), errors(net.softmax_predict(xt), yt)
        log["final"] = dict(
            test_energy_errs=e_test,
            test_energy_error_pct=round(100 * e_test / len(yt), 2),
            test_softmax_errs=s_test,
            test_softmax_error_pct=round(100 * s_test / len(yt), 2),
            valid_energy_errs=errors(net.energy_predict(xv), yv),
            valid_softmax_errs=errors(net.softmax_predict(xv), yv),
            epochs_done=args.epochs,
            seconds=round(time.time() - t0, 1),
        )
    print(json.dumps(log["final"]), flush=True)
    out_path.write_text(json.dumps(log, indent=1))
    if not args.limit:
        runs = ROOT / "runs" / sub
        runs.mkdir(parents=True, exist_ok=True)
        torch.save(dict(W=net.W, b=net.b, Wsup=net.Wsup, hidden=args.hidden, config=cfg, chip=log.get("chip"),
                        device=log.get("device")), runs / f"{tag}.pt")


if __name__ == "__main__":
    main()
