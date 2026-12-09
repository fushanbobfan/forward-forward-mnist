"""Is FF's fragility under weight noise carried by the 10 label-pixel rows of its first layer?

The label enters an FF net only through rows 0-9 of the first weight matrix (the label is written into the
first 10 pixels). This script repeats the weight-noise evaluation of noise.py on every saved FF net with
the same noise draws, under two conditions:
- "keep_label": every hidden weight is perturbed except those 10 rows;
- "label_only": only those 10 rows are perturbed.
The per-weight perturbations are exactly those of noise.py's hidden-scope condition, so the three
conditions can be compared draw by draw. FF's softmax weights stay exact.

    python label_rows.py      # writes results/label_rows.json
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch

import ff
import mnist
from noise import NOISES, eps, perturb

ROOT = Path(__file__).resolve().parent
SIGMAS = [0.0, 0.3, 0.5, 0.7, 1.0]
CONDITIONS = ["keep_label", "label_only"]


def masked_weights(saved, noise, sigma, draw, condition):
    out = []
    for j, w in enumerate(saved["W"]):
        full = perturb(w, noise, sigma, eps(draw, j, w.shape))
        if condition == "keep_label":
            if j == 0:
                full[:ff.NUMLAB] = w[:ff.NUMLAB]
            out.append(full)
        else:
            exact = w.clone()
            if j == 0:
                exact[:ff.NUMLAB] = full[:ff.NUMLAB]
            out.append(exact)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--only", default="ff_")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    xt, yt = mnist.load()["test"]
    records = []
    t0 = time.time()
    with torch.no_grad():
        for path in sorted((ROOT / "runs").glob("ff_*.pt")):
            tag = path.stem
            if not re.fullmatch(r"ff_(3x1000|4x2000)_s(17|18|19)", tag):  # the six FF nets of run_seeds.sh
                continue
            if not tag.startswith(args.only):
                continue
            _, arch, seed = tag.split("_")
            saved = torch.load(path)
            net = ff.FFNet(saved["hidden"], saved["config"], torch.Generator().manual_seed(0))
            net.b = [b.clone() for b in saved["b"]]
            net.Wsup = {l: w.clone() for l, w in saved["Wsup"].items()}
            for condition in CONDITIONS:
                for noise in NOISES:
                    for sigma in SIGMAS:
                        for draw in range(1 if sigma == 0 else args.draws):
                            net.W = masked_weights(saved, noise, sigma, draw, condition)
                            for readout, pred in (("goodness", net.energy_predict(xt)),
                                                  ("softmax", net.softmax_predict(xt))):
                                records.append(dict(arch=arch, seed=int(seed[1:]), condition=condition, noise=noise,
                                                    sigma=sigma, draw=draw, readout=readout,
                                                    errors=ff.errors(pred, yt)))
            print(f"{tag} done at {time.time() - t0:.0f} s", flush=True)
    out = dict(sigmas=SIGMAS, noises=NOISES, conditions=CONDITIONS, draws=args.draws, n_test=len(yt),
               records=records)
    (ROOT / "results" / "label_rows.json").write_text(json.dumps(out, indent=1))
    print(f"{len(records)} records -> results/label_rows.json")


if __name__ == "__main__":
    main()
