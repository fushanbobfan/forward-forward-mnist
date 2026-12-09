"""Section 9 of Hinton (2022): can a net learn on hardware whose details it does not know?

Every hidden weight of a simulated chip (chip.py) is stored with a fixed, unknown gain error,
w_eff = w * (1 + sigma * eps). For sigma = 0.5 and 1.0 and two chips each, this script compares test
errors measured on the chip for
- nets trained offline (digitally) and then deployed on the chip: the 3 x 1000 FF and backprop nets of
  run_seeds.sh, seeds 17 to 19;
- nets trained on the chip itself by run_insitu.sh (seed 17): FF, which needs only forward passes through
  the chip, and backprop, whose backward pass either goes through the stored weights because the chip is
  unknown ("nominal") or through the true chip weights ("aware", an upper bound).
The softmax or output layer is digital and exact in every case.

    python insitu.py      # writes results/insitu.json and results/insitu_summary.md
"""
import json
import statistics
from pathlib import Path

import torch

import bp
import chip
import ff
import mnist

ROOT = Path(__file__).resolve().parent
SIGMAS = [0.5, 1.0]
CHIPS = [1, 2]
SEEDS = [17, 18, 19]
HIDDEN = [1000, 1000, 1000]
SHAPES = list(zip([784] + HIDDEN[:-1], HIDDEN))


def deploy_ff(saved, gains, xt, yt):
    net = ff.FFNet(saved["hidden"], saved["config"], torch.Generator().manual_seed(0))
    net.W, net.b = [w.clone() for w in saved["W"]], [b.clone() for b in saved["b"]]
    net.Wsup = {l: w.clone() for l, w in saved["Wsup"].items()}
    net.mult = gains
    return ff.errors(net.energy_predict(xt), yt), ff.errors(net.softmax_predict(xt), yt)


def deploy_bp(saved, gains, xt, yt):
    model = bp.build(saved["hidden"], saved["normrows"])
    model.load_state_dict(saved["state"])
    linears = [m for m in model if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for lin, g in zip(linears[:-1], gains):
            lin.weight.mul_(g.T)
    return bp.count_errors(model, xt, yt)


def main():
    torch.set_num_threads(16)
    xt, yt = mnist.load()["test"]
    records = []
    with torch.no_grad():
        for sigma in SIGMAS:
            for c in CHIPS:
                gains = chip.gains(c, sigma, SHAPES)
                for seed in SEEDS:
                    g_err, s_err = deploy_ff(torch.load(ROOT / "runs" / f"ff_3x1000_s{seed}.pt"), gains, xt, yt)
                    records.append(dict(method="ff_offline", sigma=sigma, chip=c, seed=seed,
                                        goodness=g_err, softmax=s_err))
                    b_err = deploy_bp(torch.load(ROOT / "runs" / f"bp_3x1000_s{seed}.pt"), gains, xt, yt)
                    records.append(dict(method="bp_offline", sigma=sigma, chip=c, seed=seed, output=b_err))
                print(f"offline nets on chip {c}, sigma {sigma} done", flush=True)
    for path in sorted((ROOT / "results" / "insitu").glob("*.json")):
        r = json.loads(path.read_text())
        fin, info = r["final"], r["chip"]
        seed = r["config"]["seed"] if r["tag"].startswith("ffchip") else r["seed"]
        if seed != 17:  # the single-seed record; insitu_seeds.py covers seeds 17 to 21
            continue
        if r["tag"].startswith("ffchip"):
            records.append(dict(method="ff_onchip", sigma=info["sigma"], chip=info["chip"], seed=r["config"]["seed"],
                                goodness=fin["test_energy_errs"], softmax=fin["test_softmax_errs"]))
        else:
            records.append(dict(method=f"bp_onchip_{info['backward']}", sigma=info["sigma"], chip=info["chip"],
                                seed=r["seed"], output=fin["test_errs"]))
    (ROOT / "results" / "insitu.json").write_text(json.dumps(dict(n_test=len(yt), records=records), indent=1))

    def pct(method, key, sigma, c):
        vals = [100 * r[key] / len(yt) for r in records
                if r["method"] == method and r["sigma"] == sigma and r["chip"] == c and key in r]
        return f"{statistics.mean(vals):.2f}" if vals else "-"

    rows = [("FF trained offline, goodness test (mean of 3 seeds)", "ff_offline", "goodness"),
            ("FF trained offline, softmax test (mean of 3 seeds)", "ff_offline", "softmax"),
            ("Backprop trained offline (mean of 3 seeds)", "bp_offline", "output"),
            ("FF trained on the chip, goodness test", "ff_onchip", "goodness"),
            ("FF trained on the chip, softmax test", "ff_onchip", "softmax"),
            ("Backprop trained on the chip, backward through the stored weights", "bp_onchip_nominal", "output"),
            ("Backprop trained on the chip, backward through the true chip (upper bound)", "bp_onchip_aware",
             "output")]
    cols = [(s, c) for s in SIGMAS for c in CHIPS]
    lines = ["Test error (%) measured on each simulated chip. Clean nets (sigma = 0, seed 17): FF 1.47 (goodness), "
             "backprop 1.50.", "",
             "| Method | " + " | ".join(f"σ = {s:g}, chip {c}" for s, c in cols) + " |",
             "| --- | " + " | ".join("---" for _ in cols) + " |"]
    for label, method, key in rows:
        lines.append(f"| {label} | " + " | ".join(pct(method, key, s, c) for s, c in cols) + " |")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "insitu_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
