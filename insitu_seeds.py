"""Table III with five training seeds (17 to 21) per cell: nets trained offline and deployed on each simulated chip,
and nets trained on the chip (run_chip_seeds.py adds seeds 18 to 21 to the seed-17 runs of run_insitu.sh). Backprop on
the chip uses the stored weights for its backward pass ("nominal"). insitu.py and its outputs stay as they were (three
offline seeds, one on-chip seed), as the single-seed record.

Exit 0 when every on-chip and offline cell has all five seeds; the check line says which cells are short.

    python insitu_seeds.py      # writes results/insitu_seeds.json and results/insitu_seeds_summary.md
"""
import json
import statistics
from pathlib import Path

import torch
from scipy import stats

import chip
import insitu
import mnist

ROOT = Path(__file__).resolve().parent
SEEDS = [17, 18, 19, 20, 21]
SIGMAS = [0.5, 1.0]
CHIPS = [1, 2]


def main():
    torch.set_num_threads(16)
    xt, yt = mnist.load()["test"]
    n_test = len(yt)
    records = []
    with torch.no_grad():
        for sigma in SIGMAS:
            for c in CHIPS:
                gains = chip.gains(c, sigma, insitu.SHAPES)
                for seed in SEEDS:
                    g, s = insitu.deploy_ff(torch.load(ROOT / "runs" / f"ff_3x1000_s{seed}.pt"), gains, xt, yt)
                    records.append(dict(method="ff_offline", sigma=sigma, chip=c, seed=seed, goodness=g, softmax=s))
                    b = insitu.deploy_bp(torch.load(ROOT / "runs" / f"bp_3x1000_s{seed}.pt"), gains, xt, yt)
                    records.append(dict(method="bp_offline", sigma=sigma, chip=c, seed=seed, output=b))
    for path in sorted((ROOT / "results" / "insitu").glob("*.json")):
        r = json.loads(path.read_text())
        info, fin = r["chip"], r["final"]
        if info["sigma"] not in SIGMAS or r["tag"].endswith("_repro") or fin.get("epochs_done") != r.get("epochs"):
            continue
        if r["tag"].startswith("ffchip"):
            seed = r["config"]["seed"]
            if seed in SEEDS:
                records.append(dict(method="ff_onchip", sigma=info["sigma"], chip=info["chip"], seed=seed,
                                    goodness=fin["test_energy_errs"], softmax=fin["test_softmax_errs"]))
        elif info.get("backward") == "nominal" and r["seed"] in SEEDS:
            records.append(dict(method="bp_onchip", sigma=info["sigma"], chip=info["chip"], seed=r["seed"],
                                output=fin["test_errs"]))
    exact = {"ff": [json.loads((ROOT / "results" / f"ff_3x1000_s{s}.json").read_text())["final"]["test_energy_error_pct"]
                    for s in SEEDS],
             "bp": [json.loads((ROOT / "results" / f"bp_3x1000_s{s}.json").read_text())["final"]["test_error_pct"]
                    for s in SEEDS]}

    def vals(method, key, sigma, c):
        return [100 * r[key] / n_test for r in records
                if r["method"] == method and r["sigma"] == sigma and r["chip"] == c and key in r]

    def cell(method, key, sigma, c):
        v = vals(method, key, sigma, c)
        if not v:
            return "-"
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        return f"{statistics.mean(v):.2f} ± {sd:.2f} ({len(v)})"

    rows = [("FF trained offline, goodness test", "ff_offline", "goodness"),
            ("FF trained offline, softmax test", "ff_offline", "softmax"),
            ("Backprop trained offline", "bp_offline", "output"),
            ("FF trained on the chip, goodness test", "ff_onchip", "goodness"),
            ("FF trained on the chip, softmax test", "ff_onchip", "softmax"),
            ("Backprop trained on the chip (backward through the stored weights)", "bp_onchip", "output")]
    cols = [(s, c) for s in SIGMAS for c in CHIPS]
    lines = ["Test error (%) on each simulated chip, 3 x 1000 nets: mean ± standard deviation over training seeds "
             "(number of seeds). Exact weights, seeds 17 to 21: FF goodness test "
             f"{statistics.mean(exact['ff']):.2f} ± {statistics.stdev(exact['ff']):.2f}, backprop "
             f"{statistics.mean(exact['bp']):.2f} ± {statistics.stdev(exact['bp']):.2f}.", "",
             "| Method | " + " | ".join(f"σ = {s:g}, chip {c}" for s, c in cols) + " |",
             "| --- | " + " | ".join("---" for _ in cols) + " |"]
    for label, method, key in rows:
        lines.append(f"| {label} | " + " | ".join(cell(method, key, s, c) for s, c in cols) + " |")
    lines += ["", "On the chip, FF goodness test against backprop (Welch's t-test, two-sided):", ""]
    tests = {}
    for s, c in cols:
        a, b = vals("ff_onchip", "goodness", s, c), vals("bp_onchip", "output", s, c)
        if len(a) > 1 and len(b) > 1:
            t, p = stats.ttest_ind(a, b, equal_var=False)
            tests[f"{s:g}_{c}"] = dict(t=round(float(t), 3), p=round(float(p), 4))
            lines.append(f"- σ = {s:g}, chip {c}: FF {statistics.mean(a):.2f}, backprop {statistics.mean(b):.2f}, "
                         + (f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"))
    short = [f"{m}/{k} σ={s:g} chip {c}: {len(vals(m, k, s, c))}" for _, m, k in rows for s, c in cols
             if len(vals(m, k, s, c)) != len(SEEDS)]
    lines += ["", "check: " + ("PASS, every cell has five seeds" if not short else "SHORT " + "; ".join(short))]
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "insitu_seeds.json").write_text(json.dumps(dict(n_test=n_test, seeds=SEEDS, exact=exact,
                                                                         tests=tests, records=records), indent=1))
    (ROOT / "results" / "insitu_seeds_summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if not short else 1


if __name__ == "__main__":
    raise SystemExit(main())
