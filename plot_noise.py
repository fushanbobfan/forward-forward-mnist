"""Figure and table for the weight-noise experiment (reads results/noise.json).

    python plot_noise.py      # writes results/noise.png, results/noise.pdf and results/noise_summary.md
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
SURFACE, INK, INK2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
# Color names the training rule; the FF softmax readout keeps FF's color with a dashed line.
SERIES = [
    (("ff", "goodness", "hidden"), "Forward-Forward, goodness test", "#2a78d6", "-"),
    (("ff", "softmax", "all"), "Forward-Forward, softmax test", "#2a78d6", "--"),
    (("bp", "output", "all"), "Backprop", "#eb6834", "-"),
    (("bpnorm", "output", "all"), "Backprop with FF's row normalization", "#1baf7a", "-"),
]
ARCHS = [("3x1000", "3 x 1000"), ("4x2000", "4 x 2000")]
NOISES = [("mult", "Multiplicative noise  w(1 + σε)"), ("add", "Additive noise  w + σ·rms(W)·ε")]


def per_seed(records, n_test):
    """{(net, readout, scope, arch, noise, sigma): {seed: error % averaged over draws}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for r in records:
        key = (r["net"], r["readout"], r["scope"], r["arch"], r["noise"], r["sigma"])
        acc[key][r["seed"]].append(100 * r["errors"] / n_test)
    return {k: {s: statistics.mean(v) for s, v in seeds.items()} for k, seeds in acc.items()}


def main():
    d = json.loads((ROOT / "results" / "noise.json").read_text())
    sigmas, stats = d["sigmas"], per_seed(d["records"], d["n_test"])

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2), sharex=True, sharey=True)
    for i, (noise, noise_title) in enumerate(NOISES):
        for j, (arch, arch_title) in enumerate(ARCHS):
            ax = axes[i][j]
            for (net, readout, scope), label, color, style in SERIES:
                vals = [stats[(net, readout, scope, arch, noise, s)] for s in sigmas]
                mean = [statistics.mean(v.values()) for v in vals]
                lo = [min(v.values()) for v in vals]
                hi = [max(v.values()) for v in vals]
                ax.fill_between(sigmas, lo, hi, color=color, alpha=0.10, linewidth=0)
                ax.plot(sigmas, mean, style, color=color, linewidth=1.5, marker="o", markersize=4.5,
                        markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, solid_capstyle="round")
            ax.set_yscale("log")
            ax.set_yticks([1, 2, 5, 10, 20])
            ax.set_yticklabels(["1", "2", "5", "10", "20"])
            ax.minorticks_off()
            ax.set_ylim(1, 30)
            ax.set_xlim(-0.02, 1.02)
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_title(f"{noise_title}\n{arch_title} hidden units", color=INK, fontsize=9, loc="left")
            if j == 0:
                ax.set_ylabel("Test error (%, log scale)")
            if i == 1:
                ax.set_xlabel("Noise level σ")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    fig.text(0.5, 0.005, "Lines: mean over 3 seeds, each averaged over 5 noise draws. Bands: range over seeds. "
             "Biases are not perturbed.", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "results" / f"noise.{ext}", dpi=200)

    rows = ["| Net | Hidden | Noise | " + " | ".join(f"σ = {s:g}" for s in sigmas) + " |",
            "| --- | --- | --- | " + " | ".join("---" for _ in sigmas) + " |"]
    for (net, readout, scope), label, _, _ in SERIES:
        for arch, arch_title in ARCHS:
            for noise, _ in NOISES:
                cells = []
                for s in sigmas:
                    v = list(stats[(net, readout, scope, arch, noise, s)].values())
                    cells.append(f"{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}")
                rows.append(f"| {label} | {arch_title} | {noise} | " + " | ".join(cells) + " |")
    (ROOT / "results" / "noise_summary.md").write_text(
        "Test error (%) under weight noise: mean ± sd over 3 seeds, each seed averaged over 5 draws.\n\n"
        + "\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
