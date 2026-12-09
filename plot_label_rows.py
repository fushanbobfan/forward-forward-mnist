"""Figure and table for the label-row experiment (reads results/label_rows.json and results/noise.json).

    python plot_label_rows.py   # writes results/label_rows.png, label_rows.pdf and label_rows_summary.md
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_noise import ARCHS, AXIS, GRID, INK, INK2, NOISES, SURFACE  # noqa: E402

ROOT = Path(__file__).resolve().parent
FF_BLUE, BP_ORANGE = "#2a78d6", "#eb6834"


def seed_means(rows, key_fields, n_test):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[tuple(r[k] for k in key_fields)][r["seed"]].append(100 * r["errors"] / n_test)
    return {k: [statistics.mean(v) for v in seeds.values()] for k, seeds in acc.items()}


def main():
    lab = json.loads((ROOT / "results" / "label_rows.json").read_text())
    noi = json.loads((ROOT / "results" / "noise.json").read_text())
    sigmas = lab["sigmas"]
    L = seed_means(lab["records"], ("condition", "readout", "arch", "noise", "sigma"), lab["n_test"])
    N = seed_means(noi["records"], ("net", "readout", "scope", "arch", "noise", "sigma"), noi["n_test"])

    def series(kind, readout, arch, noise):
        if kind == "all":
            return [N[("ff", readout, "hidden", arch, noise, s)] for s in sigmas]
        if kind == "bp":
            return [N[("bp", "output", "hidden", arch, noise, s)] for s in sigmas]
        return [L[(kind, readout, arch, noise, s)] for s in sigmas]

    lines = [("all", "FF, all hidden weights noisy", FF_BLUE, "-", "o"),
             ("keep_label", "FF, label rows kept exact", FF_BLUE, "--", "s"),
             ("label_only", "FF, only the 10 label rows noisy", FF_BLUE, ":", "^"),
             ("bp", "Backprop, all hidden weights noisy", BP_ORANGE, "-", "o")]

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2), sharex=True, sharey=True)
    for i, (noise, noise_title) in enumerate(NOISES):
        for j, (arch, arch_title) in enumerate(ARCHS):
            ax = axes[i][j]
            for kind, label, color, style, marker in lines:
                vals = series(kind, "goodness", arch, noise)
                ax.fill_between(sigmas, [min(v) for v in vals], [max(v) for v in vals], color=color, alpha=0.10,
                                linewidth=0)
                ax.plot(sigmas, [statistics.mean(v) for v in vals], style, color=color, linewidth=1.5,
                        marker=marker, markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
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
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0),
               labelcolor=INK)
    fig.text(0.5, 0.005, "FF goodness test. Lines: mean over 3 seeds, each averaged over 5 noise draws shared "
             "across conditions. Bands: range over seeds.", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "results" / f"label_rows.{ext}", dpi=200)

    rows = ["| Readout | Condition | Hidden | Noise | " + " | ".join(f"σ = {s:g}" for s in sigmas) + " |",
            "| --- | --- | --- | --- | " + " | ".join("---" for _ in sigmas) + " |"]
    for readout in ("goodness", "softmax"):
        for kind, label, _, _, _ in lines:
            if kind == "bp" and readout == "softmax":
                continue
            for arch, arch_title in ARCHS:
                for noise, _ in NOISES:
                    vals = series(kind, readout, arch, noise)
                    cells = [f"{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}" for v in vals]
                    name = "output" if kind == "bp" else readout
                    rows.append(f"| {name} | {label} | {arch_title} | {noise} | " + " | ".join(cells) + " |")
    (ROOT / "results" / "label_rows_summary.md").write_text(
        "Test error (%) under weight noise, mean ± sd over 3 seeds (each averaged over 5 draws). Softmax "
        "weights stay exact; the backprop rows keep the output layer exact.\n\n" + "\n".join(rows) + "\n",
        encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
