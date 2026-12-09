"""Figure for the in-situ experiment (reads results/insitu.json).

    python plot_insitu.py      # writes results/insitu.png and results/insitu.pdf
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_noise import AXIS, GRID, INK, INK2, SURFACE  # noqa: E402

ROOT = Path(__file__).resolve().parent
FF_BLUE, BP_ORANGE, MUTED = "#2a78d6", "#eb6834", "#898781"
ROWS = [  # label, method, key, color, filled
    ("FF trained offline, goodness test", "ff_offline", "goodness", FF_BLUE, False),
    ("FF trained offline, softmax test", "ff_offline", "softmax", FF_BLUE, False),
    ("Backprop trained offline", "bp_offline", "output", BP_ORANGE, False),
    ("FF trained on the chip, goodness test", "ff_onchip", "goodness", FF_BLUE, True),
    ("FF trained on the chip, softmax test", "ff_onchip", "softmax", FF_BLUE, True),
    ("Backprop on the chip, backward via stored weights", "bp_onchip_nominal", "output", BP_ORANGE, True),
    ("Backprop on the chip, backward via the true chip", "bp_onchip_aware", "output", BP_ORANGE, True),
]


def main():
    d = json.loads((ROOT / "results" / "insitu.json").read_text())
    n = d["n_test"]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
    for ax, sigma in zip(axes, (0.5, 1.0)):
        for i, (label, method, key, color, filled) in enumerate(ROWS):
            y = len(ROWS) - 1 - i
            for c, dy in ((1, 0.12), (2, -0.12)):
                vals = [100 * r[key] / n for r in d["records"]
                        if r["method"] == method and r["sigma"] == sigma and r["chip"] == c]
                x = statistics.mean(vals)
                ax.plot([x], [y + dy], "o", markersize=6.5, color=color if filled else SURFACE,
                        markeredgecolor=color, markeredgewidth=1.6, zorder=3)
        ax.axvline(1.5, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.text(1.53, len(ROWS) - 0.45, "clean nets, about 1.5%", color=INK2, fontsize=7.5, va="bottom")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20])
        ax.set_xticklabels(["1", "2", "5", "10", "20"])
        ax.minorticks_off()
        ax.set_xlim(1, 35)
        ax.set_ylim(-0.6, len(ROWS) - 0.2)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"Chip gain errors w(1 + σε), σ = {sigma:g}", color=INK, fontsize=9, loc="left")
        ax.set_xlabel("Test error on the chip (%, log scale)")
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([r[0] for r in reversed(ROWS)])
    fig.text(0.5, 0.01, "Each dot is one chip (upper dot chip 1, lower dot chip 2). Hollow: trained offline, then "
             "deployed (mean of 3 seeds). Filled: trained on the chip (seed 17).", ha="center", color=INK2,
             fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "results" / f"insitu.{ext}", dpi=200)


if __name__ == "__main__":
    main()
