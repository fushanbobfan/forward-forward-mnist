"""Figure for the device-effect experiment (reads results/device_eval.json).

Each row is one set of device effects, used both in training and at test. Read-noise rows show the mean and
standard deviation over the 10 test-time draws of device_eval.py; the other rows are deterministic.

    python plot_device.py      # writes results/device.png and results/device.pdf
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from plot_noise import AXIS, GRID, INK, INK2, SURFACE  # noqa: E402

ROOT = Path(__file__).resolve().parent
FF_BLUE, BP_ORANGE = "#2a78d6", "#eb6834"
# condition in device_eval.json, row label, read noise at test (None: exact reads)
ROWS = [
    ("none (fixed gain errors only)", "No device effects", None),
    ("read noise 0.2", r"Read noise $\sigma_r$ = 0.2", 0.2),
    ("read noise 0.5", r"Read noise $\sigma_r$ = 0.5", 0.5),
    ("write noise 1", r"Write noise $\sigma_w$ = 1", None),
    ("soft bounds at 10/sqrt(fan-in)", r"Soft bounds $B$ = 10", None),
    ("soft bounds at 5/sqrt(fan-in)", r"Soft bounds $B$ = 5", None),
    ("read 0.2 + write 1 + bounds at 10", r"All three: $\sigma_r$ = 0.2, $\sigma_w$ = 1, $B$ = 10", 0.2),
]
SERIES = [  # key, legend label, direct label, color, marker, marker size, vertical offset within a row
    ("goodness", "Forward-Forward, goodness test", "FF goodness", FF_BLUE, "o", 7.5, 0.24),
    ("softmax", "Forward-Forward, softmax test", "FF softmax", FF_BLUE, "D", 6.5, 0.0),
    ("bp", "Backprop", "backprop", BP_ORANGE, "s", 6.8, -0.24),
]


def main():
    d = json.loads((ROOT / "results" / "device_eval.json").read_text())
    n = d["n_test"]
    exact = {r["condition"]: r for r in d["exact"]}
    noisy = {(r["condition"], r["test_read"]): r for r in d["read_tests"]}

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                         "mathtext.fontset": "custom", "mathtext.rm": "Segoe UI", "mathtext.it": "Segoe UI:italic"})
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for i, (cond, _, test_read) in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        for key, _, short, color, marker, size, dy in SERIES:
            if test_read is None:
                x, sd = 100 * exact[cond][key] / n, None
            else:
                vals = [100 * e / n for e in noisy[(cond, test_read)][key]]
                x, sd = statistics.mean(vals), statistics.stdev(vals)
            if sd is not None:
                ax.plot([x - sd, x + sd], [y + dy, y + dy], color=color, linewidth=1.6, solid_capstyle="round",
                        zorder=2)
            ax.plot([x], [y + dy], marker, markersize=size, color=color, markeredgecolor=SURFACE,
                    markeredgewidth=1.4, zorder=3)
            if i == 0:  # direct labels on the reference row
                ax.text(x + 0.025, y + dy, short, color=INK2, fontsize=8, va="center")
    for key, color in (("goodness", FF_BLUE), ("bp", BP_ORANGE)):
        ax.axvline(100 * exact[ROWS[0][0]][key] / n, color=color, linewidth=1, linestyle=(0, (3, 3)), alpha=0.7,
                   zorder=1)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([r[1] for r in reversed(ROWS)])
    ax.set_xlim(1.2, 2.4)
    ax.set_xticks([1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4])
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Test error on chip 1 (%)")
    handles = [Line2D([], [], linestyle="none", marker=m, markersize=s - 0.5, color=c, markeredgecolor=SURFACE,
                      label=label) for _, label, _, c, m, s, _ in SERIES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False,
               fontsize=9, handletextpad=0.3, columnspacing=1.6)
    fig.text(0.01, 0.012, "Each effect is present in training and at test, on top of chip 1's gain errors (σ = 0.5). "
             "Bars: ±1 standard deviation over 10 read-noise draws\nat test. Dashed lines: errors without device "
             "effects. One training run per row (seed 17), 3 x 1000 nets; backprop's backward pass is chip-unaware.",
             color=INK2, fontsize=7.5, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(ROOT / "results" / "device.png", dpi=200, metadata={"Software": None})
    fig.savefig(ROOT / "results" / "device.pdf", metadata={"Creator": None, "Producer": None})


if __name__ == "__main__":
    main()
