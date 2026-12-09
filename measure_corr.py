"""Correlation between stored and effective hidden weights of the backprop nets trained on the sigma = 1 chips.

The effective weight is w * gain with the chip's fixed gain 1 + sigma * eps. For zero-mean weights and noise independent
of them the correlation is 1 / sqrt(1 + sigma^2), 0.707 at sigma = 1; weights with mean m and spread s give
1 / sqrt(1 + sigma^2 + (m / s)^2 sigma^2). Reads the gains saved in each checkpoint and checks them against chip.py.

    python measure_corr.py      # writes results/corr_summary.md
"""
import math
from pathlib import Path

import torch

from chip import gains

ROOT = Path(__file__).resolve().parent
LAYERS = ["0", "2", "4"]  # the three hidden layers; the output layer is digital


def main():
    lines, rs, ratios = [], [], []
    for seed in (17, 18, 19, 20, 21):
        for c in (1, 2):
            st = torch.load(ROOT / "runs" / "insitu" / f"bpchip_3x1000_s{seed}_c{c}_sig1_nominal.pt",
                            map_location="cpu", weights_only=False)["state"]
            W = [st[f"{n}.weight"] for n in LAYERS]
            G = [st[f"{n}.gain"] for n in LAYERS]
            regen = gains(c, 1.0, [tuple(w.T.shape) for w in W])
            assert all(torch.allclose(g, r.T) for g, r in zip(G, regen)), (seed, c)
            ws = torch.cat([w.flatten() for w in W])
            we = torch.cat([(w * g).flatten() for w, g in zip(W, G)])
            r = torch.corrcoef(torch.stack([ws, we]))[0, 1].item()
            m_s = [abs(w.mean().item()) / w.std().item() for w in W]
            rs.append(r)
            ratios += m_s
            lines.append(f"| {seed} | {c} | {r:.3f} | " + ", ".join(f"{x:.2f}" for x in m_s) + " |")
    text = ("Correlation of stored and effective hidden weights, backprop trained on the sigma = 1 chips (3 x 1000, seeds "
            f"17 to 21, chips 1 and 2): {min(rs):.3f} to {max(rs):.3f} over the 10 nets; 1/sqrt(1 + sigma^2) = "
            f"{1 / math.sqrt(2):.3f} for zero-mean weights. The weights' mean is {min(ratios):.2f} to {max(ratios):.2f} "
            "of their standard deviation, which lowers the correlation slightly.\n\n| Seed | Chip | Correlation | abs(mean) / sd per hidden layer |\n"
            "| --- | --- | --- | --- |\n" + "\n".join(lines) + "\n")
    (ROOT / "results" / "corr_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
