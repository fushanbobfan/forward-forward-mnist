"""Arithmetic per example for FF and backprop, counted by PyTorch's FlopCounterMode on one minibatch.

Counts the matrix products of one training step (FF: positive, neutral-label and negative passes with their
updates; backprop: forward, backward and nothing for Adam's elementwise step) and of each test procedure, for
both layer sizes, and turns them into multiply-accumulates (MACs) per example and per training run (60 FF
epochs, 20 backprop epochs, 50,000 training images). Writes results/flops.json.

    python count_flops.py
"""
import json
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

import bp
import ff

ROOT = Path(__file__).resolve().parent
BATCH, TRAIN, EPOCHS = 100, 50_000, {"ff": 60, "bp": 20}


def macs(fn):
    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops() / 2 / BATCH


def main():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    x, y = torch.rand(BATCH, 784), torch.randint(0, 10, (BATCH,))
    out = {}
    for hidden in ([1000] * 3, [2000] * 4):
        size = f"{len(hidden)}x{hidden[0]}"
        net = ff.FFNet(hidden, dict(ff.DEFAULTS), gen)
        model = bp.build(hidden)

        def bp_step():
            torch.nn.functional.cross_entropy(model(x), y).backward()

        row = {
            "ff_train": macs(lambda: net.train_batch(x, y, 1.0, gen)),
            "bp_train": macs(bp_step),
            "ff_goodness_test": macs(lambda: net.energy_predict(x)),
            "ff_softmax_test": macs(lambda: net.softmax_predict(x)),
            "bp_test": macs(lambda: model(x)),
        }
        row["ff_run"] = row["ff_train"] * TRAIN * EPOCHS["ff"]
        row["bp_run"] = row["bp_train"] * TRAIN * EPOCHS["bp"]
        out[size] = row
        print(f"{size}: MACs per training example FF {row['ff_train'] / 1e6:.1f}M, backprop {row['bp_train'] / 1e6:.1f}M "
              f"({row['ff_train'] / row['bp_train']:.2f} x); per training run FF {row['ff_run']:.2e}, backprop "
              f"{row['bp_run']:.2e} ({row['ff_run'] / row['bp_run']:.2f} x); per test image FF goodness "
              f"{row['ff_goodness_test'] / 1e6:.1f}M, FF softmax {row['ff_softmax_test'] / 1e6:.1f}M, backprop "
              f"{row['bp_test'] / 1e6:.1f}M")
    (ROOT / "results" / "flops.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
