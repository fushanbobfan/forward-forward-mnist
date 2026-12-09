"""A closer look at the nets of run_device.sh, without further training.

device.py reports one test pass per net. This script measures what that pass leaves open:
- how far a test error under read noise moves between noise draws: each net is tested under DRAWS draws;
- whether training with read noise helps: the in-situ nets, trained without device effects, are tested
  under the same read noise;
- how much of the error is the noise at test time: every net is also tested on the chip with exact reads;
- why FF's goodness test suffers more than its softmax test: the goodness test runs the ten labels as ten
  passes, each with its own draw, and is also run here with one draw shared by the ten labels;
- which weights the soft bounds hold back, with FF's ten label rows apart from the other rows, and how
  far apart FF's layers keep the goodness of correct and wrong labels.

    python device_eval.py              # writes results/device_eval.json and results/device_eval_summary.md
    python device_eval.py --summary    # rewrites the summary from results/device_eval.json
"""
import json
import statistics
import sys
from pathlib import Path

import torch

import bp
import chip
import ff
import mnist
from device import CONDITIONS, tags

ROOT = Path(__file__).resolve().parent
HIDDEN = [1000, 1000, 1000]
SHAPES = list(zip([784] + HIDDEN[:-1], HIDDEN))
DRAWS = 10
# (read, write, bound) the nets were trained with, and the read noise they are tested under.
READ_TESTS = [((0, 0, 0), 0.2), ((0.2, 0, 0), 0.2), ((0.2, 1, 10), 0.2), ((0, 0, 0), 0.5), ((0.5, 0, 0), 0.5)]


def load_ff(tag, gains):
    saved = torch.load(ROOT / "runs" / f"{tag}.pt")
    net = ff.FFNet(saved["hidden"], saved["config"], torch.Generator().manual_seed(0))
    net.W, net.b, net.Wsup = saved["W"], saved["b"], saved["Wsup"]
    net.mult = gains
    return net


def load_bp(tag, gains):
    saved = torch.load(ROOT / "runs" / f"{tag}.pt")
    model = bp.build_chip(saved["hidden"], gains, aware=False)
    model.load_state_dict(saved["state"])
    return model


def set_read(model, device):
    for m in model:
        if isinstance(m, bp.ChipLinear):
            m.device = device


def energy_predict_shared(net, x, batch=1000):
    """FFNet.energy_predict with one weight read per batch, shared by the ten labels."""
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        ws = net.forward_weights()
        act = torch.zeros(len(xb), ff.NUMLAB)
        for lab in range(ff.NUMLAB):
            onehot = torch.zeros(len(xb), ff.NUMLAB)
            onehot[:, lab] = 1.0
            norm = ff.normrows(ff.with_label(xb, onehot, net.cfg["labelstrength"]))
            for l, (w, b) in enumerate(zip(ws, net.b)):
                states = torch.relu(norm @ w + b)
                if l >= net.cfg["first_used"]:
                    act[:, lab] += states.pow(2).sum(1)
                norm = ff.normrows(states)
        out.append(act.argmax(1))
    return torch.cat(out)


def goodness_levels(net, x, y):
    """Per hidden layer, with exact reads: mean bias, and mean goodness over the threshold (the layer's width)
    for the correct label and for the nine wrong ones."""
    ws = net.forward_weights()
    g = torch.zeros(ff.NUMLAB, len(x), len(ws))
    for lab in range(ff.NUMLAB):
        onehot = torch.zeros(len(x), ff.NUMLAB)
        onehot[:, lab] = 1.0
        norm = ff.normrows(ff.with_label(x, onehot, net.cfg["labelstrength"]))
        for l, (w, b) in enumerate(zip(ws, net.b)):
            states = torch.relu(norm @ w + b)
            g[lab, :, l] = states.pow(2).sum(1) / w.shape[1]
            norm = ff.normrows(states)
    correct = torch.nn.functional.one_hot(y, ff.NUMLAB).T.bool()
    return [dict(layer=l + 1, bias=round(float(net.b[l].mean()), 3), correct=round(float(g[:, :, l][correct].mean()), 3),
                 wrong=round(float(g[:, :, l][~correct].mean()), 3)) for l in range(len(ws))]


def logged(tag):
    return json.loads((ROOT / "results" / f"{tag}.json").read_text())["final"]


def bound_rows(name, ws, bound, factor, label_rows):
    """Share of weights with |w| >= factor * w_max, per layer, for weights in (fan_in, fan_out) orientation."""
    rows = []
    for l, w in enumerate(ws):
        w_max = bound / w.shape[0] ** 0.5
        if l == 0 and label_rows:
            parts = [("layer 1, label rows", w[:ff.NUMLAB]), ("layer 1, image rows", w[ff.NUMLAB:])]
        else:
            parts = [(f"layer {l + 1}", w)]
        for part, v in parts:
            rows.append(dict(net=name, bound=bound, part=part, rms=round(float(v.pow(2).mean().sqrt()), 4),
                             w_max=round(w_max, 4), share=round(float((v.abs() >= factor * w_max).float().mean()), 5)))
    return rows


def measure():
    torch.set_num_threads(16)
    xt, yt = mnist.load()["test"]
    gains = chip.gains(1, 0.5, SHAPES)
    checks, exact, read_tests, bounds, levels = [], [], [], [], []

    for label, read, write, bound in CONDITIONS:
        if read or write:
            continue
        ff_tag, bp_tag = tags(read, write, bound)
        ws_ff = torch.load(ROOT / "runs" / f"{ff_tag}.pt")["W"]
        state = torch.load(ROOT / "runs" / f"{bp_tag}.pt")["state"]
        ws_bp = [state[k].T for k in sorted(state) if k.endswith(".weight") and state[k].shape[0] == HIDDEN[0]]
        for b in ([bound] if bound else [10, 5]):
            factor = 0.99 if bound else 1.0  # bounded nets: at the bound; unbounded nets: beyond it
            bounds += bound_rows(f"FF, {label}", ws_ff, b, factor, True)
            bounds += bound_rows(f"Backprop, {label}", ws_bp, b, factor, False)

    with torch.no_grad():
        for label, read, write, bound in CONDITIONS:
            ff_tag, bp_tag = tags(read, write, bound)
            net, model = load_ff(ff_tag, gains), load_bp(bp_tag, gains)
            g = net.energy_predict(xt)
            row = dict(condition=label, goodness=ff.errors(g, yt), softmax=ff.errors(net.softmax_predict(xt), yt),
                       bp=bp.count_errors(model, xt, yt))
            exact.append(row)
            levels.append(dict(condition=label, layers=goodness_levels(net, xt, yt)))
            checks.append(dict(name=f"shared-draw goodness test equals the plain one with exact reads: {label}",
                               ok=bool(torch.equal(energy_predict_shared(net, xt), g))))
            if not read:  # without read noise the test is deterministic and must match the training log
                f, b = logged(ff_tag), logged(bp_tag)
                ok = (row["goodness"], row["softmax"], row["bp"]) == \
                     (f["test_energy_errs"], f["test_softmax_errs"], b["test_errs"])
                checks.append(dict(name=f"exact-read errors match the training log: {label}", ok=ok))
            print(f"exact reads, {label}: {row}", flush=True)

        for (read, write, bound), test_read in READ_TESTS:
            label = next(c[0] for c in CONDITIONS if c[1:] == (read, write, bound))
            ff_tag, bp_tag = tags(read, write, bound)
            net, model = load_ff(ff_tag, gains), load_bp(bp_tag, gains)
            rec = dict(condition=label, test_read=test_read, goodness=[], goodness_shared=[], softmax=[], bp=[])
            for k in range(DRAWS):
                # Draw k is the same noise sequence for every net (common random numbers).
                net.device = chip.Device(read=test_read, seed=1000 + k)
                rec["goodness"].append(ff.errors(net.energy_predict(xt), yt))
                net.device = chip.Device(read=test_read, seed=1000 + k)
                rec["goodness_shared"].append(ff.errors(energy_predict_shared(net, xt), yt))
                net.device = chip.Device(read=test_read, seed=1000 + k)
                rec["softmax"].append(ff.errors(net.softmax_predict(xt), yt))
                set_read(model, chip.Device(read=test_read, seed=1000 + k))
                rec["bp"].append(bp.count_errors(model, xt, yt))
            read_tests.append(rec)
            print(f"read noise {test_read:g}, {label}: {rec}", flush=True)

    data = dict(n_test=len(yt), draws=DRAWS, exact=exact, read_tests=read_tests, bounds=bounds, levels=levels,
                checks=checks)
    (ROOT / "results" / "device_eval.json").write_text(json.dumps(data, indent=1))
    return data


def summarize(data):
    n = data["n_test"]

    def ms(errs):
        vals = [100 * e / n for e in errs]
        return f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}"

    lines = ["All nets 3 x 1000, seed 17, trained on chip 1 (sigma = 0.5 gain errors) and tested on it. Test error "
             "in percent.", "",
             "Exact reads at test time:", "",
             "| Trained with | FF, goodness test | FF, softmax test | Backprop |", "| --- | --- | --- | --- |"]
    lines += [f"| {r['condition']} | {100 * r['goodness'] / n:.2f} | {100 * r['softmax'] / n:.2f} | "
              f"{100 * r['bp'] / n:.2f} |" for r in data["exact"]]
    lines += ["", f"Read noise at test time, mean ± standard deviation over {data['draws']} draws, the same draws for "
              "every net. 'Own draw per label' is the goodness test of the training runs; 'shared draw' scores the "
              "ten labels under one draw.", "",
              "| Trained with | Read noise at test | FF goodness, own draw per label | FF goodness, shared draw | "
              "FF softmax | Backprop |", "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['condition']} | {r['test_read']:g} | {ms(r['goodness'])} | {ms(r['goodness_shared'])} | "
              f"{ms(r['softmax'])} | {ms(r['bp'])} |" for r in data["read_tests"]]
    lines += ["", "Soft bounds, w_max = bound / sqrt(fan-in). Bounded nets: share of weights within 1% of w_max. "
              "Nets trained without bounds: share of weights at or beyond it. The output layer has no bound.", "",
              "| Net | Bound | Weights | RMS weight | w_max | Share |", "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['net']} | {r['bound']:g} | {r['part']} | {r['rms']:.4f} | {r['w_max']:.4f} | "
              f"{100 * r['share']:.2f}% |" for r in data["bounds"]]
    lines += ["", "FF goodness levels with exact reads, all test images: mean goodness over the threshold (the layer's "
              "width) for the correct label and for the nine wrong ones.", "",
              "| Trained with | Layer | Mean bias | Correct label | Wrong labels | Gap |",
              "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['condition']} | {x['layer']} | {x['bias']:+.3f} | {x['correct']:.3f} | {x['wrong']:.3f} | "
              f"{x['correct'] - x['wrong']:.3f} |" for r in data["levels"] for x in r["layers"]]
    failed = [c["name"] for c in data["checks"] if not c["ok"]]
    lines += ["", f"Checks: {len(data['checks'])} run, " + ("all passed" if not failed else "FAILED: " + "; ".join(failed))]
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "device_eval_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        summarize(json.loads((ROOT / "results" / "device_eval.json").read_text()))
    else:
        summarize(measure())
