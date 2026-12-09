"""Validation error against cumulative training compute, from the logs the ten-seed runs already kept: FF checks the
10,000 validation images every 5 epochs (goodness and softmax tests), backprop every epoch. Training compute is the
multiply-accumulates per training image (results/flops.json) times 50,000 images per epoch. Each method runs its own
schedule: FF 60 epochs with the learning rate held for 30 and then cut linearly towards zero, backprop 20 epochs of
Adam at a fixed rate, so a point on the FF curve is a point in its 60-epoch run, not the end of a shorter run.

Compute to reach a target is read where the seed mean first reaches it. Test data are not used.

    python compute_curve.py     # writes results/compute_curve.json and results/compute_curve_summary.md
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = range(17, 27)
TRAIN_IMAGES = 50_000
N_VALID = 10_000
SIZES = ["3x1000", "4x2000"]
TARGETS = [2.0, 1.8, 1.7, 1.65, 1.6]


def load(stem, seed):
    return json.loads((ROOT / "results" / f"{stem}_s{seed}.json").read_text())


def main():
    flops = json.loads((ROOT / "results" / "flops.json").read_text())
    out, lines = {}, ["Validation error (%) against cumulative training multiply-accumulates, mean ± standard deviation "
                      "over seeds 17 to 26 (10,000 validation images; FF checks every 5 epochs).", ""]
    for size in SIZES:
        per_epoch = {"ff": flops[size]["ff_train"] * TRAIN_IMAGES, "bp": flops[size]["bp_train"] * TRAIN_IMAGES}
        curves = {}
        ff_runs = [load(f"ff_{size}", s) for s in SEEDS]
        bp_runs = [load(f"bp_{size}", s) for s in SEEDS]
        for key, field in (("ff_goodness", "valid_energy_errs"), ("ff_softmax", "valid_softmax_errs")):
            epochs = [c["epoch"] for c in ff_runs[0]["checks"]]
            pts = []
            for i, e in enumerate(epochs):
                v = [100 * r["checks"][i][field] / N_VALID for r in ff_runs]
                assert all(r["checks"][i]["epoch"] == e for r in ff_runs)
                pts.append(dict(epoch=e, macs=per_epoch["ff"] * e, mean=statistics.mean(v), sd=statistics.stdev(v),
                                n=len(v)))
            curves[key] = pts
        pts = []
        for i in range(len(bp_runs[0]["history"])):
            e = bp_runs[0]["history"][i]["epoch"]
            v = [100 * r["history"][i]["valid_errs"] / N_VALID for r in bp_runs]
            pts.append(dict(epoch=e, macs=per_epoch["bp"] * e, mean=statistics.mean(v), sd=statistics.stdev(v), n=len(v)))
        curves["bp"] = pts
        reach = {}
        for target in TARGETS:
            row = {}
            for key, pts_k in curves.items():
                hit = next((p for p in pts_k if p["mean"] <= target), None)
                row[key] = None if hit is None else dict(epoch=hit["epoch"], macs=hit["macs"])
            reach[str(target)] = row
        out[size] = dict(per_epoch_macs=per_epoch, curves=curves, reach=reach)
        lines += [f"## {size}", "",
                  f"Training compute per epoch: FF {per_epoch['ff'] / 1e12:.2f}T, backprop {per_epoch['bp'] / 1e12:.2f}T "
                  "multiply-accumulates.", "",
                  "| Method | " + " | ".join(f"epoch {p['epoch']}" for p in curves["ff_goodness"]) + " |",
                  "| --- | " + " | ".join("---" for _ in curves["ff_goodness"]) + " |"]
        for key, label in (("ff_goodness", "FF goodness test"), ("ff_softmax", "FF softmax test")):
            lines.append(f"| {label} | " + " | ".join(f"{p['mean']:.2f} ± {p['sd']:.2f}" for p in curves[key]) + " |")
        lines += ["", "| Backprop | " + " | ".join(f"epoch {p['epoch']}" for p in curves["bp"]) + " |",
                  "| --- | " + " | ".join("---" for _ in curves["bp"]) + " |",
                  "| validation error | " + " | ".join(f"{p['mean']:.2f} ± {p['sd']:.2f}" for p in curves["bp"]) + " |",
                  "", "First epoch at which the seed mean reaches each validation error, with the training compute so far:",
                  "", "| Target | FF goodness test | FF softmax test | Backprop | FF goodness / backprop |",
                  "| --- | --- | --- | --- | --- |"]
        for target in TARGETS:
            row = reach[str(target)]

            def fmt(h):
                return "not reached" if h is None else f"epoch {h['epoch']}, {h['macs'] / 1e12:.1f}T"
            ratio = (f"{row['ff_goodness']['macs'] / row['bp']['macs']:.1f}"
                     if row["ff_goodness"] and row["bp"] else "-")
            lines.append(f"| {target:.2f}% | {fmt(row['ff_goodness'])} | {fmt(row['ff_softmax'])} | {fmt(row['bp'])} | "
                         f"{ratio} |")
        lines.append("")
    (ROOT / "results" / "compute_curve.json").write_text(json.dumps(out, indent=1))
    text = "\n".join(lines)
    (ROOT / "results" / "compute_curve_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
