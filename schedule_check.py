"""FF at 20 and 60 epochs against backprop at 20 epochs, seeds 17 to 19, both sizes: final validation and test error
(test measured once, after the last epoch) and the training multiply-accumulates of each whole run. FF is reported
with both of its tests (goodness and softmax), since the softmax test wins after 20 epochs.

Exit 0 when all runs are present.

    python schedule_check.py     # writes results/schedule_check.json and results/schedule_check_summary.md
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = [17, 18, 19]
TRAIN_IMAGES = 50_000


def ms(v):
    return f"{statistics.mean(v):.2f} ± {statistics.stdev(v) if len(v) > 1 else 0.0:.2f}"


def main():
    flops = json.loads((ROOT / "results" / "flops.json").read_text())
    rows, out, missing = [], {}, []
    for size in ("3x1000", "4x2000"):
        groups = [("FF, 20 epochs", f"ff_{size}_e20", "ff", 20), ("FF, 60 epochs", f"ff_{size}", "ff", 60),
                  ("Backprop, 20 epochs", f"bp_{size}", "bp", 20)]
        for label, stem, kind, epochs in groups:
            test, valid, test_sm, valid_sm = [], [], [], []
            for s in SEEDS:
                p = ROOT / "results" / f"{stem}_s{s}.json"
                if not p.exists():
                    missing.append(p.name)
                    continue
                fin = json.loads(p.read_text())["final"]
                if fin.get("epochs_done", epochs) != epochs:
                    missing.append(p.name + " (unfinished)")
                    continue
                if kind == "ff":
                    test.append(fin["test_energy_error_pct"])
                    valid.append(fin["valid_energy_errs"] / 100)
                    test_sm.append(fin["test_softmax_error_pct"])
                    valid_sm.append(fin["valid_softmax_errs"] / 100)
                else:
                    test.append(fin["test_error_pct"])
                    valid.append(fin["valid_errs"] / 100)
            macs = flops[size][f"{kind}_train"] * TRAIN_IMAGES * epochs
            rec = dict(size=size, label=label, epochs=epochs, macs=macs, n=len(test), test=test, valid=valid,
                       test_softmax=test_sm, valid_softmax=valid_sm)
            out[f"{size} {label}"] = rec
            if test:
                name = label + (", goodness test" if kind == "ff" else "")
                rows.append(f"| {size} | {name} | {macs / 1e12:.1f}T | {ms(valid)} | {ms(test)} | {len(test)} |")
                if kind == "ff":
                    rows.append(f"| {size} | {label}, softmax test | {macs / 1e12:.1f}T | {ms(valid_sm)} | "
                                f"{ms(test_sm)} | {len(test_sm)} |")
    text = "\n".join(["FF on backprop's 20-epoch schedule (same schedule shape, scaled) against the 60-epoch runs and "
                      "backprop. Mean ± standard deviation over seeds 17 to 19.", "",
                      "| Size | Run | Training MACs | Validation error (%) | Test error (%) | Seeds |",
                      "| --- | --- | --- | --- | --- | --- |", *rows, "",
                      "check: " + ("PASS, all runs present" if not missing else "MISSING " + ", ".join(missing))]) + "\n"
    (ROOT / "results" / "schedule_check.json").write_text(json.dumps(out, indent=1))
    (ROOT / "results" / "schedule_check_summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
