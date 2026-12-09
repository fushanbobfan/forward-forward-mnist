"""Pass/fail check for the in-situ (Section 9) experiment.

PASS when every on-chip run finished, the sigma = 0 on-chip runs reproduce the plain seed-17 runs exactly
(FF: 147-style energy and softmax errors of ff_3x1000_s17; backprop: bp_3x1000_s17), and
results/insitu.json holds every offline-deployment evaluation. Exit code 0 = PASS, 1 = FAIL, 2 = missing.

    python check_insitu.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SIGMAS, CHIPS, SEEDS = (0.5, 1.0), (1, 2), (17, 18, 19)


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    need = [f"ffchip_3x1000_s17_c{c}_sig{s:g}" for s in SIGMAS for c in CHIPS] + ["ffchip_3x1000_s17_c1_sig0"]
    need += [f"bpchip_3x1000_s17_c{c}_sig{s:g}_{b}" for s in SIGMAS for c in CHIPS for b in ("nominal", "aware")]
    need += ["bpchip_3x1000_s17_c1_sig0_nominal"]
    missing, problems = [], []
    runs = {}
    for tag in need:
        r = load(RES / "insitu" / f"{tag}.json")
        if not r or "final" not in r:
            missing.append(tag)
            continue
        if r["final"]["epochs_done"] != r["epochs"]:
            problems.append(f"{tag}: unfinished")
        runs[tag] = r["final"]
    summary = load(RES / "insitu.json")
    if summary is None:
        missing.append("results/insitu.json")
    if missing:
        print("INCOMPLETE: " + ", ".join(missing))
        return 2

    ff0, ffref = runs["ffchip_3x1000_s17_c1_sig0"], load(RES / "ff_3x1000_s17.json")["final"]
    for key in ("test_energy_errs", "test_softmax_errs"):
        if ff0[key] != ffref[key]:
            problems.append(f"FF on a sigma-0 chip: {key} {ff0[key]} vs {ffref[key]} for the plain run")
    bp0, bpref = runs["bpchip_3x1000_s17_c1_sig0_nominal"], load(RES / "bp_3x1000_s17.json")["final"]
    if bp0["test_errs"] != bpref["test_errs"]:
        problems.append(f"backprop on a sigma-0 chip: {bp0['test_errs']} vs {bpref['test_errs']} for the plain run")

    have = {(r["method"], r["sigma"], r["chip"], r["seed"]) for r in summary["records"]}
    for method in ("ff_offline", "bp_offline"):
        for s in SIGMAS:
            for c in CHIPS:
                for seed in SEEDS:
                    if (method, s, c, seed) not in have:
                        problems.append(f"insitu.json lacks {method} sigma {s} chip {c} seed {seed}")
    if problems:
        print("FAIL: " + "; ".join(problems))
        return 1
    print(f"PASS: {len(need)} on-chip runs finished, sigma-0 chips reproduce the plain runs exactly "
          f"(FF {ff0['test_energy_errs']} and {ff0['test_softmax_errs']} errors, backprop {bp0['test_errs']}), "
          "offline deployments complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
