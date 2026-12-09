"""Pass/fail check for the weight-noise experiment.

PASS when results/noise.json holds every net x seed x readout x scope x noise x sigma x draw, when every
sigma = 0 entry equals the clean test error recorded by the training run, and when the figure exists.
Exit code 0 = PASS, 1 = FAIL, 2 = results missing.

    python check_noise.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 18, 19)
ARCHS = ("3x1000", "4x2000")
READOUTS = {"ff": [("goodness", "hidden"), ("softmax", "hidden"), ("softmax", "all")],
            "bp": [("output", "hidden"), ("output", "all")],
            "bpnorm": [("output", "hidden"), ("output", "all")]}
CLEAN_KEY = {"goodness": "test_energy_errs", "softmax": "test_softmax_errs", "output": "test_errs"}


def main():
    path = ROOT / "results" / "noise.json"
    if not path.exists():
        print("INCOMPLETE: results/noise.json is missing")
        return 2
    d = json.loads(path.read_text())
    have = {(r["net"], r["arch"], r["seed"], r["readout"], r["scope"], r["noise"], r["sigma"], r["draw"]): r["errors"]
            for r in d["records"]}
    problems, n_expected = [], 0
    for net, readouts in READOUTS.items():
        for arch in ARCHS:
            for seed in SEEDS:
                clean = json.loads((ROOT / "results" / f"{net}_{arch}_s{seed}.json").read_text())["final"]
                for readout, scope in readouts:
                    for noise in d["noises"]:
                        for sigma in d["sigmas"]:
                            for draw in range(1 if sigma == 0 else d["draws"]):
                                n_expected += 1
                                key = (net, arch, seed, readout, scope, noise, sigma, draw)
                                if key not in have:
                                    problems.append("missing " + "/".join(map(str, key)))
                                elif sigma == 0 and have[key] != clean[CLEAN_KEY[readout]]:
                                    problems.append(f"{key}: {have[key]} errors at sigma 0, training run says "
                                                    f"{clean[CLEAN_KEY[readout]]}")
    for ext in ("png", "pdf"):
        if not (ROOT / "results" / f"noise.{ext}").exists():
            problems.append(f"results/noise.{ext} is missing")
    print(f"{len(have)} records, {n_expected} expected")
    if problems:
        print("FAIL: " + "; ".join(problems[:10]) + (f" (+{len(problems) - 10} more)" if len(problems) > 10 else ""))
        return 1
    print("PASS: every combination present, sigma 0 reproduces each net's clean test error, figure written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
