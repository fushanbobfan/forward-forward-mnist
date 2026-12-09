"""Pass/fail check for the label-row experiment.

PASS when results/label_rows.json holds every FF net x condition x noise x sigma x draw x readout, when
sigma = 0 reproduces each net's clean test error under both conditions, and when the figure exists.
Exit code 0 = PASS, 1 = FAIL, 2 = results missing.

    python check_label_rows.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLEAN_KEY = {"goodness": "test_energy_errs", "softmax": "test_softmax_errs"}


def main():
    path = ROOT / "results" / "label_rows.json"
    if not path.exists():
        print("INCOMPLETE: results/label_rows.json is missing")
        return 2
    d = json.loads(path.read_text())
    have = {(r["arch"], r["seed"], r["condition"], r["noise"], r["sigma"], r["draw"], r["readout"]): r["errors"]
            for r in d["records"]}
    problems, n = [], 0
    for arch in ("3x1000", "4x2000"):
        for seed in (17, 18, 19):
            clean = json.loads((ROOT / "results" / f"ff_{arch}_s{seed}.json").read_text())["final"]
            for cond in d["conditions"]:
                for noise in d["noises"]:
                    for sigma in d["sigmas"]:
                        for draw in range(1 if sigma == 0 else d["draws"]):
                            for readout in ("goodness", "softmax"):
                                n += 1
                                key = (arch, seed, cond, noise, sigma, draw, readout)
                                if key not in have:
                                    problems.append("missing " + "/".join(map(str, key)))
                                elif sigma == 0 and have[key] != clean[CLEAN_KEY[readout]]:
                                    problems.append(f"{key}: {have[key]} at sigma 0, clean run has "
                                                    f"{clean[CLEAN_KEY[readout]]}")
    for ext in ("png", "pdf"):
        if not (ROOT / "results" / f"label_rows.{ext}").exists():
            problems.append(f"results/label_rows.{ext} is missing")
    print(f"{len(have)} records, {n} expected")
    if problems:
        print("FAIL: " + "; ".join(problems[:10]))
        return 1
    print("PASS: every combination present, sigma 0 reproduces each clean error, figure written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
