"""Pass/fail check for the MNIST baseline runs (three seeds per configuration unless --seeds says more).

PASS when every configuration has finished runs for the seeds (17, 18 and 19 by default) on checksum-verified MNIST
and every test error is below 2%, the bar Hinton (2022, footnote 7) sets for a learning procedure that works
about as well as backpropagation on permutation-invariant MNIST. Prints the mean and sample standard
deviation over seeds and, for each size where both are complete, the FF minus backprop gap with Welch's t-test.
Exit code 0 = PASS, 1 = FAIL, 2 = runs missing.

    python check.py
    python check.py --seeds 17-26 --groups ff_3x1000 ff_4x2000 bp_3x1000 bp_4x2000
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from scipy import stats

import mnist

ROOT = Path(__file__).resolve().parent
BAR = 2.0
GROUPS = {
    "ff_3x1000": ("test_energy_error_pct", "Hinton's released code setting"),
    "ff_4x2000": ("test_energy_error_pct", "paper Section 3.3: 1.36% after 60 epochs"),
    "bp_3x1000": ("test_error_pct", "paper Section 3.1: about 1.4%"),
    "bp_4x2000": ("test_error_pct", "paper Section 3.1: about 1.4%"),
    "bpnorm_3x1000": ("test_error_pct", "backprop with FF's row normalization"),
    "bpnorm_4x2000": ("test_error_pct", "backprop with FF's row normalization"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17-19", help="first-last, both included")
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), default=list(GROUPS))
    args = ap.parse_args()
    first, last = map(int, args.seeds.split("-"))
    seeds = range(first, last + 1)
    expected = {fname: md5 for fname, md5 in mnist.FILES.values()}
    problems, missing, complete = [], [], {}
    print(f"{'group':<14} " + " ".join(f"{'seed ' + str(s):>8}" for s in seeds) + f" {'mean':>6} {'sd':>5}  reference")
    for group in args.groups:
        key, ref = GROUPS[group]
        errs = []
        for seed in seeds:
            path = ROOT / "results" / f"{group}_s{seed}.json"
            r = json.loads(path.read_text()) if path.exists() else None
            if not r or "final" not in r:
                missing.append(f"{group}_s{seed}")
                errs.append(None)
                continue
            fin = r["final"]
            if fin.get("epochs_done") != r["epochs"]:
                problems.append(f"{group}_s{seed}: {fin.get('epochs_done')} of {r['epochs']} epochs")
            if r.get("mnist_md5") != expected:
                problems.append(f"{group}_s{seed}: MNIST checksums differ from the reference values")
            if fin[key] >= BAR:
                problems.append(f"{group}_s{seed}: test error {fin[key]:.2f}% is not below {BAR}%")
            errs.append(fin[key])
        cells = " ".join(f"{e:>8.2f}" if e is not None else f"{'-':>8}" for e in errs)
        done = [e for e in errs if e is not None]
        mean = f"{statistics.mean(done):>6.2f}" if done else f"{'-':>6}"
        sd = f"{statistics.stdev(done):>5.2f}" if len(done) > 1 else f"{'-':>5}"
        print(f"{group:<14} {cells} {mean} {sd}  {ref}")
        if len(done) == len(seeds):
            complete[group] = done
    for size in ("3x1000", "4x2000"):
        ff, bp = complete.get(f"ff_{size}"), complete.get(f"bp_{size}")
        if ff and bp and len(ff) > 1:
            t = stats.ttest_ind(ff, bp, equal_var=False)
            print(f"FF minus backprop, {size}: {statistics.mean(ff) - statistics.mean(bp):+.2f} points over "
                  f"{len(ff)} seeds each, Welch t {t.statistic:.2f}, p {t.pvalue:.3f}")
    if missing:
        print("INCOMPLETE: " + ", ".join(missing))
        return 2
    if problems:
        print("FAIL: " + "; ".join(problems))
        return 1
    print(f"PASS: {len(args.groups) * len(seeds)} runs finished on verified MNIST with test error below {BAR}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
