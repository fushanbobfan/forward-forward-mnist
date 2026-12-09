"""Seeds 18 to 21 for the on-chip runs of Table III (3 x 1000, chips 1 and 2, sigma 0.5 and 1), so each on-chip cell
has five training seeds (17 to 21). Backprop's backward pass goes through the stored weights ("nominal"), as in the
report; the "aware" upper bound keeps its single seed-17 run.

Resumable: a run whose results file records all of its epochs is skipped, and an unfinished one starts again. Backprop
runs go first (about 3 minutes each), then FF (about 15 minutes each), seed by seed. Logs go to
results/logs/<tag>.log. The last step writes the five-seed summary (insitu_seeds.py). About five hours on 16 threads.

    python run_chip_seeds.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = range(18, 22)
SIGMAS = ["0.5", "1"]
CHIPS = [1, 2]
HIDDEN = ["--hidden", "1000", "1000", "1000"]


def jobs():
    for kind in ("bp", "ff"):
        for seed in SEEDS:
            for s in SIGMAS:
                for c in CHIPS:
                    if kind == "bp":
                        tag = f"bpchip_3x1000_s{seed}_c{c}_sig{s}_nominal"
                        cmd = ["bp.py", *HIDDEN, "--epochs", "20", "--seed", str(seed), "--chip", str(c),
                               "--chip_sigma", s, "--backward", "nominal", "--tag", tag]
                    else:
                        tag = f"ffchip_3x1000_s{seed}_c{c}_sig{s}"
                        cmd = ["ff.py", *HIDDEN, "--epochs", "60", "--seed", str(seed), "--chip", str(c),
                               "--chip_sigma", s, "--tag", tag]
                    yield tag, cmd


def finished(tag):
    try:
        r = json.loads((ROOT / "results" / "insitu" / f"{tag}.json").read_text())
    except (OSError, ValueError):
        return False
    return r.get("final", {}).get("epochs_done") == r.get("epochs")


def main():
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for tag, cmd in jobs():
        if finished(tag):
            print(f"{time.strftime('%H:%M:%S')} {tag} already done", flush=True)
            continue
        print(f"{time.strftime('%H:%M:%S')} {tag}", flush=True)
        with open(logs / f"{tag}.log", "w") as log:
            subprocess.run([sys.executable, *cmd], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = subprocess.run([sys.executable, "insitu_seeds.py"], cwd=ROOT, capture_output=True, text=True)
    (logs / "insitu_seeds.log").write_text(summary.stdout + summary.stderr)
    print(summary.stdout + summary.stderr, flush=True)
    return summary.returncode


if __name__ == "__main__":
    sys.exit(main())
