"""FF on backprop's 20-epoch schedule (seeds 17 to 19, both sizes): the same schedule shape as the 60-epoch runs (rate held
for the first half, then cut linearly towards zero, ff.gain), scaled to 20 epochs. With it, FF and backprop are compared
at the same number of epochs, which separates the cost of the method from the length of Hinton's schedule.

Resumable, like run_more_seeds.py; the last step writes results/schedule_check_summary.md (schedule_check.py).
About 50 minutes on 16 threads.

    python run_schedule_check.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = range(17, 20)
CONFIGS = [("ff_3x1000_e20", ["--hidden", "1000", "1000", "1000", "--epochs", "20"]),
           ("ff_4x2000_e20", ["--hidden", "2000", "2000", "2000", "2000", "--epochs", "20"])]


def finished(tag):
    try:
        r = json.loads((ROOT / "results" / f"{tag}.json").read_text())
    except (OSError, ValueError):
        return False
    return r.get("final", {}).get("epochs_done") == r.get("epochs")


def main():
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for stem, args in CONFIGS:
        for seed in SEEDS:
            tag = f"{stem}_s{seed}"
            if finished(tag):
                print(f"{time.strftime('%H:%M:%S')} {tag} already done", flush=True)
                continue
            print(f"{time.strftime('%H:%M:%S')} {tag}", flush=True)
            with open(logs / f"{tag}.log", "w") as log:
                subprocess.run([sys.executable, "ff.py", *args, "--seed", str(seed), "--tag", tag],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = subprocess.run([sys.executable, "schedule_check.py"], cwd=ROOT, capture_output=True, text=True)
    (logs / "schedule_check.log").write_text(summary.stdout + summary.stderr)
    print(summary.stdout + summary.stderr, flush=True)
    return summary.returncode


if __name__ == "__main__":
    sys.exit(main())
