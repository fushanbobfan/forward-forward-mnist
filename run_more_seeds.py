"""Seeds 20 to 26 for FF and backprop at both sizes, so these four configurations have ten seeds each (17 to 26).

Resumable: a run whose results file records all of its epochs is skipped, and an unfinished one starts again. Logs go to
results/logs/<tag>.log, as with run_seeds.sh; the last step is the ten-seed check, logged to
results/logs/check_ten_seeds.log. About seven hours on 16 threads.

    python run_more_seeds.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = range(20, 27)
CONFIGS = [  # (tag stem, script, arguments), cheapest first within each seed
    ("bp_3x1000", "bp.py", ["--hidden", "1000", "1000", "1000", "--epochs", "20"]),
    ("bp_4x2000", "bp.py", ["--hidden", "2000", "2000", "2000", "2000", "--epochs", "20"]),
    ("ff_3x1000", "ff.py", ["--hidden", "1000", "1000", "1000", "--epochs", "60"]),
    ("ff_4x2000", "ff.py", ["--hidden", "2000", "2000", "2000", "2000", "--epochs", "60"]),
]


def finished(tag):
    """Done when the result file is complete and the weights are in runs/, which insitu_seeds.py loads."""
    try:
        r = json.loads((ROOT / "results" / f"{tag}.json").read_text())
    except (OSError, ValueError):
        return False
    return r.get("final", {}).get("epochs_done") == r.get("epochs") and (ROOT / "runs" / f"{tag}.pt").exists()


def main():
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for stem, script, args in CONFIGS:
            tag = f"{stem}_s{seed}"
            if finished(tag):
                print(f"{time.strftime('%H:%M:%S')} {tag} already done", flush=True)
                continue
            print(f"{time.strftime('%H:%M:%S')} {tag}", flush=True)
            with open(logs / f"{tag}.log", "w") as log:
                subprocess.run([sys.executable, script, *args, "--seed", str(seed), "--tag", tag],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    check = subprocess.run([sys.executable, "check.py", "--seeds", "17-26", "--groups",
                            *(stem for stem, _, _ in CONFIGS)], cwd=ROOT, capture_output=True, text=True)
    (logs / "check_ten_seeds.log").write_text(check.stdout + check.stderr)
    print(check.stdout + check.stderr, flush=True)
    return check.returncode


if __name__ == "__main__":
    sys.exit(main())
