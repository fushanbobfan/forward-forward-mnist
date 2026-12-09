"""Pass/fail check for the device-effect runs.

PASS when all 12 runs of run_device.sh finished every epoch with the device settings their names state,
device.py wrote its summary, and every check of device_eval.py passed. Exit code 0 = PASS, 1 = FAIL,
2 = missing.

    python check_device.py
"""
import json
import sys
from pathlib import Path

from device import CONDITIONS, tags

ROOT = Path(__file__).resolve().parent


def main():
    missing, problems = [], []
    for label, read, write, bound in CONDITIONS:
        if not (read or write or bound):
            continue
        for tag in tags(read, write, bound):
            path = ROOT / "results" / f"{tag}.json"
            r = json.loads(path.read_text()) if path.exists() else None
            if not r or "final" not in r:
                missing.append(tag)
                continue
            if r["final"]["epochs_done"] != r["epochs"]:
                problems.append(f"{tag}: unfinished")
            if r.get("device") != dict(read=read, write=write, bound=bound):
                problems.append(f"{tag}: device settings {r.get('device')}")
    if not (ROOT / "results" / "device_summary.md").exists():
        missing.append("results/device_summary.md")
    checks = []
    evaluation = ROOT / "results" / "device_eval.json"
    if evaluation.exists():
        checks = json.loads(evaluation.read_text())["checks"]
        problems += [f"device_eval: {c['name']}" for c in checks if not c["ok"]]
    if not checks:
        missing.append("results/device_eval.json")
    if missing:
        print("INCOMPLETE: " + ", ".join(missing))
        return 2
    if problems:
        print("FAIL: " + "; ".join(problems))
        return 1
    print(f"PASS: 12 device-effect runs finished with the stated settings; summary written; "
          f"{len(checks)} retest checks of device_eval.py passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
