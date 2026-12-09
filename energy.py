"""Energy of one training run of FF and of backprop, read from the processor's own RAPL energy counters.

Windows exposes the counters of the AMD Ryzen AI Max+ 395 used here as the "Energy Meter" performance counters: a cumulative
energy in picowatt-hours and a time in milliseconds per domain. RAPL_Package0_PKG is the whole package (cores, GPU,
memory controller); "CPU Power" is the cores. Seed 17 of each configuration is trained again with the same code
(results/energy/<tag>.json, so the results the report uses stay as they are). Around every run the package is read
idle for BASELINE seconds before and after, and the net energy of a run is its energy minus the mean idle power times
its length. The steady load of other programs is in both idle windows and is
subtracted with them. A run counts only when the machine stayed on AC power, other processes used at most MAX_BACKGROUND
of the CPU during the run and no more than BURST above their share in the idle windows, and the two idle powers differ by
at most MAX_DRIFT_W; otherwise the script exits with code 3, to be run again later.

Before each run the script waits until the load of other processes has been steady for STEADY_MINUTES minutes in a row
(each minute below STEADY_MAX of the CPU, the minutes within STEADY_SPREAD of each other), so it starts only when no other
job is running. Left alone, the machine used here sat near 13% of the CPU, steadily, so the gate is on steadiness
rather than on a low level. Resumable: a
configuration with a valid results/energy/<tag>_energy.json is skipped. The last step writes results/energy.json and
results/energy_summary.md. About 70 minutes of runs on 16 threads, after the wait.

    python energy.py                 # the four runs of seed 17
    python energy.py --smoke DIR     # one short run of each script, written under DIR, to check the measurement
"""
import argparse
import ctypes
import json
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import win32pdh
import win32process

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "energy"
DOMAINS = ["RAPL_Package0_PKG", "CPU Power", "GPU Power"]
PWH_TO_J = 3.6e-9
BASELINE = 120
MAX_BACKGROUND, BURST = 0.25, 0.05
MAX_DRIFT_W = 4.0
STEADY_MAX, STEADY_SPREAD, STEADY_MINUTES = 0.20, 0.03, 5
CONFIGS = [  # (tag stem, script, arguments), cheapest first
    ("bp_3x1000", "bp.py", ["--hidden", "1000", "1000", "1000", "--epochs", "20"]),
    ("ff_3x1000", "ff.py", ["--hidden", "1000", "1000", "1000", "--epochs", "60"]),
    ("bp_4x2000", "bp.py", ["--hidden", "2000", "2000", "2000", "2000", "--epochs", "20"]),
    ("ff_4x2000", "ff.py", ["--hidden", "2000", "2000", "2000", "2000", "--epochs", "60"]),
]


class Meter:
    """Cumulative energy (J) and time (s) of each domain, from one PDH query."""

    def __init__(self):
        self.query = win32pdh.OpenQuery()
        self.counters = {d: (win32pdh.AddCounter(self.query, rf"\Energy Meter({d})\Energy"),
                             win32pdh.AddCounter(self.query, rf"\Energy Meter({d})\Time")) for d in DOMAINS}

    def read(self):
        win32pdh.CollectQueryData(self.query)
        out = {}
        for d, (e, t) in self.counters.items():
            energy = win32pdh.GetFormattedCounterValue(e, win32pdh.PDH_FMT_LARGE)[1]
            ms = win32pdh.GetFormattedCounterValue(t, win32pdh.PDH_FMT_LARGE)[1]
            out[d] = {"energy_j": energy * PWH_TO_J, "time_s": ms / 1000}
        return out


def busy_seconds():
    t = psutil.cpu_times()
    return sum(t) - t.idle


def child_cpu_seconds(child):
    """User and kernel time of a finished child, read from its process handle (the training scripts start no
    processes of their own)."""
    t = win32process.GetProcessTimes(int(child._handle))
    return (t["UserTime"] + t["KernelTime"]) / 1e7


def on_ac():
    b = psutil.sensors_battery()
    return b is None or b.power_plugged


def delta(a, b):
    return {d: {"energy_j": b[d]["energy_j"] - a[d]["energy_j"], "time_s": b[d]["time_s"] - a[d]["time_s"]}
            for d in DOMAINS}


def idle_window(meter, seconds):
    """Mean power of each domain and the share of the CPU that other processes used, over an idle window."""
    a, busy_a, wall_a = meter.read(), busy_seconds(), time.monotonic()
    ac = True
    end = wall_a + seconds
    while time.monotonic() < end:
        time.sleep(min(5.0, end - time.monotonic()))
        ac = ac and on_ac()
    b, busy_b, wall_b = meter.read(), busy_seconds(), time.monotonic()
    d = delta(a, b)
    return {"seconds": wall_b - wall_a, "ac": ac,
            "power_w": {k: v["energy_j"] / v["time_s"] for k, v in d.items()},
            "background_share": (busy_b - busy_a) / ((wall_b - wall_a) * psutil.cpu_count())}


def measured_run(meter, command, cwd, log_path):
    """Runs one training command and returns its energy, length and the CPU share other processes used meanwhile."""
    trace, done = [], threading.Event()
    with open(log_path, "w") as log:
        a, busy_a, wall_a = meter.read(), busy_seconds(), time.monotonic()
        child = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        ac = {"ok": True}

        def sample():
            last = a
            while not done.wait(5.0):
                r = meter.read()
                step = delta(last, r)
                trace.append([round(time.monotonic() - wall_a, 1)] +
                             [round(step[d]["energy_j"] / step[d]["time_s"], 2) if step[d]["time_s"] else None
                              for d in DOMAINS])
                last = r
                ac["ok"] = ac["ok"] and on_ac()
                (OUT / "heartbeat.txt").write_text(f"{time.strftime('%H:%M:%S')} {command[1]} {len(trace)}\n")

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        code = child.wait()
        b, busy_b, wall_b = meter.read(), busy_seconds(), time.monotonic()
        own = child_cpu_seconds(child)
        done.set()
        sampler.join()
    if code:
        raise SystemExit(f"{command[1]} exited with {code}; see {log_path}")
    seconds = wall_b - wall_a
    return {"seconds": seconds, "ac": ac["ok"], "energy": delta(a, b), "trace": trace, "own_cpu_s": own,
            "background_share": max(0.0, (busy_b - busy_a) - own) / (seconds * psutil.cpu_count())}


def wait_for_steady(label):
    """Returns once the CPU share of other processes has stayed steady for STEADY_MINUTES one-minute windows."""
    shares = []
    while True:
        busy_a, wall_a = busy_seconds(), time.monotonic()
        time.sleep(60)
        share = (busy_seconds() - busy_a) / ((time.monotonic() - wall_a) * psutil.cpu_count())
        shares = (shares + [share])[-STEADY_MINUTES:] if on_ac() else []
        steady = (len(shares) == STEADY_MINUTES and max(shares) < STEADY_MAX
                  and max(shares) - min(shares) < STEADY_SPREAD)
        (OUT / "heartbeat.txt").write_text(f"{time.strftime('%H:%M:%S')} waiting before {label}: other CPU "
                                           f"{share:.1%}, last minutes {[round(100 * s, 1) for s in shares]}\n")
        if steady:
            return


def keep_awake():
    """Ask Windows not to sleep while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)."""
    ctypes.windll.kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def measure(meter, stem, script, args, tag, baseline):
    pre = idle_window(meter, baseline)
    run = measured_run(meter, [sys.executable, script, *args, "--seed", "17", "--tag", tag], ROOT,
                       Path(str(ROOT / "results" / tag) + "_train.log"))
    post = idle_window(meter, baseline)
    idle = {d: (pre["power_w"][d] + post["power_w"][d]) / 2 for d in DOMAINS}
    net = {d: run["energy"][d]["energy_j"] - idle[d] * run["energy"][d]["time_s"] for d in DOMAINS}
    drift = abs(pre["power_w"]["RAPL_Package0_PKG"] - post["power_w"]["RAPL_Package0_PKG"])
    background = max(pre["background_share"], run["background_share"], post["background_share"])
    burst = run["background_share"] - max(pre["background_share"], post["background_share"])
    problems = [p for p, bad in (("not on AC power", not (pre["ac"] and run["ac"] and post["ac"])),
                                 (f"other processes used {background:.1%} of the CPU", background > MAX_BACKGROUND),
                                 (f"other processes used {burst:.1%} more of the CPU during the run than idle",
                                  burst > BURST),
                                 (f"idle package power drifted {drift:.1f} W", drift > MAX_DRIFT_W)) if bad]
    return {"stem": stem, "tag": tag, "seconds": run["seconds"], "own_cpu_s": run["own_cpu_s"],
            "gross_j": {d: run["energy"][d]["energy_j"] for d in DOMAINS}, "idle_w": idle, "net_j": net,
            "pre": pre, "post": post, "background_share": run["background_share"], "valid": not problems,
            "problems": problems, "trace_columns": ["t_s"] + [f"{d}_w" for d in DOMAINS], "trace": run["trace"]}


def same_result(stem):
    """Whether the rerun reproduced the test errors of the seed-17 run the report uses."""
    new = json.loads((OUT / f"{stem}_s17.json").read_text())["final"]
    old = json.loads((ROOT / "results" / f"{stem}_s17.json").read_text())["final"]
    keys = [k for k in ("test_errs", "test_energy_errs", "test_softmax_errs") if k in old]
    return all(new.get(k) == old[k] for k in keys), {k: (old[k], new.get(k)) for k in keys}


def summary(records):
    rows = {r["stem"]: r for r in records}
    lines = ["# Energy of one training run (seed 17), from the RAPL counters", "",
             f"Machine: {platform.processor()}, {psutil.cpu_count()} logical CPUs, 16 threads per run; Windows power "
             f"scheme: {scheme()}. Net energy is the run's energy minus the mean idle power of the {BASELINE} s before "
             "and after it, times the run's length.", "",
             "| Run | Minutes | Package net (kJ) | Cores net (kJ) | Package gross (kJ) | Idle package (W) | Other CPU use | "
             "Same test errors |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for stem in (c[0] for c in CONFIGS):
        r = rows[stem]
        lines.append(f"| {stem} | {r['seconds'] / 60:.2f} | {r['net_j']['RAPL_Package0_PKG'] / 1e3:.1f} | "
                     f"{r['net_j']['CPU Power'] / 1e3:.1f} | {r['gross_j']['RAPL_Package0_PKG'] / 1e3:.1f} | "
                     f"{r['idle_w']['RAPL_Package0_PKG']:.1f} | {r['background_share']:.1%} | {r['same_result']} |")
    for size in ("3x1000", "4x2000"):
        ff, bp = rows[f"ff_{size}"], rows[f"bp_{size}"]
        lines.append("")
        lines.append(f"- {size}: FF over backprop, package net energy {ff['net_j']['RAPL_Package0_PKG'] / bp['net_j']['RAPL_Package0_PKG']:.2f} "
                     f"times, cores {ff['net_j']['CPU Power'] / bp['net_j']['CPU Power']:.2f} times, run time "
                     f"{ff['seconds'] / bp['seconds']:.2f} times.")
    return "\n".join(lines) + "\n"


def scheme():
    """The active power scheme's GUID and name; powercfg prints in the console code page, so read bytes."""
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True).stdout
        m = re.search(rb"([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})\s*\(([^)]*)\)", out)
        return f"{m.group(1).decode()} ({m.group(2).decode('ascii', 'replace')})" if m else "unknown"
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=Path, default=None)
    args = ap.parse_args()
    meter = Meter()
    meter.read()
    if args.smoke:
        args.smoke.mkdir(parents=True, exist_ok=True)
        global OUT
        OUT = args.smoke
        for stem, script, extra in [("bp_3x1000", "bp.py", ["--hidden", "1000", "1000", "1000", "--epochs", "1"]),
                                    ("ff_3x1000", "ff.py", ["--hidden", "1000", "1000", "1000", "--epochs", "1",
                                                            "--limit", "60"])]:
            r = measure(meter, stem, script, extra, str(args.smoke / f"{stem}_s17"), 15)
            r.pop("trace")
            print(json.dumps(r, indent=1), flush=True)
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "energy").mkdir(parents=True, exist_ok=True)
    records = []
    for stem, script, extra in CONFIGS:
        path = OUT / f"{stem}_s17_energy.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r.get("valid"):
                print(f"{time.strftime('%H:%M:%S')} {stem} already measured", flush=True)
                records.append(r)
                continue
        print(f"{time.strftime('%H:%M:%S')} {stem}: waiting for a steady machine", flush=True)
        wait_for_steady(stem)
        keep_awake()
        print(f"{time.strftime('%H:%M:%S')} {stem}: measuring", flush=True)
        r = measure(meter, stem, script, extra, f"energy/{stem}_s17", BASELINE)
        path.write_text(json.dumps(r, indent=1))  # the measurement first, then the extras
        try:
            r["same_result"], r["test_errors_old_new"] = same_result(stem)
        except Exception as e:
            r["same_result"], r["test_errors_old_new"] = None, f"not compared: {e}"
        r["scheme"] = scheme()
        path.write_text(json.dumps(r, indent=1))
        print(f"{time.strftime('%H:%M:%S')} {stem}: {r['seconds'] / 60:.2f} min, package net "
              f"{r['net_j']['RAPL_Package0_PKG'] / 1e3:.1f} kJ, other CPU {r['background_share']:.1%}, "
              f"valid {r['valid']} {r['problems']}", flush=True)
        if not r["valid"]:
            return 3
        records.append(r)
    (ROOT / "results" / "energy.json").write_text(json.dumps(
        {r["stem"]: {k: v for k, v in r.items() if k != "trace"} for r in records}, indent=1))
    (ROOT / "results" / "energy_summary.md").write_text(summary(records), encoding="utf-8")
    print(summary(records), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
