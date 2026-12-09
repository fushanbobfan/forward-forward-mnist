"""Summary of the device-effect runs (run_device.sh): results/device_summary.md and results/device.json.

All runs train 3 x 1000 nets (seed 17) on chip 1 with sigma = 0.5 gain errors, adding chip.Device effects:
read noise, write noise, soft bounds, and all three together. The "none" row is the on-chip run of the
in-situ experiment without device effects. Errors are test errors measured on the same chip, with the same
read noise when there is any.

    python device.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONDITIONS = [  # label, read, write, bound
    ("none (fixed gain errors only)", 0, 0, 0),
    ("read noise 0.2", 0.2, 0, 0),
    ("read noise 0.5", 0.5, 0, 0),
    ("write noise 1", 0, 1, 0),
    ("soft bounds at 10/sqrt(fan-in)", 0, 0, 10),
    ("soft bounds at 5/sqrt(fan-in)", 0, 0, 5),
    ("read 0.2 + write 1 + bounds at 10", 0.2, 1, 10),
]


def tags(read, write, bound):
    if not (read or write or bound):
        return ("insitu/ffchip_3x1000_s17_c1_sig0.5", "insitu/bpchip_3x1000_s17_c1_sig0.5_nominal")
    suffix = f"r{read:g}_w{write:g}_b{bound:g}"
    return (f"device/ffdev_3x1000_s17_c1_sig0.5_{suffix}", f"device/bpdev_3x1000_s17_c1_sig0.5_nominal_{suffix}")


def main():
    rows, out = [], []
    for label, read, write, bound in CONDITIONS:
        ff_tag, bp_tag = tags(read, write, bound)
        ff = json.loads((ROOT / "results" / f"{ff_tag}.json").read_text())["final"]
        bp = json.loads((ROOT / "results" / f"{bp_tag}.json").read_text())["final"]
        out.append(dict(condition=label, read=read, write=write, bound=bound,
                        ff_goodness=ff["test_energy_error_pct"], ff_softmax=ff["test_softmax_error_pct"],
                        bp=bp["test_error_pct"]))
        rows.append(f"| {label} | {ff['test_energy_error_pct']:.2f} | {ff['test_softmax_error_pct']:.2f} | "
                    f"{bp['test_error_pct']:.2f} |")
    (ROOT / "results" / "device.json").write_text(json.dumps(out, indent=1))
    text = ("Test error (%) on chip 1 (sigma = 0.5 gain errors), 3 x 1000 nets trained on the chip, seed 17. "
            "Clean nets: FF 1.47 (goodness), backprop 1.50.\n\n"
            "| Device effects | FF, goodness test | FF, softmax test | Backprop, chip-unaware backward |\n"
            "| --- | --- | --- | --- |\n" + "\n".join(rows) + "\n")
    (ROOT / "results" / "device_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
