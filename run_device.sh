#!/usr/bin/env bash
# Device effects on top of chip 1 at sigma 0.5 (3 x 1000, seed 17): one effect at a time, then all three.
# FF and backprop with a chip-unaware backward pass, then the summary, the retests and the check.
set -e
cd "$(dirname "$0")"
mkdir -p results/logs
run() {  # run <tag> <command...>
  local tag=$1
  shift
  echo "$(date +%H:%M:%S) $tag"
  "$@" --tag "$tag" > "results/logs/$tag.log" 2>&1
}
H="1000 1000 1000"
CHIP="--chip 1 --chip_sigma 0.5 --seed 17"
CONDITIONS=("0.2 0 0" "0.5 0 0" "0 1 0" "0 0 10" "0 0 5" "0.2 1 10")
for cond in "${CONDITIONS[@]}"; do
  read -r r w b <<< "$cond"
  run "bpdev_3x1000_s17_c1_sig0.5_nominal_r${r}_w${w}_b${b}" python bp.py --hidden $H --epochs 20 $CHIP \
    --backward nominal --read_noise $r --write_noise $w --bound $b
done
for cond in "${CONDITIONS[@]}"; do
  read -r r w b <<< "$cond"
  run "ffdev_3x1000_s17_c1_sig0.5_r${r}_w${w}_b${b}" python ff.py --hidden $H --epochs 60 $CHIP \
    --read_noise $r --write_noise $w --bound $b
done
python device.py > results/logs/device.log 2>&1
python device_eval.py > results/logs/device_eval.log 2>&1
python check_device.py | tee results/logs/check_device.log
