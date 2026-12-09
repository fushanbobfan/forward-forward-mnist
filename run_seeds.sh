#!/usr/bin/env bash
# Three seeds per configuration: backprop, backprop with FF's row normalization, and FF.
# The FF seed-17 runs from run_all.sh are reused; everything else is trained here.
set -e
cd "$(dirname "$0")"
mkdir -p results/logs
run() {  # run <tag> <command...>
  local tag=$1
  shift
  echo "$(date +%H:%M:%S) $tag"
  "$@" --tag "$tag" > "results/logs/$tag.log" 2>&1
}
for s in 17 18 19; do
  for h in "1000 1000 1000" "2000 2000 2000 2000"; do
    d=$(echo $h | awk '{print NF "x" $1}')
    run "bp_${d}_s$s" python bp.py --hidden $h --epochs 20 --seed $s
    run "bpnorm_${d}_s$s" python bp.py --hidden $h --epochs 20 --seed $s --normrows
  done
done
for s in 18 19; do
  run "ff_3x1000_s$s" python ff.py --hidden 1000 1000 1000 --epochs 60 --seed $s
done
for s in 18 19; do
  run "ff_4x2000_s$s" python ff.py --hidden 2000 2000 2000 2000 --epochs 60 --seed $s
done
python check.py | tee results/logs/check_seeds.log
