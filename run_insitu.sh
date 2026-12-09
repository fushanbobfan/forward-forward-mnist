#!/usr/bin/env bash
# On-chip training for the Section 9 experiment, then the offline-deployment evaluation and the check.
# A sigma-0 chip run of each kind comes first: it must reproduce the plain seed-17 run exactly.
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
run bpchip_3x1000_s17_c1_sig0_nominal python bp.py --hidden $H --epochs 20 --seed 17 --chip 1 --chip_sigma 0
for s in 0.5 1; do
  for c in 1 2; do
    for b in nominal aware; do
      run "bpchip_3x1000_s17_c${c}_sig${s}_${b}" python bp.py --hidden $H --epochs 20 --seed 17 \
        --chip $c --chip_sigma $s --backward $b
    done
  done
done
run ffchip_3x1000_s17_c1_sig0 python ff.py --hidden $H --epochs 60 --seed 17 --chip 1 --chip_sigma 0
for s in 0.5 1; do
  for c in 1 2; do
    run "ffchip_3x1000_s17_c${c}_sig${s}" python ff.py --hidden $H --epochs 60 --seed 17 --chip $c --chip_sigma $s
  done
done
python insitu.py > results/logs/insitu.log 2>&1
python check_insitu.py | tee results/logs/check_insitu.log
