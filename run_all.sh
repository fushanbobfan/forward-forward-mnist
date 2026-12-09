#!/usr/bin/env bash
# The first single-seed pass: the four baseline configurations at seed 17, one after another, then the check.
set -e
cd "$(dirname "$0")"
mkdir -p results/logs
python ff.py --hidden 1000 1000 1000 --epochs 60 --seed 17 --tag ff_3x1000_s17 > results/logs/ff_3x1000_s17.log 2>&1
python bp.py --hidden 1000 1000 1000 --epochs 20 --seed 17 --tag bp_3x1000_s17 > results/logs/bp_3x1000_s17.log 2>&1
python bp.py --hidden 2000 2000 2000 2000 --epochs 20 --seed 17 --tag bp_4x2000_s17 > results/logs/bp_4x2000_s17.log 2>&1
python ff.py --hidden 2000 2000 2000 2000 --epochs 60 --seed 17 --tag ff_4x2000_s17 > results/logs/ff_4x2000_s17.log 2>&1
python check.py | tee results/logs/check.log
