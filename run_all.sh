#!/usr/bin/env bash
# Runs the four baseline configurations one after another, then the check.
set -e
cd "$(dirname "$0")"
mkdir -p results/logs
python ff.py --hidden 1000 1000 1000 --epochs 60 --tag ff_3x1000 > results/logs/ff_3x1000.log 2>&1
python bp.py --hidden 1000 1000 1000 --epochs 20 --tag bp_3x1000 > results/logs/bp_3x1000.log 2>&1
python bp.py --hidden 2000 2000 2000 2000 --epochs 20 --tag bp_4x2000 > results/logs/bp_4x2000.log 2>&1
python ff.py --hidden 2000 2000 2000 2000 --epochs 60 --tag ff_4x2000 > results/logs/ff_4x2000.log 2>&1
python check.py | tee results/logs/check.log
