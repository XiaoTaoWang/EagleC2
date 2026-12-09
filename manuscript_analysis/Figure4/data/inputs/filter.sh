#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
prediction=HCC1954-Arima-allReps-filtered_ICE.stage2.SV_calls.txt

filterSV -i "$prediction" -o "${prediction%.txt}.filtered.txt" \
    --high-res 1000 --high-res-cutoff 0.5 --low-res-cutoff 0.5 \
    --low-res-min-support 3 --min-span-length 5000
