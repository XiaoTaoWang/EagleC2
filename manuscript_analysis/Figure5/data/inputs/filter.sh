#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: bash %s INPUT OUTPUT\n' "$0" >&2
    exit 2
fi

filterSV -i "$1" -o "$2" \
    --high-res 200 \
    --high-res-cutoff 0.85 \
    --low-res-cutoff 0.85 \
    --low-res-min-support 2 \
    --low-res-single-support-cutoff 0.99999 \
    --reciprocal-prob-cutoff 0.8 \
    --max-gap 10 \
    --min-span-bins 10
