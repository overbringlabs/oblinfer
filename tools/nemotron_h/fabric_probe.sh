#!/usr/bin/env bash
# B0 driver: build tools/nemotron_h/fabric_probe.cu with the local toolkit and print its CSV.
# Run on each host (supra and turbo) so the round prices describe that host's fabric.
#   ./fabric_probe.sh [rounds] [--load]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
nvcc=${NVCC:-$(command -v nvcc || true)}
[ -n "$nvcc" ] || nvcc=/usr/local/cuda/bin/nvcc
[ -x "$nvcc" ] || nvcc=/usr/local/cuda-13/bin/nvcc
out=${OUT:-/tmp/fabric_probe}
"$nvcc" -O2 -arch=sm_120 "$here/fabric_probe.cu" -o "$out"
FABRIC_HOST=${FABRIC_HOST:-$(hostname -s)} "$out" "$@"
