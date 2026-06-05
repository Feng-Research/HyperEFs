#!/usr/bin/env bash
# Build (if needed) and run HyperEF-CUDA on a hypergraph.
#
# Usage:
#   ./run.sh                         # default: data/sample.hgr, R=1.0, L=1, 4 GPUs
#   ./run.sh data/Titan18.hgr        # custom input
#   ./run.sh data/Titan18.hgr 1.0 2 4
#
# Args: <input.hgr> <R in (0,1]> <L levels> <num_gpus>

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

INPUT="${1:-data/sample.hgr}"
R="${2:-1.0}"
L="${3:-1}"
NGPUS="${4:-4}"

make hyperef

./hyperef "$INPUT" "$R" "$L" "$NGPUS"
