#!/usr/bin/env bash
# Run once on each allocated Linux node, from the project root.
set -euo pipefail
out=${1:?usage: bash tools/replay_node.sh OUTPUT_DIR NODE_NUMBER}
node=${2:-$(( ${SLURM_PROCID:?supply node number 1, 2 or 3} + 1 ))}
threads=${WORKERS:-${SLURM_CPUS_PER_TASK:-124}}
export MPLBACKEND=Agg
# Never let concurrent nodes populate one Numba cache on the network share.
scratch=$(mktemp -d "${TMPDIR:-/tmp}/relay-${node}.XXXXXXXX")
export NUMBA_CACHE_DIR="$scratch/numba"
export MPLCONFIGDIR="$scratch/mpl"
echo "Starting shard $node on $(hostname) with up to $threads workers"
exec "${PYTHON:-python}" -u tools/run_replay.py run --out "$out" --node "$node" --workers "$threads"
