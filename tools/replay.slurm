#!/usr/bin/env bash
#SBATCH --job-name=relay
#SBATCH --nodes=3
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=124
#SBATCH --time=06:00:00
#SBATCH --output=relay-%j.log
set -euo pipefail
out=${1:?usage: sbatch tools/replay.slurm OUTPUT_DIR}
cd "$SLURM_SUBMIT_DIR"
srun --kill-on-bad-exit=0 --cpu-bind=cores bash tools/replay_node.sh "$out"
"${PYTHON:-python}" -m analysis.relay_model "$out"
