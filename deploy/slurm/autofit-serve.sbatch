#!/bin/bash
#SBATCH --job-name=autofit-serve
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=autofit-serve-%j.log

# autofit-serve on one GPU of a SLURM cluster, for AUTOFIT_BACKEND=remote
# (docs/reference.md, "Open-weights models"). Add --partition for your cluster.
#
#   export AUTOFIT_REMOTE_TOKEN=$(openssl rand -hex 32)   # keep it for the client
#   sbatch --export=ALL deploy/slurm/autofit-serve.sbatch
#
# The log names the node. From the machine that runs Autofit:
#   ssh -N -L 8765:<node>:8765 <login-host>
#   AUTOFIT_REMOTE_URL=http://localhost:8765
#
# Needs an environment with `autofit[open-weights]` (AUTOFIT_ENV, a conda env
# here) and the TabPFN licence accepted once (the `tabpfn` package asks).
# Conda's activation scripts read unset variables: activate before `set -u`.
eval "$(conda shell.bash hook)"
conda activate "${AUTOFIT_ENV:-autofit-serve}"
set -euo pipefail
: "${AUTOFIT_REMOTE_TOKEN:?set AUTOFIT_REMOTE_TOKEN before sbatch}"
echo "autofit-serve on $(hostname), job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec autofit-serve --host 0.0.0.0 --port "${PORT:-8765}" --model "${MODEL:-v3.5}" --device cuda
