#!/bin/bash
#SBATCH --job-name=causal-video-dit
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:v100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

mkdir -p logs

# Activate your Conda environment (adjust path to match your cluster)
# source ~/.bashrc
# conda activate video-dit

export OMP_NUM_THREADS=4
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export PYTHONPATH=.

GPUS_PER_NODE=$(python -c 'import torch; print(torch.cuda.device_count())') || exit 1
if ! [[ "$GPUS_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
  echo "No CUDA devices are visible to the training job." >&2
  exit 1
fi
echo "Running on $(hostname) with ${GPUS_PER_NODE} visible CUDA devices"

exec python -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="${GPUS_PER_NODE}" \
  train.py \
  --config configs/v100_cluster.yaml
