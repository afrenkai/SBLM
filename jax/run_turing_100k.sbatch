#!/bin/bash -l
#SBATCH --job-name=sblm-jax-100k
#SBATCH --partition=quick,short
#SBATCH --constraint="A100|L40S"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=sblm_jax_100k_%j.log
#SBATCH --error=sblm_jax_100k_%j.err

set -euo pipefail

module load slurm/current cuda
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export UV_CACHE_DIR="/scratch/$USER/uv_cache"
export HF_HOME="/scratch/$USER/hf_cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

RUN_DIR="/scratch/$USER/sblm_jax_100k"
mkdir -p "$RUN_DIR" "$UV_CACHE_DIR" "$HF_HOME"
cd "$RUN_DIR"

nvidia-smi || true

uv run --python 3.13 \
    --with "jax[cuda12]" \
    --with equinox \
    --with optax \
    --with datasets \
    --with tokenizers \
    python driver_main.py \
    --vocab-size 4096 \
    --seq-len 128 \
    --emb-dim 128 \
    --hidden-dim 512 \
    --depth 12 \
    --n-heads 8 \
    --batch-size 128 \
    --steps 100000 \
    --eval-every 4000 \
    --lr 2e-4 \
    --dataset-size 500000 \
    --save-samples generated_samples.json

uv run --python 3.13 \
    --with torch \
    --with transformers \
    python eval_tinystories.py || echo "eval_tinystories.py skipped"
