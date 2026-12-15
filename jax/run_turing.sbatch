#!/bin/bash -l
#SBATCH --job-name=sblm-jax-tinystories
#SBATCH --partition=quick,short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=sblm_jax_%j.log
#SBATCH --error=sblm_jax_%j.err

set -euo pipefail

module load slurm/current cuda
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export UV_CACHE_DIR="/scratch/$USER/uv_cache"
export HF_HOME="/scratch/$USER/hf_cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

RUN_DIR="/scratch/$USER/sblm_jax"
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
    --seq-len 64 \
    --emb-dim 128 \
    --hidden-dim 384 \
    --depth 8 \
    --n-heads 6 \
    --batch-size 128 \
    --steps 40000 \
    --eval-every 4000 \
    --lr 3e-4 \
    --dataset-size 200000 \
    --save-samples generated_samples.json

# Optional GPT-2 perplexity + Distinct-n evaluation
uv run --python 3.13 \
    --with torch \
    --with transformers \
    python eval_tinystories.py || echo "eval_tinystories.py skipped"
