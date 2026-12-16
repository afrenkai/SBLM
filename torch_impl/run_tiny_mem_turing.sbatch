#!/bin/bash -l
#SBATCH --job-name=sblm-mem-1k
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/sblm_torch_mem1k/run_%j.log
#SBATCH --error=/scratch/%u/sblm_torch_mem1k/run_%j.err

set -euo pipefail
module load slurm/current cuda

export PATH="/home/afrenk/SBLM/.venv/bin:$PATH"
CUDA_LIB="$(dirname "$(dirname "$(which nvcc)")")/lib64"
export LD_LIBRARY_PATH="${CUDA_LIB}:${LD_LIBRARY_PATH:-}"
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_cu130
export HF_HOME=/scratch/$USER/hf_cache
export PYTHONUNBUFFERED=1

OUT_DIR="/scratch/$USER/sblm_torch_mem1k"
mkdir -p "$OUT_DIR/ckpt"
cd /scratch/$USER/sblm_torch_exp

PY=/home/afrenk/SBLM/.venv/bin/python
nvidia-smi

"$PY" driver_main.py \
    --vocab-size 8192 \
    --seq-len 64 \
    --emb-dim 128 \
    --hidden-dim 512 \
    --depth 12 \
    --n-heads 8 \
    --batch-size 128 \
    --steps 10000 \
    --eval-every 500 \
    --lr 2e-4 \
    --muon-lr-scale 0.25 \
    --ema-decay 0.999 \
    --sigma 0.05 \
    --diag-frac 0.875 \
    --logit-mean 0.0 \
    --ce-time-pow 2.0 \
    --ascii-clean \
    --dataset-size 1000 \
    --optimizer stiefel-muon \
    --qk-norm \
    --compile \
    --bf16 \
    --checkpoint-dir "$OUT_DIR/ckpt" \
    --save-samples "$OUT_DIR/generated_samples.json"

"$PY" eval_suite.py --ckpt-dir "$OUT_DIR/ckpt" --batch-size 64 --seed 99 --repair-passes 3
