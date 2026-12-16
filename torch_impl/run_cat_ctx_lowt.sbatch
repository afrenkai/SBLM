#!/bin/bash -l
#SBATCH --job-name=sblm-500k-cat-lowt
#SBATCH --partition=quick,short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/sblm_torch_500k_cat_lowt/run_%j.log
#SBATCH --error=/scratch/%u/sblm_torch_500k_cat_lowt/run_%j.err

set -euo pipefail
module load slurm/current cuda
export PATH="/home/afrenk/SBLM/.venv/bin:$PATH"
CUDA_LIB="$(dirname "$(dirname "$(which nvcc)")")/lib64"
export LD_LIBRARY_PATH="${CUDA_LIB}:${LD_LIBRARY_PATH:-}"
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_cu130
export HF_HOME=/scratch/$USER/hf_cache
export PYTHONUNBUFFERED=1

OUT_DIR="/scratch/$USER/sblm_torch_500k_cat_lowt"
mkdir -p "$OUT_DIR/ckpt"
cd /scratch/$USER/sblm_torch_exp
PY=/home/afrenk/SBLM/.venv/bin/python

"$PY" driver_main.py \
    --vocab-size 8192 --seq-len 128 --emb-dim 128 --hidden-dim 512 --depth 12 --n-heads 8 \
    --batch-size 128 --steps 20000 --eval-every 2000 --save-every 5000 --lr 2e-4 --muon-lr-scale 0.25 \
    --ema-decay 0.999 --sigma 0.05 --logit-mean 0.0 --logit-std 1.0 --ce-time-pow 0.0 \
    --endpoint-mode cat-posterior --time-schedule ctx-mix \
    --low-t-prob 0.15 --low-t-max 0.05 --ctx-mix-prob 0.60 --ctx-low 0.05 --ctx-high 0.30 --eps-t 1e-3 \
    --freeze-emb --ascii-clean --dataset-size 500000 \
    --init-from /scratch/$USER/sblm_torch_500k_cat_ctx/ckpt/latest.pt \
    --optimizer stiefel-muon --qk-norm --compile --bf16 \
    --checkpoint-dir "$OUT_DIR/ckpt" --save-samples "$OUT_DIR/generated_samples.json"

"$PY" eval_suite.py --ckpt-dir "$OUT_DIR/ckpt" --batch-size 64 --seed 99 --show-n 10
