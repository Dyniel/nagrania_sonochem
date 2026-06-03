#!/bin/bash
#SBATCH --job-name=plume_batch
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

echo "[START] $(date)"
echo "[HOST] $(hostname)"
echo "[PWD] $(pwd)"
echo "[JOB_ID] $SLURM_JOB_ID"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

if [ -d .venv ]; then
  source .venv/bin/activate
else
  source .venv_mixing/bin/activate
fi

echo "[PYTHON]"
which python
python --version

echo "[CHECK FILES]"
ls -lh scripts/analyze_plume_batch.py
ls -lh results/manual_masks/manual_masks.json
ls -lh mp4 | head

echo "[RUN]"
python scripts/analyze_plume_batch.py

echo "[DONE] $(date)"
