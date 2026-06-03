#!/bin/bash
#SBATCH --job-name=plume_arr
#SBATCH --partition=batch
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-19

echo "[START] $(date)"
echo "[HOST] $(hostname)"
echo "[JOB_ID] $SLURM_JOB_ID"
echo "[ARRAY_JOB_ID] $SLURM_ARRAY_JOB_ID"
echo "[TASK_ID] $SLURM_ARRAY_TASK_ID"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

if [ -d .venv ]; then
  source .venv/bin/activate
else
  source .venv_mixing/bin/activate
fi

export ANALYSIS_STEP=2
export OUTPUT_VIDEO_FPS=10
export MAKE_OVERLAY_VIDEO=1
export BACKGROUND_FRAMES=120
export THRESHOLD_K=3.0
export MIN_COMPONENT_AREA=30

python scripts/analyze_plume_one_from_list.py

echo "[END] $(date)"
