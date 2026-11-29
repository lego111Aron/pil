#!/usr/bin/env bash
#SBATCH --job-name=pil-missing
#SBATCH --account=dl_2026_fall
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=results/%x-%A_%a.out

echo "Job ${SLURM_JOB_ID} (Task ${SLURM_ARRAY_TASK_ID}) started on $(hostname) at $(date)"
echo "GPUs visible to this job: ${CUDA_VISIBLE_DEVICES:-none}"

# Load conda and activate your environment
source /shared/anaconda/anaconda/bin/activate
conda activate pil_env

# Make print() output appear in the log right away
export PYTHONUNBUFFERED=1

# Relative paths in your code start from the folder you submitted from
cd "$SLURM_SUBMIT_DIR"
mkdir -p results

MODES=(pil clean clean clean clean)
AUGS=(basic none basic rotation perspective)
SEEDS=(2 0 0 0 0)

CURRENT_MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
CURRENT_AUG=${AUGS[$SLURM_ARRAY_TASK_ID]}
CURRENT_SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

if [ "$CURRENT_MODE" = "pil" ]; then
  echo "--- Running PIL | Aug: ${CURRENT_AUG} | Seed: ${CURRENT_SEED} ---"
  python evaluate.py \
    --dataset cifar10 \
    --unlearnable_path "./data/ue_seed${CURRENT_SEED}/unlearnable_cifar10.pt" \
    --model resnet18 \
    --augmentation "${CURRENT_AUG}" \
    --lr 0.1 \
    --iter 100 \
    --seed "${CURRENT_SEED}" > "results/eval_${CURRENT_AUG}_seed${CURRENT_SEED}.txt" 2>&1
else
  echo "--- Running CLEAN | Aug: ${CURRENT_AUG} | Seed: ${CURRENT_SEED} ---"
  python evaluate.py \
    --dataset cifar10 \
    --clean \
    --model resnet18 \
    --augmentation "${CURRENT_AUG}" \
    --lr 0.1 \
    --iter 100 \
    --seed "${CURRENT_SEED}" > "results/clean_${CURRENT_AUG}_seed${CURRENT_SEED}.txt" 2>&1
fi

status=$?
echo "Job finished at $(date) with exit code ${status}"
exit ${status}
