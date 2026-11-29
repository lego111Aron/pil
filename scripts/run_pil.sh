#!/usr/bin/env bash
# Slurm job template.
# Copy it into your project folder, edit the lines marked EDIT, then submit with:
#   sbatch job_template.sh
# Lines starting with #SBATCH are read by Slurm. Keep them above the first command.
# More details: ~/cluster-onboarding/guides/jobs.md

# EDIT: a short name (shown in squeue and used in the log file name)
#SBATCH --job-name=pil-aug

# EDIT: your account (mlops_2026_fall, dl_2026_fall, gpu_2026_fall or thesis_2026_fall)
#SBATCH --account=dl_2026_fall

# Number of GPUs. Delete this line for CPU-only work (then it uses no GPU budget).
#SBATCH --gres=gpu:1

# CPU cores (e.g. for DataLoader workers) and system RAM (not GPU memory).
# 6G fits on every machine; most machines only have 7-20 GB in total.
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G

# EDIT: maximum run time, HH:MM:SS or D-HH:MM:SS (max 1-00:00:00). The job is stopped when it runs out.
# Required. The job only starts if time x GPUs fits into your remaining GPU budget.
#SBATCH --time=02:30:00			

# Log file for everything the job prints. %x = job name, %j = job ID.
# Written in the directory you run sbatch from.
#SBATCH --array=0-8
#SBATCH --output=results/%x-%A_%a.out

echo "Job ${SLURM_JOB_ID} started on $(hostname) at $(date)"
echo "GPUs visible to this job: ${CUDA_VISIBLE_DEVICES:-none}"

# Load conda and activate your environment
source /shared/anaconda/anaconda/bin/activate
# EDIT: your environment name
conda activate pil_env

# Make print() output appear in the log right away
export PYTHONUNBUFFERED=1

# Relative paths in your code start from the folder you submitted from
cd "$SLURM_SUBMIT_DIR"
mkdir -p results data

(
  flock -x 200
  for SEED in 0 1 2; do
   OUT_DIR="./data/ue_seed${SEED}"
   OUT_FILE="${OUT_DIR}/unlearnable_cifar10.pt"
   if [ ! -f "$OUT_FILE" ]; then
    echo "--- Generating PIL dataset for seed ${SEED} ---"
    python main.py \
     --dataset cifar10 \
     --seed "${SEED}" \
     --test_iter 0 \
     --save_path "${OUT_DIR}"
   fi
 done
) 200>data/.gen_pil.lock

AUGS=(none basic rotation perspective grayscale channelshuffle cutout cutmix mixup)
CURRENT_AUG=${AUGS[$SLURM_ARRAY_TASK_ID]}

for SEED in 0 1 2; do
 echo "--- Running PIL | Aug: ${CURRENT_AUG} | Seed: ${SEED} ---"
 python evaluate.py \
   --dataset cifar10 \
   --unlearnable_path "./data/ue_seed${SEED}/unlearnable_cifar10.pt" \
   --model resnet18 \
   --augmentation "${CURRENT_AUG}" \
   --lr 0.1 \
   --iter 100 \
   --seed "${SEED}" > "results/eval_${CURRENT_AUG}_seed${SEED}.txt" 2>&1
done

echo "--- Running CLEAN | Aug: ${CURRENT_AUG} | Seed: 0 ---"
python evaluate.py \
  --dataset cifar10 \
  --clean \
  --model resnet18 \
  --augmentation "${CURRENT_AUG}" \
  --lr 0.1 \
  --iter 100 \
  --seed 0 > "results/clean_${CURRENT_AUG}_seed0.txt" 2>&1

status=$?
echo "Job finished at $(date) with exit code ${status}"
exit ${status}
