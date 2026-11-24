#!/bin/bash
#SBATCH --account=thales
#SBATCH --job-name=oob_nested_cv
#SBATCH --partition=thales01
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --output=job_logs/out_test_%x_%j.out
#SBATCH --error=job_logs/out_err_%x_%j.err

# Stop if a command fails
set -e

# Load software environment
module load amd/gcc-8.5.0/miniforge3

# Move to project directory
cd "$HOME/crossvalidation"

# Dataset
DATASET="dataset_Belgrade2021_pediatric_brain_tumor_plos_one_0259095_cleaned_V2.csv"

echo "================================"
echo "JOB STARTED"
echo "JOB ID: $SLURM_JOB_ID"
echo "DATASET: $DATASET"
echo "NODE: $(hostname)"
echo "START: $(date)"
echo "================================"

# Run Python experiment
python src/rep_exp_paralel_sbatch.py --dataset "$DATASET"

echo "================================"
echo "JOB COMPLETED"
echo "DATASET: $DATASET"
echo "END: $(date)"
echo "================================"