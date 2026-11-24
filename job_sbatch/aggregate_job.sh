#!/bin/bash
#SBATCH --account=thales
#SBATCH --job-name=aggregate_results
#SBATCH --partition=thales01
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=job_logs/aggregate_%j.out
#SBATCH --error=job_logs/aggregate_%j.err

set -e

module load amd/gcc-8.5.0/miniforge3

cd "$HOME/crossvalidation"

echo "Starting aggregation"
echo "Start time: $(date)"

python src/aggregate_results.py

echo "Aggregation completed"
echo "End time: $(date)"