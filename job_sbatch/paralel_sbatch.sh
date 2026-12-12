#!/bin/bash
#SBATCH --account=thales
#SBATCH --job-name=oob_nested_cv
#SBATCH --partition=thales01
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
#SBATCH --output=job_logs/out_test_%x_%A_%j.out
#SBATCH --error=job_logs/out_err_%x_%A_%j.err
#SBATCH --array=0-9%5   

# Stop if a command fails
set -e

# Load software environment
module load amd/gcc-8.5.0/miniforge3

# Move to project directory
cd "$HOME/crossvalidation"

# Dataset list
DATASETS=(
    "10_7717_peerj_5665_dataYM2018_neuroblastoma_V2.csv"
    "dataset_Belgrade2021_pediatric_brain_tumor_plos_one_0259095_cleaned_V2.csv"
    "dataset_Taipei2018_colorectal_cancer_EHRs_plos_one_0200893_final_cleaned.csv"
    "journal.pone.0148699_S1_Text_Sepsis_SIRS_EDITED.csv"
    "journal.pone.0158570_S2File_depression_heart_failure.csv"
    "journal.pone.0175818_S1Dataset_Spain_cardiac_arrest_EDITED_V2.csv"
    "Munich2019_dataset_plos_one_0221502_glioblastoma_dataset.csv"
    "sepsis_MIMIC_IV_github-com-yuyinglu2000-Sepsis-Mortality_data_after_cleaning_V2.csv"
    "Takashi2019_diabetes_type1_dataset_preprocessed.csv"
    "Utrecht2019_dataset_plos_one_0222717_s001.csv"
)


# Select dataset assigned to this task
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

echo "================================"
echo "JOB STARTED"
echo "JOB ID: $SLURM_JOB_ID"
echo "ARRAY TASK ID: $SLURM_ARRAY_TASK_ID"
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