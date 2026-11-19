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

# Interrompe lo script se un comando fallisce
set -e

# Preparazione dell'ambiente software 
module load amd/gcc-8.5.0/miniforge3        # Carica Python e gli strumenti associati

# Spostamento nella cartella di lavoro
cd $HOME/crossvalidation        # Entra nella cartella corretta del tuo progetto

# inizializzazione
echo “ ============================ “ 
echo "JOB STARTED"
echo "JOB ID: $SLURM_JOB_ID"
echo "JOB NAME: $SLURM_JOB_NAME"
echo "NODE: $(hostname)"
echo "START: $(date)"
echo “ ============================ “ 

# Esecuzione effettiva del codice Python 
python src/repeated_experiment_for_HCP.py

echo "================================"
echo "JOB COMPLETED"
echo "END: $(date)"
echo "================================"

# partition non corretto oppure nome