#!/bin/bash

set -e

cd "$HOME/crossvalidation"

# Submit the array job
JOB_ID=$(sbatch --parsable job_sbatch/paralel_sbatch.sh)

# Remove cluster information, if present
JOB_ID=${JOB_ID%%;*}

echo "Submitted array job: $JOB_ID"

# Submit aggregation job after successful completion of the array
AGGREGATION_ID=$(sbatch --parsable \
    --dependency=afterok:$JOB_ID \
    job_sbatch/aggregate_job.sh)

echo "Submitted aggregation job: $AGGREGATION_ID"
echo "Aggregation will start after array job $JOB_ID completes successfully."