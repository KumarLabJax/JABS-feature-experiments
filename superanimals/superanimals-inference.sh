#!/bin/bash
#
#SBATCH --job-name=superanimals-inference
#
#SBATCH --qos=batch
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=30
#SBATCH --mem=32G

# This is the deployment image with pytables added for reading in the h5 files using multi-indexing
DEPLOYMENT_IMAGE=/projects/kumar-lab/choij/cvpr_2024/superanimals/deployment-runtime-RHEL9-pytables_2024-10-25.sif
INFERENCE_SCRIPT=/projects/kumar-lab/choij/cvpr_2024/superanimals/superanimals-inference.py
POSEV6_SCRIPT=/projects/kumar-lab/choij/cvpr_2024/superanimals/superanimals-to-posev6.py

if [[ -z "${SLURM_JOB_ID}" ]]
then
    # The script is being run from command line. We should do a self-submit as an array job
    if [[ -f "${1}" ]]
    then
        # echo "${1} is set and not empty"
        echo "Preparing to submit batch file: ${1}"
        batch_line_count=$(wc -l < "${1}")
        echo "Submitting an array job for ${batch_line_count} videos"

        # Here we perform a self-submit
        sbatch --export=BATCH_FILE="${1}" --array="1-${batch_line_count}%500" "${0}"
    else
        echo "ERROR: missing batch file." >&2
        echo "Expected usage:" >&2
        echo "superanimals-inference.sh BATCH_FILE.txt" >&2
        exit 1
    fi
else
    # here we use the array ID to pull out the right line from the batch file
    BATCH_LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}{p;q;}" < "${BATCH_FILE}")
    echo "BATCH LINE FILE: ${BATCH_LINE}"
    source /home/choij/miniforge3/bin/activate
    conda activate superanimals
    python3 $INFERENCE_SCRIPT --file_path $BATCH_LINE
    conda deactivate
    module load singularity
    singularity exec $DEPLOYMENT_IMAGE python3 $POSEV6_SCRIPT --file_path $BATCH_LINE
fi
