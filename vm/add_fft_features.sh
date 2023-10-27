#!/bin/bash
#
#SBATCH --job-name=feature-scale-experiments
#
#SBATCH --qos=batch
#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

cvpr_img=/projects/kumar-lab/bgeuther/cvpr_2024/cvpr_2024.sif


if [[ -z "${SLURM_JOB_ID}" ]]
then
    if [[ ( -f "${1}" ) ]]
    then
        batch_line_count=$(wc -l < "${1}")
        echo "Submitting an array job for ${batch_line_count} feature files."
        sbatch --export=BATCH_FILE="${1}" --array="1-${batch_line_count}" "${0}"
    else
        echo "ERROR: missing batch file." >&2
        echo "Expected usage:" >&2
        echo "calculate_features.sh BATCH_FILE.txt" >&2
        exit 1
    fi
else
    # the script is being run by slurm
    if [[ -z "${SLURM_ARRAY_TASK_ID}" ]]
    then
        echo "ERROR: no SLURM_ARRAY_TASK_ID found. This job should be run as an array" >&2
        exit 1
    fi
    if [[ -z "${BATCH_FILE}" ]]
    then
        echo "ERROR: the BATCH_FILE environment variable is not defined" >&2
        exit 1
    fi
    BATCH_LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}{p;q;}" < "${BATCH_FILE}")
    module load singularity
    singularity exec $cvpr_img python3 /cvpr_2024/generate_window_features.py --feature_set fft --feature_file ${BATCH_LINE}
fi
