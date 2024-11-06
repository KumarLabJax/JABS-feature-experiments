#!/bin/bash
#
#SBATCH --job-name=sam2-inference
#
#SBATCH --partition=a100
#SBATCH --qos=training
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=512G
#SBATCH --gres=gpu:1

# This is the deployment image with pytables added for reading in the h5 files using multi-indexing
SAM2_IMG=/projects/kumar-lab/bgeuther/cvpr_2025/sam2.sif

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
    module load singularity
    VIDEO_RENDER="${BATCH_LINE%.*}_SAM2.mp4"
    H5_V6_OUT_FILE="${BATCH_LINE%.*}_pose_est_v6.h5"
    # Code requires to be run from a specific local path due to submodule not being configured correctly
    cd '/projects/kumar-lab/bgeuther/cvpr_2025/JABS-feature-experiments'
    # Note that frame 7500 is hardcoded for the Sturman dataset here to be about halfway into the videos
    # This needs to be changed for shorter videos (no safety for fames that don't exist)
    singularity exec --nv -B/projects $SAM2_IMG python3 src/sam_2/run_sam2.py --video $BATCH_LINE --pose $H5_V6_OUT_FILE --frame 7500 --out_video $VIDEO_RENDER --out_pose $H5_V6_OUT_FILE --link_ids
    # Link_IDs seems to have a bug in this version as well, so they need to be manually corrected...
fi
