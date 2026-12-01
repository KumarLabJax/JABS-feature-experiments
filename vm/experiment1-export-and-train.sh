#!/bin/bash
# Experiment 1 -- Stages 3-4: given a project already built by
# experiment1-build-project.sh (same PROJECT_DIR + ARCH), export training data for
# ONE behavior and train the classifier. Run once per behavior that lives in that
# project -- e.g. for "vivek" run this 4x per architecture (Supported Rearing,
# Unsupported Rearing, Left Turn, Right Turn), reusing the same built project each time.
#
# Usage:
#   sbatch --export=PROJECT_DIR=/projects/kumar-lab/choij/cvpr_2024/behavior_project_folders/vivek,ARCH=dekr,BEHAVIOR_NAME="Supported Rearing" \
#       experiment1-export-and-train.sh
#
#SBATCH --job-name=exp1-export-train
#SBATCH --qos=batch
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --mail-user=jaycee.choi@jax.org
#SBATCH --mail-type=END

set -euo pipefail

# ---- EDIT THESE IF YOUR LAYOUT DIFFERS ----
JABS_IMG=/projects/kumar-lab/USERS/bgeuther/cvpr_2025/JABS-GUI-with_jaaba_0306f27.sif
TRAIN_IMG=/projects/kumar-lab/bgeuther/cvpr_2024/cvpr_2024.sif   # train_script.py's own environment (confirmed fine for this stage)
REPO_DIR=/projects/kumar-lab/choij/cvpr_2024/JABS-feature-experiments   # where train_script.py + its src/ package actually live
EXPT_DIR=/projects/kumar-lab/choij/cvpr_2024/combined_methods_papers_expts   # where THIS script + export_training_headless.py live
RESULTS_DIR=/projects/kumar-lab/choij/cvpr_2024/experiment1_results
WORK_ROOT=/projects/kumar-lab/choij/cvpr_2024/combined_methods_papers_expts/built_projects
POSE_VERSION=6   # CONFIRMED from Rearing_supported/unsupported_training_*.h5 attrs: min_pose_version=6
# --------------------------------------------
# NOTE: JABS_IMG runs an OLD, pre-refactor checkout of JABS-behavior-classifier
# (confirmed via the container's own baked-in .git log: commit 0306f27, one commit past
# 26a561f, which matches FEATURE_VERSION=10 exactly against the real training exports'
# file_version attr). No `jabs` package exists at this commit -- see
# export_training_headless.py's docstring for the full explanation. training_seed
# and classifier_type defaults are set inside that script (11221979 and 1), not here.

: "${PROJECT_DIR:?set PROJECT_DIR to the original project folder, e.g. .../vivek}"
: "${ARCH:?set ARCH to one of: hrnet_defdetr deeppose_defdetr hrnet_retinanet deeppose_retinanet hrnet_yolo deeppose_yolo dekr}"
: "${BEHAVIOR_NAME:?set BEHAVIOR_NAME exactly as labeled in the jabs project, e.g. \"Supported Rearing\"}"

PROJECT_DIR_NAME=$(basename "${PROJECT_DIR}")
BUILT_PROJECT_DIR="${WORK_ROOT}/${PROJECT_DIR_NAME}_${ARCH}"
BEHAVIOR_SAFE_NAME=$(echo "${BEHAVIOR_NAME}" | tr ' /' '__')

if [[ ! -d "${BUILT_PROJECT_DIR}/jabs/features" ]]; then
    echo "ERROR: ${BUILT_PROJECT_DIR} doesn't look built yet (no jabs/features/) -- " >&2
    echo "run experiment1-build-project.sh for PROJECT_DIR=${PROJECT_DIR}, ARCH=${ARCH} first." >&2
    exit 1
fi

mkdir -p "${RESULTS_DIR}"
TRAINING_H5="${RESULTS_DIR}/${PROJECT_DIR_NAME}_${ARCH}_${BEHAVIOR_SAFE_NAME}_training.h5"
RESULTS_CSV="${RESULTS_DIR}/${PROJECT_DIR_NAME}_${ARCH}_${BEHAVIOR_SAFE_NAME}_classifier_results.csv"

module load singularity

echo "=== Exporting training data: project=${PROJECT_DIR_NAME} arch=${ARCH} behavior='${BEHAVIOR_NAME}' ==="
singularity exec -B/projects -B/flashscratch "${JABS_IMG}" \
    python "${EXPT_DIR}/export_training_headless.py" \
    --project-dir "${BUILT_PROJECT_DIR}" \
    --behavior "${BEHAVIOR_NAME}" \
    --pose-version "${POSE_VERSION}" \
    --out-file "${TRAINING_H5}"

echo "=== Training classifier (keypoints, jabs_and_fft, leave-one-video-out CV) ==="
singularity exec -B/projects -B/flashscratch "${TRAIN_IMG}" \
    python "${REPO_DIR}/train_script.py" \
    --feature_set keypoints \
    --window_set jabs_and_fft \
    --training_dataset "${TRAINING_H5}" \
    --cross_validation \
    --out_results "${RESULTS_CSV}"

echo "Done. Results at ${RESULTS_CSV}"
