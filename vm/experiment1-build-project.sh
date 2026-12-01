#!/bin/bash
# Experiment 1 -- Stage 2: given one project folder (which may contain labels for
# MULTIPLE behaviors on the same videos -- e.g. "vivek", which you said has Supported
# Rearing, Unsupported Rearing, Left Turn, and Right Turn all annotated together) and
# one architecture's converted pose_v6 files (from
# mmpose-experiments/vm/experiment1-ofa-inference.sh), build a parallel project with
# the new pose files swapped in and recompute features ONCE. Run this once per
# (project folder, architecture) pair -- NOT once per behavior; see
# experiment1-export-and-train.sh for the per-behavior step that reuses this project.
#
# Usage:
#   sbatch --export=PROJECT_DIR=/projects/kumar-lab/choij/cvpr_2024/behavior_project_folders/vivek,ARCH=dekr \
#       experiment1-build-project.sh
#
# PROJECT_DIR must be laid out like "scratch": *.avi + *_pose_est_v6.h5 pairs directly
# in the folder, plus a jabs/ subfolder (project.json + annotations).
#
#SBATCH --job-name=exp1-build-project
#SBATCH --qos=batch
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --mail-user=jaycee.choi@jax.org
#SBATCH --mail-type=END

set -euo pipefail

# ---- EDIT THESE IF YOUR LAYOUT DIFFERS ----
JABS_IMG=/projects/kumar-lab/USERS/bgeuther/cvpr_2025/JABS-GUI-with_jaaba_0306f27.sif
BEHAVIOR_CLASSIFIER_DIR=/behavior-classifier   # baked into JABS_IMG -- the old pre-refactor JABS-behavior-classifier checkout (commit 26a561f-ish, no `jabs` package namespace)
POSE_PREDICTIONS_ROOT=/projects/kumar-lab/choij/cvpr_2024/experiment1_predictions   # OUT_ROOT from experiment1-ofa-inference.sh
WORK_ROOT=/projects/kumar-lab/choij/cvpr_2024/combined_methods_papers_expts/built_projects
# --------------------------------------------
# NOTE: confirmed by inspecting the container's own baked-in .git history. This is an
# OLD, pre-refactor layout (flat initialize_project.py at the repo root, src.project /
# src.types instead of jabs.project / jabs.types) -- there is no jabs-init console
# command here, so we call the script directly below instead.

: "${PROJECT_DIR:?set PROJECT_DIR to the existing project folder, e.g. .../vivek}"
: "${ARCH:?set ARCH to one of: hrnet_defdetr deeppose_defdetr hrnet_retinanet deeppose_retinanet hrnet_yolo deeppose_yolo dekr}"

PROJECT_DIR_NAME=$(basename "${PROJECT_DIR}")
NEW_PROJECT_DIR="${WORK_ROOT}/${PROJECT_DIR_NAME}_${ARCH}"
POSE_SOURCE_DIR="${POSE_PREDICTIONS_ROOT}/${ARCH}/pose"

mkdir -p "${NEW_PROJECT_DIR}"
echo "=== Assembling project: ${NEW_PROJECT_DIR} ==="

for video in "${PROJECT_DIR}"/*.avi; do
    ln -sf "${video}" "${NEW_PROJECT_DIR}/$(basename "${video}")"
done

missing=0
for video in "${PROJECT_DIR}"/*.avi; do
    base=$(basename "${video}" .avi)
    src_pose="${POSE_SOURCE_DIR}/${base}_pose_est_v6.h5"
    if [[ ! -f "${src_pose}" ]]; then
        echo "MISSING pose file for ${base}: ${src_pose}" >&2
        missing=$((missing+1))
        continue
    fi
    cp "${src_pose}" "${NEW_PROJECT_DIR}/${base}_pose_est_v6.h5"
done
if [[ ${missing} -gt 0 ]]; then
    echo "ERROR: ${missing} videos are missing converted pose files for ARCH=${ARCH}. Aborting." >&2
    exit 1
fi

# Reuse the existing behavior labels (project.json + annotations, covering ALL
# behaviors in this project) -- labels don't depend on which pose model produced the
# keypoints. Copy fresh so stale cached features from a previous architecture never leak in.
rm -rf "${NEW_PROJECT_DIR}/jabs"
cp -r "${PROJECT_DIR}/jabs" "${NEW_PROJECT_DIR}/jabs"
rm -rf "${NEW_PROJECT_DIR}/jabs/features" "${NEW_PROJECT_DIR}/jabs/cache" "${NEW_PROJECT_DIR}/jabs/predictions"

module load singularity

echo "=== initialize_project.py: recomputing features from ${ARCH} pose files ==="
singularity exec -B/projects -B/flashscratch "${JABS_IMG}" \
    python "${BEHAVIOR_CLASSIFIER_DIR}/initialize_project.py" \
    --force --processes "${SLURM_CPUS_PER_TASK}" "${NEW_PROJECT_DIR}"

echo "Done. Project ready at ${NEW_PROJECT_DIR}"
echo "Run experiment1-export-and-train.sh once per behavior against this same project dir."
