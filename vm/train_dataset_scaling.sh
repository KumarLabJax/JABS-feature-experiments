#!/bin/bash
#
#SBATCH --job-name=feature-scale-experiments
#
#SBATCH --qos=batch
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G
#SBATCH --array=1-9

# More CPUs will allow the job to run faster, because xgboost uses multiple CPUs.
# However, it was not tested how memory scales with CPUs.
#
# Inputs: Features:
#   base + segmentation
#   xgboost classifier
# Cluster Specs:
#   2.7GHz cpu
#   DDR4 RAM
#   Isilon NAS Storage (~5GB/s read/write speed)
# Max Resources (per loop):
#   ~1hr per training (full dataset - 2181790x765 features)
#   80GB RAM when loading the entire training dataset at once
#   ~130GB RAM when training (full dataset - 2181790x765 features)

cvpr_img=/projects/kumar-lab/bgeuther/cvpr_2024/cvpr_2024.sif

module load singularity

# Note that --split_prefix uses jobid such that multiple batches of 10 random samples can be run simutaneously
# If you wish to re-compute on the same dataset, you should provide the jobid previously used
singularity run "${cvpr_img}" python3 /projects/kumar-lab/choij/git/cvpr-2024/train_script.py --feature_set all_keypoint_subsets --work_dir /projects/kumar-lab/choij/cvpr_2024/ --split_prefix "${SLURM_JOB_ID}_" --num_shuffles 5 --out_results /projects/kumar-lab/choij/git/cvpr-2024/scaling_experiment_results.csv --split_dir /projects/kumar-lab/bgeuther/cvpr_2024/training_split_lists/ --keypoint_subset "${SLURM_ARRAY_TASK_ID}"