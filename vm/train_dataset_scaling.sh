#!/bin/bash
#
#SBATCH --job-name=eval_grooming_features
#
#SBATCH --qos=batch
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G


# Example Usage:
# Train using just the traditional JABS features:
# sbatch train_dataset_scaling.sh
# Train all feature subsets using only JABS window features:
# sbatch --array=1-12 train_dataset_scaling.sh
# Train just segmentation (2) with fft features (+12):
# sbatch --array=14 train_dataset_scaling.sh

# Note that split_prefix uses jobid such that multiple batches of 10 random samples can be run simutaneously. This will cause multiple training samples to be generated
# If you wish to re-compute on the same dataset, you should adjust split_prefix to the jobid previously used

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
#   ~1hr per training (2181790x765 features)
#   80GB RAM when loading the entire training dataset at once
#   ~130GB RAM when training (2181790x765 features)
# FFT and JAABA features are larger, so they require more time.
# array jobs for large keypoint sets + large window sets (FFT: 13, 17, 18 and JAABA: 25, 29, 30)

cvpr_img=/projects/kumar-lab/bgeuther/cvpr_2024/cvpr_2024.sif
# 12 feature subsets
arr_of_subsets=("keypoints" "segmentation" "base" "nose_butt" "no_ears" "no_tail" "no_paws" "paws_and_nose" "mars_no_front_paws_no_center_spine" "sun_wang_paper_mars_no_tail" "moseq_no_paws_no_tail" "no_nose_no_tail")
# 3 window subsets
arr_of_windows=("jabs" "fft" "jaaba")

# Variables that you should change
code_folder="/cvpr_2024/"
feature_dir="/projects/kumar-lab/bgeuther/cvpr_2024/feature_dfs/"
validation_list="/projects/kumar-lab/bgeuther/cvpr_2024/validation_videos.csv"
split_prefix="${SLURM_JOB_ID}_"
split_dir="/projects/kumar-lab/bgeuther/cvpr_2024/training_split_lists/"
output_file="/projects/kumar-lab/bgeuther/cvpr_2024/scaling_experiment_results.csv"

module load singularity

# Picks the feature set via the array
# feature_set = arr_id/num_features (eg 1:num_features will cycle through all features)
# window_set = arr_id%num_features (eg 1:num_features will be the first window set and num_features+1:num_features*2 will be the second window set)
if [[ -n ${SLURM_ARRAY_TASK_ID} ]]
then
	num_features=${#arr_of_subsets[@]}
	num_windows=${#arr_of_windows[@]}
	# Don't circle around if too big of an array was requested
	if [[ ${SLURM_ARRAY_TASK_ID} -le 0 ]]
	then
		echo "Only array values > 0 allows. Provided ${SLURM_ARRAY_TASK_ID}."
		exit 1
	elif [[ $((num_features * num_windows)) -lt ${SLURM_ARRAY_TASK_ID} ]]
	then
		echo "Array index of ${SLURM_ARRAY_TASK_ID} was provided when only $((num_features * num_windows)) different combinations are available."
		exit 1
	else
		feature_set=${arr_of_subsets[$(((SLURM_ARRAY_TASK_ID - 1) % num_features))]}
		window_set=${arr_of_windows[$(((SLURM_ARRAY_TASK_ID - 1) / num_features))]}
	fi
else
	feature_set="keypoints"
	window_set="jabs"
fi

# Run the code to evaluate performance
singularity run "${cvpr_img}" python3 "${code_folder}/train_script.py" --feature_dir "${feature_dir}" --test_file "${validation_list}" --feature_set "${feature_set}" --window_set "${window_set}" --split_prefix "${split_prefix}" --num_shuffles 10 --out_results "${output_file}" --split_dir "${split_dir}"
