"""Training script for evaluating model performance on random shuffles of the training dataset."""
from train_utils import get_available_annotations, get_annotated_length, split_dataset_generator, read_set, prep_set, train_random_shuffle
from feature_filtering import filter_feature_df
import pandas as pd
import numpy as np
import time
from resource import getrusage, RUSAGE_SELF
import argparse
import os
import re
import sys


def classifier_performance_training(args, filter_set):
	"""Trains a number of classifiers and reports performance for a feature set.

	Args:
		args: argdict containing arguments from training. See `main`.
		filter_set: a feature set to filter with.
	"""
	# Determine if some paths are local or work_dir referenced.
	if os.path.exists(args.feature_dir):
		feature_folder = args.feature_dir
	elif os.path.exists(args.work_dir + args.feature_dir):
		feature_folder = args.work_dir + args.feature_dir
	else:
		raise FileNotFoundError(f'Feature folder not found for training, supplied feature_folder: {args.feature_dir}, work_dir: {args.work_dir}')
	if os.path.exists(args.test_file):
		test_file_list = args.test_file
	elif os.path.exists(args.work_dir + args.test_file):
		test_file_list = args.work_dir + args.test_file
	else:
		raise FileNotFoundError(f'Test file not found for test split, supplied test_file: {args.test_file}, work_dir: {args.work_dir}')
	if os.path.exists(args.split_dir):
		out_train_list_folder = args.split_dir
	else:
		out_train_list_folder = args.work_dir + args.split_dir
		if not os.path.exists(out_train_list_folder):
			os.makedirs(out_train_list_folder, exist_ok=True)

	# Check if the splits were already generated
	files = os.listdir(out_train_list_folder)
	train_splits = [out_train_list_folder + x for x in files if re.search('^' + args.split_prefix, x)]
	if len(train_splits) == 0:
		# This causes random generations
		train_splits = [None for i in range(args.num_shuffles)]
	num_shuffles = len(train_splits)

	full_vid_list = get_available_annotations(feature_folder)
	label_lengths = [get_annotated_length(feature_folder, x) for x in full_vid_list]

	vids_with_labels = np.asarray(full_vid_list)[np.asarray(label_lengths) > 0].tolist()

	# Setting up list of all_subsets for keypoint ablation
	keypoint_subset = int(args.keypoint_subset) -1
	all_subsets = ['nose_butt', 'no_ears','no_tail','no_paws','paws_and_nose','mars_no_front_paws_no_center_spine','sun_wang_paper_mars_no_tail','moseq_no_paws_no_tail', 'no_nose_no_tail']
	if filter_set == 'all_keypoint_subsets':
		filter_set = all_subsets[keypoint_subset]

	# Note that we're using a constant test set, so we don't need to re-load it every iteration
	_, _, test_set = next(split_dataset_generator(vids_with_labels, test_file_list=test_file_list))
	eval_labels, eval_features = read_set(feature_folder, test_set)
	eval_labels, eval_features = prep_set(eval_labels, eval_features)
	eval_features = filter_feature_df(eval_features, filter_set)

	results = []
	for i in range(num_shuffles):
		train_set, _, test_set = next(split_dataset_generator(vids_with_labels, test_file_list=test_file_list, train_file_list=train_splits[i]))
		if len(train_set) > args.max_train_count:
			train_set_used = train_set[:int(args.max_train_count)]
			num_videos = args.max_train_count
		else:
			train_set_used = train_set
			num_videos = len(train_set)
		train_labels, train_features = read_set(feature_folder, train_set_used)
		train_labels, train_features = prep_set(train_labels, train_features)
		train_features = filter_feature_df(train_features, filter_set)
		performance = train_random_shuffle(train_labels, train_features, eval_labels, eval_features, n_shuffles=1, classifier_seed=args.seed)
		# Add in some useful info to the performance
		performance['seed'] = args.seed
		performance['filter_set'] = filter_set
		if train_splits[i] is None:
			out_train_file = args.split_prefix + time.strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
			np.savetxt(out_train_file, train_set, fmt='%s')
		else:
			out_train_file = train_splits[i]
		performance['video_list'] = out_train_file
		performance['num_videos_used'] = num_videos
		results.append(performance)
	results = pd.concat(results)
	if not os.path.exists(args.out_results):
		results.to_csv(args.out_results, mode='w', index=False, header=True)
	else:
		results.to_csv(args.out_results, mode='a', index=False, header=False)


def main(argv):
	parser = argparse.ArgumentParser(description='Script that reports trainings for a grooming classifier based on feature subsets.')
	parser.add_argument('--feature_set', help='Feature set to use for training', type=str, default=['keypoints'], choices=['keypoints', 'segmentation','all_keypoint_subsets'], nargs='+')
	parser.add_argument('--keypoint_subset', help='', required=True)
	parser.add_argument('--work_dir', help='Directory where the project is located', default='.')
	parser.add_argument('--feature_dir', help='[Sub]folder containing the paired *_features.csv and *_meta.csv calculated features', default='/projects/kumar-lab/bgeuther/cvpr_2024/feature_dfs/')
	parser.add_argument('--test_file', help='File containing rows indicating the test dataset', default='validation_videos.csv')
	parser.add_argument('--split_dir', help='Folder to save the train splits into', default='training_split_lists/')
	parser.add_argument('--max_train_count', help='Maximum number of allowable videos to place into the training set (reduces RAM)', default=np.inf, type=float)
	parser.add_argument('--split_prefix', help='Prefix for split filenames (useful for multiple jobs)', default='Train_Set_')
	parser.add_argument('--seed', help='Random seed to use when training', default=0xC0FFEE, type=int)
	parser.add_argument('--num_shuffles', help='Number of shuffles to train before exiting. Overridden to count of found files if split_prefix already contains splits', default=10, type=int)
	parser.add_argument('--out_results', help='Output results file', required=True)
	#
	args = parser.parse_args()
	for feature_set in args.feature_set:
		classifier_performance_training(args, feature_set)
	# Report the usage for this run
	print(getrusage(RUSAGE_SELF))


if __name__ == '__main__':
	main(sys.argv[1:])
