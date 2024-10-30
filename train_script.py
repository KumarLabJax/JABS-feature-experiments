"""Training script for evaluating model performance on random shuffles of the training dataset."""
from src import TrainingDataset, Classifier
from src import all_feature_set_keys
import pandas as pd
import numpy as np
from resource import getrusage, RUSAGE_SELF
from pathlib import Path
import argparse
import os
import sys
from typing import List


def classifier_performance_training(training_file: Path, filter_set: str, window_set: str, validation_set: List):
	"""Trains and evaluates classifier performance for a feature set.

	Args:
		training_file: JABS exported training data file
		filter_set: feature set to train with
		window_set: window set to train with
		validation_set: list of keys to use in the validation set

	Returns:
		dictionary of performance values from `eval_predictions` with the following new fields:
		{
			filter_set:
			window_set:
			feature_count:
			num_videos_used:
			validation_videos:
		}

	Raises:
		ValueError if validation split is too small.
	"""
	training_dataset = TrainingDataset(training_file)
	training_dataset.filter_features(filter_set, window_set)
	training_dataset.set_validation_set(validation_set)
	if not training_dataset.check_valid_labels():
		raise ValueError(f'Insufficient validation frames held out. Please select either more videos or a video with more annotations. Validation set used: {validation_set}.')

	train_features, train_labels, valid_features, valid_labels = training_dataset.get_train_val_dfs()

	classifier = Classifier()
	classifier.train_classifier(train_labels, train_features, random_state=0xC0FFEE)
	predictions, pred_prob = classifier.infer_classifier(valid_features)
	performance = classifier.eval_predictions(valid_labels, pred_prob)

	# Add in some useful info to the performance
	performance['train_label_size'] = len(train_labels)
	performance['train_not_behavior'] = np.sum(1 - train_labels)
	performance['train_behavior'] = np.sum(train_labels)
	performance['filter_set'] = filter_set
	performance['window_set'] = window_set
	performance['feature_count'] = len(train_features.columns)
	performance['num_videos_used'] = len(training_dataset.training_split)
	performance['training_video_group_idxs'] = ','.join([f'{x}' for x in training_dataset.training_split])
	performance['validation_video_group_idxs'] = ','.join([f'{x}' for x in training_dataset.validation_split])

	return performance


def loco_crossval(training_file: Path, filter_set: str, window_set: str):
	"""Runs a cross validation loop over each available held-out video.

	Args:
		training_file: JABS exported training data file
		filter_set: feature set to train with
		window_set: window set to train with

	Returns:
		list of performance dictionaries from `classifier_performance_training`
	"""
	training_dataset = TrainingDataset(training_file)
	videos = training_dataset.all_video_names

	all_performance = []
	for cur_video in videos:
		try:
			new_performance = classifier_performance_training(training_file, filter_set, window_set, [cur_video])
			all_performance.append(new_performance)
		except ValueError:
			pass

	return all_performance


def write_performance(file: Path, df: pd.DataFrame):
	"""Write the performance data out to a file.

	Args:
		file: file to write the data out to
		df: performance dataframe to write out

	Notes:
		This is a lazy wrapper to apopend to existing files (assuming the header is present)
	"""
	if not os.path.exists(file):
		df.to_csv(file, mode='w', index=False, header=True)
	else:
		df.to_csv(file, mode='a', index=False, header=False)


def main(argv):
	parser = argparse.ArgumentParser(description='Script that reports classifier performance for a classifier based on feature subsets.')
	parser.add_argument('--feature_set', help='Feature set to use for training', type=str, default=['keypoints'], choices=all_feature_set_keys, nargs='+')
	parser.add_argument('--window_set', help='Window feature set to train with', type=str, default=['jabs'], choices=['jabs', 'fft', 'jabs_and_fft', 'jaaba', 'base'], nargs='+')
	parser.add_argument('--training_dataset', help='JABS exported training dataset', required=True)
	valid_splitter = parser.add_mutually_exclusive_group()
	valid_splitter.set_defaults(cross_validation=False)
	valid_splitter.add_argument('--test_file', help='File containing rows indicating the test dataset')
	valid_splitter.add_argument('--cross_validation', help='Runs maximum k-fold cross validation holding out 1 video at a time', action='store_true')
	parser.add_argument('--max_train_count', help='Maximum number of allowable videos to place into the training set (reduces RAM, currently unused)', default=np.inf, type=float)
	parser.add_argument('--seed', help='Random seed to use when training', default=0xC0FFEE, type=int)
	parser.add_argument('--out_results', help='Output results file', required=True)
	#
	args = parser.parse_args()

	# Only need to load in the validation set once if selected
	if not args.cross_validation:
		validation_videos = np.loadtxt(args.test_file, dtype=str)

	for feature_set in args.feature_set:
		for window_set in args.window_set:
			if not args.cross_validation:
				performance = classifier_performance_training(args.training_dataset, feature_set, window_set, validation_videos)
				write_performance(args.out_results, pd.DataFrame(performance, index=[0]))
			else:
				performances = loco_crossval(args.training_dataset, feature_set, window_set)
				for cur_performance in performances:
					write_performance(args.out_results, pd.DataFrame(cur_performance, index=[0]))

	# Report the usage for this run
	usage = getrusage(RUSAGE_SELF)
	print(f'Usage:\nUser Time: {usage.ru_utime}\nSystem Time: {usage.ru_stime}\nMemory (KB): {usage.ru_maxrss}')


if __name__ == '__main__':
	main(sys.argv[1:])
