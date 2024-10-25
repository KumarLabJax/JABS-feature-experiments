"""Training script for evaluating model performance on random shuffles of the training dataset."""
from train_utils import TrainingDataset, Classifier
from feature_filtering import all_feature_set_keys
import pandas as pd
import numpy as np
import time
from resource import getrusage, RUSAGE_SELF
from pathlib import Path
import argparse
import os
import re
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
	"""
	training_dataset = TrainingDataset(training_file)
	training_dataset.filter_features(filter_set, window_set)
	training_dataset.set_validation_set(validation_set)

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
	# performance['validation_videos'] = training_dataset.

	return performance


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
	parser.add_argument('--test_file', help='File containing rows indicating the test dataset', default='validation_videos.csv')
	parser.add_argument('--max_train_count', help='Maximum number of allowable videos to place into the training set (reduces RAM)', default=np.inf, type=float)
	parser.add_argument('--seed', help='Random seed to use when training', default=0xC0FFEE, type=int)
	parser.add_argument('--out_results', help='Output results file', required=True)
	#
	args = parser.parse_args()
	validation_videos = np.loadtxt(args.test_file, dtype=str)
	for feature_set in args.feature_set:
		for window_set in args.window_set:
			performance = classifier_performance_training(args.training_dataset, feature_set, window_set, validation_videos)
			write_performance(args.out_results, performance)
	# Report the usage for this run
	print(getrusage(RUSAGE_SELF))


if __name__ == '__main__':
	main(sys.argv[1:])
