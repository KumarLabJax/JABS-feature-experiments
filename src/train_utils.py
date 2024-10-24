"""Train a classifier and evaluate it on held out validation."""

import sklearn
import numpy as np
import pandas as pd
import h5py
import os
from typing import Tuple, List, Optional
from importlib import import_module
_xgboost = import_module("xgboost")

FEATURE_SUFFIX = 'features'
META_SUFFIX = 'meta'


def get_available_features(classifier: str) -> list:
	"""Gets the list of features available in a JABS exported classifier.

	Args:
		classifier: filename of the classifier file

	Returns:
		list of h5 keys indicating the available features
	"""
	with h5py.File(classifier, 'r') as h5:
		per_frame_folder = 'features/per_frame/'
		per_frame_keys = [per_frame_folder + x for x in h5[per_frame_folder].keys()]
		window_folder = 'features/window/'
		window_keys = [window_folder + x for x in h5[window_folder].keys()]

	return per_frame_keys + window_keys


def get_available_annotations(folder: str) -> list:
	"""Retrieves a list of available feature + metadata in a folder.

	Args:
		folder: the folder to search

	Returns:
		list containing the root names of each video example
	"""
	all_files = os.listdir(folder)
	feature_files, meta_files = [], []
	for cur_file in all_files:
		root_name = '_'.join(cur_file.split('_')[:-1])
		suffix = os.path.splitext(cur_file.split('_')[-1])[0]
		if suffix == FEATURE_SUFFIX:
			feature_files.append(root_name)
		elif suffix == META_SUFFIX:
			meta_files.append(root_name)
	return list(set(feature_files) & set(meta_files))


def read_set(folder: str, videos: List[str], feature_columns: List[str] = None, nrows: int = None) -> Tuple[List[np.ndarray], List[pd.DataFrame]]:
	"""Reads a group of annotation and feature pairs and returns a list of them.

	Args:
		folder: folder where annotations are present
		videos: list of videos to read
		feature_columns: optional. If supplied will only read the feature columns in the list
		nrows: number of rows to read. Default is all.

	Returns:
		tuple of lists for (labels, features)
		See `read_file` for format.
	"""
	labels = []
	features = []
	for video in videos:
		cur_label, cur_feature = read_file(folder, video, feature_columns, nrows)
		labels.append(cur_label)
		features.append(cur_feature)
	return labels, features


def read_file(folder: str, video: str, feature_columns: List[str] = None, nrows: int = None) -> Tuple[np.ndarray, pd.DataFrame]:
	"""Reads feature annotation pairs from a written out file.

	Args:
		folder: folder where the files are present
		video: name of the video to read
		feature_columns: optional. If supplied will only read the feature columns in the list
		nrows: number of rows to read. Default is all.

	Returns:
		tuple of (labels, features)
		labels: numpy array containing 0 (negative label), 1 (positive label), or -1 (unlabeled).
		features: pandas dataframe of the corresponding features for labels. Column names are the feature name  
	"""
	labels = pd.read_csv(folder + video + '_' + META_SUFFIX + '.csv', nrows=nrows)['labels'].values
	if feature_columns is None:
		features = pd.read_csv(folder + video + '_' + FEATURE_SUFFIX + '.csv', nrows=nrows)
	else:
		features = pd.read_csv(folder + video + '_' + FEATURE_SUFFIX + '.csv', nrows=nrows, usecols=feature_columns)
	return labels, features


def get_annotated_length(folder: str, video: str) -> int:
	"""Retrieves the number of annotations in a video.

	Args:
		folder: folder where the files are present
		video: name of the video to read

	Returns:
		integer count of the number of annotated frames
	"""
	labels = pd.read_csv(folder + video + '_' + META_SUFFIX + '.csv')['labels'].values
	return np.sum(labels >= 0)


def trim_annotations(labels: np.ndarray, features: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
	"""Trims annotations to only include annotated frames.

	Args:
		labels: input array of labels containing 0 (negative label), 1 (positive label), or -1 (unlabeled).
		features: dataframe of features of same length labels

	Returns:
		tuple of (labels, features) that are trimmed to exclude labels == -1
	"""
	to_keep = labels == -1
	return labels[~to_keep], features[~to_keep]


def combine_annotations(labels: List[np.ndarray], features: List[pd.DataFrame]) -> Tuple[np.ndarray, pd.DataFrame]:
	"""Combines all annotations and features into one.

	Args:
		labels: list of numpy arrays containing labels
		features: list of pandas dataframe containing features

	Returns:
		tuple of (labels, features) that have been combined into one
	"""
	n_features = [x.shape[1] for x in features]
	assert len(np.unique(n_features)) == 1
	return np.concatenate(labels), pd.concat(features).reset_index(drop=True)


def prep_set(labels: List[np.ndarray], features: List[pd.DataFrame]) -> Tuple[np.ndarray, pd.DataFrame]:
	"""Prepares a read-in set of annotations for training.

	Args:
		labels: List of label vectors
		features: List of feature matrices

	Returns:
		Tuple of (labels, features)
		Returned labels and features have been trimmed and combined for use in sklearn-like classifiers
	"""
	trimmed_labels = []
	trimmed_features = []
	for cur_label, cur_feature in zip(labels, features):
		cur_trim_l, cur_trim_f = trim_annotations(cur_label, cur_feature)
		trimmed_labels.append(cur_trim_l)
		trimmed_features.append(cur_trim_f)
	return combine_annotations(trimmed_labels, trimmed_features)


def train_classifier(labels: np.ndarray, features: pd.DataFrame, random_state: int = None) -> Tuple[_xgboost.XGBClassifier, np.ndarray]:
	"""Trains an xgboost classifier fit to the training data.

	Args:
		labels: training labels
		features: input features
		random_state: random state to use for the classifier

	Returns:
		tuple of classifier and feature_metrics
		classifier: trained xgboost classifier
		feature_metrics: array of feature importances
	"""
	if random_state:
		classifier = _xgboost.XGBClassifier(random_state=random_state)
	else:
		classifier = _xgboost.XGBClassifier()
	# classifier.feature_names = list(features.keys())
	classifier = classifier.fit(features.values, labels)
	importances = classifier.feature_importances_

	return classifier, importances


def infer_classifier(classifier: _xgboost.XGBClassifier, features: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
	"""Infers a classifier on new features.

	Args:
		classifier: the xgboost classifier to use for predicting
		features: features to predict on

	Returns:
		tuple of (predictions, probabilities)
	"""
	prediction_probs = classifier.predict_proba(features.values)
	return np.argmax(prediction_probs, axis=1), prediction_probs


def eval_predictions(gt_labels: np.ndarray, pred_prob: np.ndarray) -> dict:
	"""Reports evaluation metrics for the predictions.

	Args:
		gt_labels: Ground truth annotations
		pred_prob: Predictions as probabilities (shape: [len(gt_labels), 2])

	Returns:
		a dictionary of performance metrics
	"""
	eval_metrics = {}
	pred_class = pred_prob[:, 1] >= 0.5
	eval_metrics['accuracy'] = sklearn.metrics.accuracy_score(gt_labels, pred_class)
	eval_metrics['precision'] = sklearn.metrics.precision_score(gt_labels, pred_class)
	eval_metrics['recall'] = sklearn.metrics.recall_score(gt_labels, pred_class)
	eval_metrics['f1'] = sklearn.metrics.f1_score(gt_labels, pred_class, average='binary')
	try:
		eval_metrics['roc_auc'] = sklearn.metrics.roc_auc_score(gt_labels, pred_prob[:, 1])
	except ValueError:
		eval_metrics['roc_auc'] = np.nan
	return eval_metrics


def train_random_shuffle(train_labels: np.ndarray, train_features: pd.DataFrame, eval_labels: np.ndarray, eval_features: pd.DataFrame, n_shuffles: int = 1, classifier_seed: int = 0xC0FFEE) -> Tuple[pd.DataFrame, pd.DataFrame]:
	"""Trains multiple classifiers and reports the performance.

	Args:
		train_labels: training labels
		train_features: training features
		eval_labels: evaluation labels
		eval_features: evaluation features
		n_shuffles: number of times to train and evaluate a classifier (minor differences due to random seed in training)
		classifier_seed: if n_shuffles is 1, use this seed for the classifier

	Returns:
		tuple of 2 pandas dataframes
		dataframe 1: performance metrics
		dataframe 2: feature importances
	"""
	performance = []
	feature_importances = []
	for i in range(n_shuffles):
		classifier, feature_importance = train_classifier(train_labels, train_features, random_state=classifier_seed if n_shuffles == 1 else None)
		predictions, pred_prob = infer_classifier(classifier, eval_features)
		new_performance = eval_predictions(eval_labels, pred_prob)
		new_performance['instance'] = i
		performance.append(pd.DataFrame(new_performance, index=[0]))
		feature_importances.append(pd.DataFrame([feature_importance], index=[0], columns=train_features.columns))

	performance = pd.concat(performance)
	feature_importances = pd.concat(feature_importances)
	# Add in some useful info about the dataset it was trained on
	performance['train_label_size'] = len(train_labels)
	performance['train_not_behavior'] = np.sum(1 - train_labels)
	performance['train_behavior'] = np.sum(train_labels)

	return performance, feature_importances


def split_dataset_generator(input_videos: list, percent_train: Optional[float] = None, train_file_list: Optional[str] = None, test_file_list: Optional[str] = None, gumbel: Optional[float] = None) -> Tuple[list, list, Optional[list]]:
	"""Generator that splits a dataset into train/validation/test.

	Args:
		input_videos: video list for splitting
		percent_train: percent of videos to go into the train set
		train_file_list: Optional. If provided will split out the listed videos into the train set. Overrides percent_train
		test_file_list: Optional. If provided will split out the listed videos into the test set. If train and test list are provided and contain the same video, it will be placed into train.
		gumbel: Optional. If provided will sample from a gumbel distribution to preferentially sample fewer videos. Float is approximate mean of samples.

	Returns:
		tuple of (train, valid, optional[test])
		data is returns in the format of video keys
	"""
	remaining_videos = input_videos

	if train_file_list:
		train_videos = pd.read_csv(train_file_list, header=None, dtype=str)[0].values
		train_videos = [x for x in train_videos if x in remaining_videos]
		remaining_videos = np.setdiff1d(remaining_videos, train_videos)

	if test_file_list:
		test_videos = pd.read_csv(test_file_list, header=None, dtype=str)[0].values
		test_videos = [x for x in test_videos if x in remaining_videos]
		remaining_videos = np.setdiff1d(remaining_videos, test_videos)
	else:
		test_videos = None

	# trivial situation - all videos go into train
	if percent_train and percent_train >= 1:
		while True:
			yield remaining_videos, None, test_videos

	train_test_videos = remaining_videos
	while True:
		remaining_videos = train_test_videos
		# Split whatever remains if needed
		if train_file_list is None:
			if gumbel:
				rand_to_sample = int(np.clip(np.ceil(np.abs(np.random.gumbel(0, gumbel)) * len(remaining_videos))))
			elif percent_train:
				rand_to_sample = int(np.ciel(percent_train * len(remaining_videos)))
			else:
				rand_to_sample = int(np.ceil(np.random.random() * len(remaining_videos)))
			train_videos = np.random.choice(remaining_videos, rand_to_sample, replace=False)
			remaining_videos = np.setdiff1d(remaining_videos, train_videos)

		validation_videos = remaining_videos
		yield train_videos, validation_videos, test_videos





			
