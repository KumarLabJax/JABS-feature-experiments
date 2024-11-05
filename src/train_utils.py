"""Train a classifier and evaluate it on held out validation."""

import sklearn
import numpy as np
import pandas as pd
import h5py
from typing import Tuple, List
from pathlib import Path
from .feature_filtering import filter_feature_list
from importlib import import_module
_xgboost = import_module("xgboost")


class TrainingDataset:
	"""A JABS exported training dataset."""
	def __init__(self, file: Path):
		"""Initializes a training dataset class.

		Args:
			file: A JABS exported training dataset h5 file
		"""
		self._file = file
		self._populate_features()
		self._populate_split_metadata()
		self._all_video_names = [x['video'] for x in self._split_metadata.values()]
		self._training_split = [int(x) for x in self._split_metadata.keys()]
		self._validation_split = []

	@property
	def features(self):
		return self._features

	@property
	def feature_set(self):
		return self._feature_set

	@property
	def window_set(self):
		return self._window_set

	@property
	def all_video_names(self):
		return self._all_video_names

	@property
	def training_split(self):
		return self._training_split
	
	@property
	def validation_split(self):
		return self._validation_split

	def _populate_features(self):
		"""Gets the list of features available in a JABS exported classifier."""
		with h5py.File(self._file, 'r') as h5:
			per_frame_folder = 'features/per_frame/'
			per_frame_keys = [per_frame_folder + x for x in h5[per_frame_folder].keys()]
			window_folder = 'features/window/'
			window_keys = [window_folder + x for x in h5[window_folder].keys()]
			# Remove the features that should be removed from JABS
			per_frame_keys = [x for x in per_frame_keys if 'point_mask' not in x]
			window_keys = [x for x in window_keys if 'point_mask' not in x]

		self._features = per_frame_keys + window_keys
		self._feature_set = 'all'
		self._window_set = 'all'

	def _populate_split_metadata(self):
		"""Gets the list of video-identity groups for splitting data."""
		self._split_metadata = {}
		with h5py.File(self._file, 'r') as h5:
			group_data = h5['group'][...]
			group_keys, group_counts = np.unique(group_data, return_counts=True)
			for cur_group, cur_count in zip(group_keys, group_counts):
				video = h5[f'group_mapping/{cur_group}/video_name'][...][0].decode()
				identity = h5[f'group_mapping/{cur_group}/identity'][...][0]
				self._split_metadata[f'{cur_group}'] = {
					'count': cur_count,
					'video': Path(video).stem,
					'identity': identity,
				}

	def filter_features(self, base_keys: str = None, window_keys: str = None, reset: bool = False):
		"""Filters the current features.

		Args:
			base_keys: key for filters from `feature_filtering.all_feature_set_keys`
			window_keys: key for filters from window groups
			reset: reset the state of filters before filtering

		Raises:
			ValueError if keys have already been filtered and reset is not enabled.
		"""
		if reset:
			self._populate_features()

		if base_keys is None:
			base_keys = self._feature_set
		elif self._feature_set != 'all' and self._feature_set != base_keys:
			raise ValueError(f'Base features already filtered {self._feature_set}, attempting to filter again with {base_keys}.')

		if window_keys is None:
			window_keys = self._window_set
		elif self._window_set != 'all' and self._window_set != window_keys:
			raise ValueError(f'Window features already filtered {self._window_set}, attempting to filter again with {window_keys}.')

		self._features = filter_feature_list(self._features, base_keys, window_keys)
		self._feature_set = base_keys
		self._window_set = window_keys

	def set_validation_set(self, validation_videos: List[str]):
		"""Sets the current validation set groups.

		Args:
			validation_videos: list of video keys to select groups

		Notes:
			Validation videos can include or exclude folders and suffixes. These need to be unique in a JABS project, so can be stripped safely.

		Todo:
			Multiple animals can exist in a video. This currently holds out all animals in a video.
		"""
		video_stems = [Path(x).stem for x in validation_videos]
		if not np.all(np.isin(video_stems, np.asarray(self._all_video_names))):
			raise ValueError(f'Not all validation video filenames were matched.')

		cur_train_set = []
		cur_valid_set = []
		for key, value in self._split_metadata.items():
			if value['video'] in video_stems:
				cur_valid_set.append(int(key))
			else:
				cur_train_set.append(int(key))

		self._training_split = cur_train_set
		self._validation_split = cur_valid_set

	def _read_labels(self):
		"""Reads the labels and splits them into train/valid groups.

		Returns:
			tuple of (train_labels, valid_labels)
			train_labels: np.ndarray of training labels
			valid_labels: np.ndarray of validation labels
		"""
		with h5py.File(self._file, 'r') as h5:
			group_data = h5['group'][...]
			all_labels = h5['label'][...]

		train_idxs = np.isin(group_data, self._training_split)
		valid_idxs = ~train_idxs

		train_labels = all_labels[train_idxs]
		valid_labels = all_labels[valid_idxs]
		return train_labels, valid_labels

	def _read_features(self):
		"""Reads the feature dataframes and splits them into train/valid groups.

		Returns:
			tuple of (train_features, valid_features)
			train_labels: pd.DataFrame of training features
			valid_features: pd.DataFrame of validation features
		"""
		with h5py.File(self._file, 'r') as h5:
			group_data = h5['group'][...]

		train_idxs = np.isin(group_data, self._training_split)
		valid_idxs = ~train_idxs

		train_columns = {}
		valid_columns = {}
		with h5py.File(self._file, 'r') as h5:
			for cur_feature in self._features:
				vector = h5[cur_feature][...]
				train_columns[cur_feature] = vector[train_idxs]
				valid_columns[cur_feature] = vector[valid_idxs]

		return pd.DataFrame(train_columns), pd.DataFrame(valid_columns)

	def check_valid_labels(self, min_behavior: int = 30, min_not_behavior: int = 30) -> bool:
		"""Checks if the validation set contains sufficient labels to evaluate.

		Args:
			min_behavior: minimum count of frames labeled behavior
			min_not_behavior: minimum count of frames labeled not behavior

		Returns:
			boolean indicating if the validation has minimum labels per class
		"""
		_, valid_labels = self._read_labels()

		behavior_check = np.sum(valid_labels == 1) >= min_behavior
		not_behavior_check = np.sum(valid_labels == 0) >= min_not_behavior

		return np.logical_and(behavior_check, not_behavior_check)

	def get_train_val_dfs(self):
		"""Reads and generates training and validation dataframes.

		Returns:
			tuple of (training_features, training_labels, validation_features, validation_labels)
			training_features: pandas dataframe containing training feature matrix
			training_labels: numpy array of same length of training_features
			validation_features: pandas dataframe containing validation feature matrix
			validation_labels: numpy array of same length of validation_features
		"""
		train_labels, valid_labels = self._read_labels()
		train_features, valid_features = self._read_features()

		return train_features, train_labels, valid_features, valid_labels
		

class Classifier:
	def __init__(self):
		self._classifier = None

	def train_classifier(self, labels: np.ndarray, features: pd.DataFrame, random_state: int = None):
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
		classifier.feature_names = list(features.keys())
		self._classifier = classifier.fit(features.values, labels)

	def infer_classifier(self, features: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
		"""Infers a classifier on new features.

		Args:
			classifier: the xgboost classifier to use for predicting
			features: features to predict on

		Returns:
			tuple of (predictions, probabilities)
		"""
		if self._classifier is None:
			raise ValueError('No classifier trained yet. Please call this.train_classifier.')

		prediction_probs = self._classifier.predict_proba(features.values)
		return np.argmax(prediction_probs, axis=1), prediction_probs

	@staticmethod
	def eval_predictions(gt_labels: np.ndarray, pred_prob: np.ndarray) -> dict:
		"""Reports evaluation metrics for the predictions.

		Args:
			gt_labels: Ground truth annotations
			pred_prob: Predictions as probabilities (shape: [len(gt_labels), 2])

		Returns:
			a dictionary of performance metrics including:
			{
				accuracy: accuracy on validation set
				precision: precision on validation set
				recall: recall on validation set
				f1: f1 score on validation set
				roc_auc: area under roc curve
				validation_label_size: number of labels in validation set
				validation_not_behavior: number of not-behavior labels in validation ground truth
				validation_behavior: number of behavior labels in validation ground truth
			}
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

		eval_metrics['validation_label_size'] = len(gt_labels)
		eval_metrics['validation_not_behavior'] = np.sum(gt_labels == 1)
		eval_metrics['validation_behavior'] = np.sum(gt_labels == 0)
		return eval_metrics
