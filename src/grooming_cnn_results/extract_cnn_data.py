import pandas as pd
from sklearn import metrics
import numpy as np
import os
import re

# This was run on the prediction files from the original grooming inference


def get_evals_from_file(filename):
	"""Loads performance data from grooming paper scaling experiments.

	Args:
		filename: file to read in performance

	Returns:
		dictionary of performance metrics

	Notes:
		This file format was only used internally in the grooming paper.
		The data contained prediction data for every frame in the validation dataset for different subsets.
		2 unlabeled columns were:
			1. gt label
			2. raw prediction
	"""
	data = np.loadtxt(filename, delimiter=',')
	gt_labels = data[:, 0]
	pred_prob = data[:, 1]
	pred_class = pred_prob > 0.5
	eval_metrics = {}
	eval_metrics['accuracy'] = metrics.accuracy_score(gt_labels, pred_class)
	eval_metrics['precision'] = metrics.precision_score(gt_labels, pred_class)
	eval_metrics['recall'] = metrics.recall_score(gt_labels, pred_class)
	eval_metrics['f1'] = metrics.f1_score(gt_labels, pred_class, average='binary')
	eval_metrics['roc_auc'] = metrics.roc_auc_score(gt_labels, pred_prob)
	eval_metrics['instance'] = filename
	return eval_metrics


# Directory is from "TrainSetScaling folder" from the grooming paper.
files = np.array([x for x in os.listdir('.') if os.path.splitext(x)[1] == '.csv' and re.search('_meancons', x)])
# Remove performance on training dataset file
files = files[files != 'TrainingInference_meancons.csv']
results = pd.concat([pd.DataFrame(get_evals_from_file(x), index=[0]) for x in files])
# Dataset size are approximate and embedded in the filename.
# Only one without a size in filename is "Full", indicating the full training dataset
results['train_label_size'] = np.array([float(re.search('[0-9]+k', x).group()[:-1]) * 1000 if re.search('[0-9]+k', x) else 2181790 for x in results['instance'].values]).astype(int)
results['filter_set'] = 'cnn'
results.to_csv('scaling_results_cnn.csv', index=False)
