import pandas as pd
from sklearn import metrics
import numpy as np
import os
import re

# This was run on the prediction files from the original grooming inference


def get_evals_from_file(filename):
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


files = np.array([x for x in os.listdir('.') if os.path.splitext(x)[1] == '.csv' and re.search('_meancons', x)])
# Remove training inference
files = files[files != 'TrainingInference_meancons.csv']
results = pd.concat([pd.DataFrame(get_evals_from_file(x), index=[0]) for x in files])
results['train_label_size'] = np.array([float(re.search('[0-9]+k', x).group()[:-1])*1000 if re.search('[0-9]+k', x) else 2181790 for x in results['instance'].values]).astype(int)