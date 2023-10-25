from train_utils import get_available_annotations, get_annotated_length, split_dataset_generator, read_set, prep_set, train_random_shuffle
from feature_filtering import filter_feature_df
import pandas as pd
import numpy as np

feature_folder = '/media/bgeuther/Storage/TempStorage/cvpr_2024/feature_dfs/'
test_file_list = '/media/bgeuther/Storage/TempStorage/cvpr_2024/validation_videos.csv'
seed = 0xC0FFEE

full_vid_list = get_available_annotations(feature_folder)
label_lengths = [get_annotated_length(feature_folder, x) for x in full_vid_list]

vids_with_labels = np.asarray(full_vid_list)[np.asarray(label_lengths) > 0].tolist()

split_generator = split_dataset_generator(vids_with_labels, test_file_list=test_file_list)

# Note that we're using a constant test set, so we don't need to re-load it every iteration
filter_set = 'segmentation'
_, _, test_set = next(split_generator)
eval_labels, eval_features = read_set(feature_folder, test_set)
eval_labels, eval_features = prep_set(eval_labels, eval_features)
eval_features = filter_feature_df(eval_features, filter_set)

results = []
for i in range(10):
	train_set, _, test_set = next(split_generator)
	train_labels, train_features = read_set(feature_folder, train_set)
	train_labels, train_features = prep_set(train_labels, train_features)
	train_features = filter_feature_df(train_features, filter_set)
	performance = train_random_shuffle(train_labels, train_features, eval_labels, eval_features, n_shuffles=1, classifier_seed=seed)
	# Add in some useful info to the performance
	performance['seed'] = seed
	performance['filter_set'] = filter_set
	# performance['video_list'] = train_set
	# write out video list to reproduce?
	results.append(performance)
