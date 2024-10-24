import numpy as np
import pandas as pd
import sklearn
# JABS install directory
import sys
import os
from src.project import Project
from src.classifier import Classifier
from src.feature_extraction import IdentityFeatures
from src.feature_extraction import features
from src.pose_estimation.pose_est import PoseEstimation
import pathlib

project = Project('/media/bgeuther/Storage/TempStorage/grooming/training_seg/')
out_feature_folder = '/media/bgeuther/Storage/TempStorage/grooming/feature_dfs/'
# We're picking the first behavior in the project. Each JABS project can contain multiple behavior annotations.
behavior = project.load_metadata()['behaviors'][0]

# Feature name parsing
base_groups = [m(None, 1.0) for m in features._FEATURE_MODULES]
feature_name_dict = {'point_mask': [x.name for x in PoseEstimation.KeypointIndex]}
[feature_name_dict.update(grp.feature_names()) for grp in base_groups]
[feature_name_dict.update(grp) for grp in features._EXTENDED_FEATURE_MODULES[0].get_feature_names()]


for cur_video in project.videos:
	# Since this is only single mouse, mouse ID is always 0
	vid_labels = project.load_video_labels(cur_video).get_track_labels('0', behavior).get_labels()
	pose_obj = project.load_pose_est(pathlib.Path(cur_video))
	vid_features = IdentityFeatures(
		pathlib.Path(cur_video), 0, project.feature_dir, pose_obj,
		force=True, distance_scale_factor=pose_obj.cm_per_pixel,
		extended_features=project.extended_features
	)
	frame_features = vid_features.get_per_frame(False)
	window_features = vid_features.get_window_features(16, False)
	#
	feature_df = []
	for feature_grp, feature_mat in frame_features.items():
		if feature_grp in feature_name_dict.keys():
			feature_names = feature_name_dict[feature_grp]
			feature_df.append(pd.DataFrame(data=feature_mat, columns=feature_names))
		else:
			print(f'{feature_grp} not in name dict... skipping')
	#
	for feature_grp, feature_mat in window_features.items():
		if feature_grp in feature_name_dict.keys():
			feature_names = feature_name_dict[feature_grp]
			for op, mat in feature_mat.items():
				new_feature_names = [op + ' ' + x for x in feature_names]
				feature_df.append(pd.DataFrame(data=mat, columns=new_feature_names))
		else:
			print(f'{feature_grp} not in name dict... skipping')
	#
	feature_df = pd.concat(feature_df, axis=1)
	meta_df = pd.DataFrame({'labels': vid_labels, 'vid_name': cur_video})
	#
	feature_df.to_csv(out_feature_folder + os.path.splitext(cur_video)[0] + '_features.csv', index=False)
	meta_df.to_csv(out_feature_folder + os.path.splitext(cur_video)[0] + '_meta.csv', index=False)
	#all_features.append(feature_df)
	#all_meta.append(meta_df)


# all_features = pd.concat(all_features).reset_index(drop=True)
# all_meta = pd.concat(all_meta).reset_index()

# all_features.to_csv('../exported_features.csv', index=False)
# all_meta.to_csv('../exported_meta.csv', index=False)
