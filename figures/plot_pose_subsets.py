"""Plotting script for generating the keypoint subset + segmentation panels."""
import plotnine as p9
import pandas as pd
import numpy as np
import cv2
import h5py
from typing import List, Optional
from feature_filtering import all_keypoint_subsets, keypoint_regex
keypoint_idxs = {key: i for i, key in enumerate(keypoint_regex.keys())}

frame = 10
pose_file = '/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/keypoint_pose_sets/2009_pose_est_v6.h5'

with h5py.File(pose_file, 'r') as f:
	pose = f['poseest/points'][frame, 0, :, :]
	segmentation = f['poseest/seg_data'][frame, 0, :, :, :]


JABS_SKELETON = [
	[0, 3],
	[3, 6],
	[6, 9],
	[9, 10],
	[10, 11],
	[0, 1],
	[0, 2],
	[6, 4],
	[6, 5],
	[9, 7],
	[9, 8],
]

MARS_SKELETON = [
	[0, 1],
	[1, 3],
	[3, 7],
	[7, 9],
	[9, 8],
	[8, 3],
	[3, 2],
	[2, 0],
	[9, 10],
	[10, 11],
]

SUN_SKELETON = [
	[0, 3],
	[1, 3],
	[2, 3],
	[9, 3],
]


def plot_pose(pose, keypoint_mask: List[int] = [], keypoint_skeleton: List[List[int]] = JABS_SKELETON, hidden_color: Optional[str] = None, size: Optional[int] = 1) -> p9.ggplot:
	"""Returns a plot containing the keypoints plotted as a skeleton.

	Args:
		pose: pose data
		keypoint_mask: List of keypoint indices to remove from the plot
		keypoint_skeleton: Keypoint links to use, default JABS
		hidden_color: Optional. If provided, will still plot keypoints/lines but instead with the provided color
		size: Size parameter for lines and points. Lines are scaled at half the keypoint size.

	Returns:
		Plotnine plot object with the skeleton and keypoints plotted.
	"""
	pose_subset = np.delete(pose, keypoint_mask, axis=0)
	pose_df = pd.DataFrame({'x': pose_subset[:, 0], 'y': pose_subset[:, 1]})
	if hidden_color:
		hidden_keypoints = pose[keypoint_mask, :]
		hidden_keypoints = pd.DataFrame({'x': hidden_keypoints[:, 0], 'y': hidden_keypoints[:, 1]})
		hidden_line_df = []
	line_df = []
	for i, pair in enumerate(keypoint_skeleton):
		if np.any([np.isin(x, keypoint_mask) for x in pair]):
			if hidden_color:
				hidden_line_df.append(pd.DataFrame({'x': pose[pair, 0], 'y': pose[pair, 1], 'grp': i}))
			continue
		line_df.append(pd.DataFrame({'x': pose[pair, 0], 'y': pose[pair, 1], 'grp': i}))
	plot = p9.ggplot()
	if hidden_color:
		if len(hidden_line_df) > 0:
			hidden_line_df = pd.concat(hidden_line_df)
			plot += p9.geom_line(hidden_line_df, p9.aes(x='x', y='y', group='grp'), color=hidden_color, size=size / 2)
		plot += p9.geom_point(hidden_keypoints, p9.aes(x='x', y='y'), color=hidden_color, size=size)
	if len(line_df) > 0:
		line_df = pd.concat(line_df)
		plot += p9.geom_line(line_df, p9.aes(x='x', y='y', group='grp'), color='red', size=size / 2)
	plot += p9.geom_point(pose_df, p9.aes(x='x', y='y'), color='red', size=size)
	plot += p9.theme_void()
	plot += p9.theme(aspect_ratio=1.0)
	return plot


def make_egocentric_points(pose: np.ndarray, align_keypoints: List[int] = [0, 9]) -> np.ndarray:
	"""Transforms a keypoint list to be egocentric based on alignment keypoints.

	Args:
		pose: pose to transform
		align_keypoints: indices of the keypoints to align to
	"""
	assert len(align_keypoints) == 2
	angle = np.arctan2(pose[align_keypoints[1], 0].astype(float) - pose[align_keypoints[0], 0].astype(float), pose[align_keypoints[1], 1].astype(float) - pose[align_keypoints[0], 1].astype(float)) + np.pi / 2
	center = np.mean(pose[align_keypoints], axis=0)
	transform_mat = cv2.getRotationMatrix2D([0., 0.], angle=angle * 180 / np.pi, scale=1.0)
	transformed_keypoints = np.dot(pose - center, transform_mat)[:, :2]
	return transformed_keypoints


def plot_seg(seg_data: np.ndarray, size: Optional[int] = 1) -> p9.ggplot:
	"""Plots segmentation contour on a frame.

	Args:
		seg_data: a full matrix of shape [n_contours, n_points, 2] that contains -1 padded point data
		size: Size parameter for lines and points

	Returns:
		Plotnine plot object containing the segmentation contour.
	"""
	trimmed_contours = [trim_contour(seg_data[i]) for i in range(seg_data.shape[0])]
	plot_df = []
	for i, c in enumerate(trimmed_contours):
		tmp_df = pd.DataFrame({'x': c[:, 1], 'y': c[:, 0], 'idx': i})
		tmp_df['xend'], tmp_df['yend'] = np.split(np.roll(tmp_df[['x', 'y']].values, 1, axis=0), 2, axis=1)
		plot_df.append(tmp_df)
	plot_df = pd.concat(plot_df)
	plot = p9.ggplot()
	plot += p9.geom_segment(plot_df, p9.aes(x='x', y='y', xend='xend', yend='yend', group='idx'), color='red', size=size)
	plot += p9.theme_void()
	plot += p9.theme(aspect_ratio=1.0)
	return plot


def trim_contour(contour_data: np.ndarray, default: int = -1) -> np.ndarray:
	"""Trims contour data by the default values.

	Args:
		contour_data: array of shape [n_points, 2] that contains padded contour data
		default: the pad value for the data

	Returns:
		contour data. If the contour data is all pads, the shape is [0,2]
	"""
	assert contour_data.ndim == 2
	assert contour_data.shape[1] == 2
	detected_pads = np.all(contour_data == default, axis=1)
	if np.all(detected_pads):
		return np.zeros([0, 2], dtype=np.int16)
	return contour_data[~detected_pads, :]


size = 12
egocentric_pose = make_egocentric_points(pose)
plot_pose(egocentric_pose, [], hidden_color='gray', size=size).save('JABS_Skeleton.svg')
for subset_key, subset_list in all_keypoint_subsets.items():
	if subset_key == 'sun_wang_paper_mars_no_tail':
		skeleton = SUN_SKELETON
	elif subset_key == 'mars_no_front_paws_no_center_spine':
		skeleton = MARS_SKELETON
	elif subset_key == 'nose_butt':
		skeleton = [[0, 9]]
	else:
		skeleton = JABS_SKELETON
	keypoints_to_remove = [idx for key, idx in keypoint_idxs.items() if key not in subset_list]
	plot = plot_pose(egocentric_pose, keypoints_to_remove, skeleton, hidden_color='gray', size=size)
	# print(plot)
	plot.save(f'{subset_key}_Skeleton.svg')


plot_seg(segmentation, size=size / 2).save('Segmentation.svg')
