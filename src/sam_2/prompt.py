"""Prompt class for interacting with SAM2."""

import numpy as np
from pathlib import Path
from typing import Union, List
import h5py


class Prompt:
	"""Stores information pertaining to a prompt for SAM2."""
	def __init__(self, frames: np.ndarray, labels: np.ndarray, points: np.ndarray):
		"""Initializes prompts for SAM2.

		Args:
			frames: frame indices for each prompt
			labels: vector of 1s (positive prompt) and 0s (negative prompts)
			points: matrix of [x,y] locations of point prompts
		
		Raises:
			ValueError if length of 3 args is not the same.
		"""
		if len(frames) != len(labels) or len(frames) != len(points):
			raise ValueError(f'Lengths of inputs do not match. Frames: {len(frames)}, Labels: {len(labels)}, Points: {len(points)}.')

		self._frames = frames
		self._labels = labels
		self._points = points

	@property
	def frames(self):
		return self._frames

	@property
	def labels(self):
		return self._labels

	@property
	def points(self):
		return self._points
	
	def iter_labels(self):
		"""Iterates over the labels stored.

		Returns:
			generator function of tuples of (frame, label, point)
			frame: frame index of the prompt
			label: positive (1) or negative (0) prompt
			point: np.ndarray of shape [1, 2] containing the x,y coordinate of the prompt
		"""
		for i in range(len(self._frames)):
			yield (self._frames[i], self._labels[i], self._points[i].reshape([1, 2]))

	@classmethod
	def from_pose_file(cls, pose: Path, frames: Union[int, List[int]], keypoint_idx: int = 6):
		"""Generates a prompt based on a Kumar Lab pose file.

		Args:
			pose: pose file to generate prompt
			frames: frames to use for prompts
			keypoint_idx: keypoint index for prompt

		Todo:
			Query only supports single mouse right now
		"""
		if isinstance(frames, int):
			query_frames = [frames]
		elif isinstance(frames, list):
			query_frames = frames
		else:
			raise ValueError('Frame queries must be either a single int or list of ints.')

		query_keypoints = np.zeros([len(query_frames), 2], dtype=np.float32)
		with h5py.File(pose, 'r') as f:
			for i, cur_frame in enumerate(query_frames):
				read_keypoints = f['poseest/points'][int(cur_frame)]
				# Lazily only pick first mouse if multimouse data
				if len(np.shape(read_keypoints)) == 3:
					read_keypoints = read_keypoints[0]
				# Pose data stored in [y,x]
				query_keypoints[i, :] = np.flip(read_keypoints[keypoint_idx], axis=-1).reshape([1, 2])

		return cls(query_frames, np.full([len(query_frames)], 1), query_keypoints)
