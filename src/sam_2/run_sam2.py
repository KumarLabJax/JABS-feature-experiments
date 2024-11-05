"""Script largely adopted from SAM2 video example notebook: https://github.com/facebookresearch/sam2/blob/main/notebooks/video_predictor_example.ipynb."""

import os
import numpy as np
import torch
from plotting import plot_mask
import cv2
import warnings
import argparse
from pathlib import Path
from typing import List, Union, Dict
import h5py
# sam2 is not currently installable via pip, so it needs a path to the compiled git module
# in the singularity container it is installed and added to path under /sam2
from sam2.build_sam import build_sam2_video_predictor
# if using Apple MPS, fall back to CPU for unsupported ops
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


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
				read_keypoints = f['poseest/points'][cur_frame]
				# Lazily only pick first mouse if multimouse data
				if len(np.shape(read_keypoints)) == 3:
					read_keypoints = read_keypoints[0]
				# Pose data stored in [y,x]
				query_keypoints[i, :] = np.flip(read_keypoints[keypoint_idx], axis=-1).reshape([1, 2])

		return cls(query_frames, np.full([len(query_frames)], 1), query_keypoints)


def predict_on_video(video: Path, prompt: Prompt, checkpoint: Path = Path('/sam2/checkpoints/sam2.1_hiera_large.pt'), model: Path = Path('configs/sam2.1/sam2.1_hiera_l.yaml')):
	"""Predicts SAM2 on the video given prompts.

	Args:
		video: video to predict on
		prompt: prompts used for predicting
		checkpoint: sam2 checkpoint
		model: sam2 model config
	
	Returns:
		SAM2 structured prediction dict
		Dict has the following structure:
		{
			frame_idx_1: {
				obj_id: np.ndarray of shape [img_w, img_h]
			}
		}
	"""
	if torch.cuda.is_available():
		device = torch.device("cuda")
	elif torch.backends.mps.is_available():
		device = torch.device("mps")
	else:
		device = torch.device("cpu")

	if device.type == "cuda":
		# use bfloat16 for the entire notebook
		torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
		# turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
		if torch.cuda.get_device_properties(0).major >= 8:
			torch.backends.cuda.matmul.allow_tf32 = True
			torch.backends.cudnn.allow_tf32 = True
	elif device.type == "mps":
		warnings.warn(
			"\nSupport for MPS devices is preliminary. SAM 2 is trained with CUDA and might "
			"give numerically different outputs and sometimes degraded performance on MPS. "
			"See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
		)

	predictor = build_sam2_video_predictor(str(model), str(checkpoint), device=device)

	inference_state = predictor.init_state(video_path=video, offload_video_to_cpu=True)

	predictor.reset_state(inference_state)

	# Add prompts
	for cur_frame, cur_label, cur_points in prompt.iter_labels():
		_, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
			inference_state=inference_state,
			frame_idx=cur_frame,
			obj_id=1,  # unique id for mouse
			points=cur_points,
			labels=np.array([cur_label], dtype=np.int32),
		)

	video_segments = {}

	# Backwards in time predictions
	for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state, reverse=True):
		video_segments[out_frame_idx] = {
			out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
			for i, out_obj_id in enumerate(out_obj_ids)
		}
	# Forwards in time predictions
	for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state, reverse=False):
		video_segments[out_frame_idx] = {
			out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
			for i, out_obj_id in enumerate(out_obj_ids)
		}

	return video_segments


def render_video(predictions: Dict, video: Path, out_video: Path):
	"""Renders the segmentation results on a video.

	Args:
		predictions: SAM2 dict of predictions
		video: video to render results on
		out_video: output video
	"""
	in_reader = cv2.VideoCapture(video)
	out_writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), float(in_reader.get(cv2.CAP_PROP_FPS)), (int(in_reader.get(cv2.CAP_PROP_FRAME_WIDTH)), int(in_reader.get(cv2.CAP_PROP_FRAME_HEIGHT))), True)
	num_frames = int(in_reader.get(cv2.CAP_PROP_FRAME_COUNT))
	# Only available for h264... which isn't in the pip version due to licensing issues
	# out_writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 100.)
	for out_frame_idx in range(0, num_frames):
		_ = in_reader.set(cv2.CAP_PROP_POS_FRAMES, out_frame_idx)
		ret, frame = in_reader.read()
		if ret == 0:
			# frame failed to read
			continue
		try:
			for out_obj_id, out_mask in predictions[out_frame_idx].items():
				frame = plot_mask(frame, out_mask, obj_id=out_obj_id)
		except KeyError:
			# no predictions made on that frame
			pass
		out_writer.write(frame)
		# cv2.imwrite('frame.png', frame)

	out_writer.release()
	in_reader.release()


def write_seg_data(predictions: Dict, out_pose: Path):
	"""Write the segmentation predictions out to a Kumar Lab pose_v6 file.

	Args:
		predictions: SAM2 dict of predictions
		out_pose: file to write pose data
	"""
	raise NotImplementedError


def main(argv):
	parser = argparse.ArgumentParser(description='Script that infers SAM2 on a video.')
	parser.add_argument('--video', help='Input video to run SAM2 on', type=str, required=True)
	parser.add_argument('--pose', help='Input pose file for queries', type=str, required=True)
	parser.add_argument('--frame', help='Frames to add to prompt', nargs='+', default=[0])
	parser.add_argument('--out_video', help='Output video to render', default=None, type=str)
	parser.add_argument('--out_pose', help='Output pose file to write segmentation data', default=None, type=str)
	#
	args = parser.parse_args()
	prompts = Prompt.from_pose_file(args.pose, args.frame)
	sam2_predictions = predict_on_video(args.video, prompts)
	if args.out_video is not None:
		render_video(sam2_predictions, args.video, args.out_video)
	if args.out_pose is not None:
		write_seg_data(sam2_predictions, args.out_pose)


if __name__ == '__main__':
	main()
