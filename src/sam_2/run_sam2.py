"""Script largely adopted from SAM2 video example notebook: https://github.com/facebookresearch/sam2/blob/main/notebooks/video_predictor_example.ipynb."""

import os
import numpy as np
import torch
from plotting import plot_mask, get_contours
from prompt import Prompt
import cv2
import warnings
import argparse
from pathlib import Path
from typing import Dict
import queue
import sys
# sam2 is not currently installable via pip, so it needs a path to the compiled git module
# in the singularity container it is installed and added to path under /sam2
from sam2.build_sam import build_sam2_video_predictor
# if using Apple MPS, fall back to CPU for unsupported ops
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
# Todo:
# Fix the submodule importing of these functions
# This file assumes that you're calling it from the root folder (e.g. src/sam2/run_sam2.py)
sys.path.append('submodules/mouse_tracking_runtime/')
from deployment_runtime.utils import prediction_saver, write_seg_data, pad_contours


def predict_on_video(video: Path, prompt: Prompt, checkpoint: Path, model: Path = Path('configs/sam2.1/sam2.1_hiera_l.yaml')):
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
			frame_idx=int(cur_frame),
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


def export_seg_data(predictions: Dict, out_pose: Path, link_ids: bool = False):
	"""Write the segmentation predictions out to a Kumar Lab pose_v6 file.

	Args:
		predictions: SAM2 dict of predictions
		out_pose: file to write pose data
		link_ids: should segmentation data written out attempt to link identities?
	"""
	segmentation_results = prediction_saver(dtype=np.int32, pad_value=-1)
	seg_flag_results = prediction_saver(dtype=bool)

	# Warning: This presumes that all frames were predicted. Any frames that may have been skipped for some reason won't work here.
	frame_idxs = sorted(predictions.keys())
	for cur_frame in frame_idxs:
		predicted_mask = predictions[cur_frame][1]
		contours, flags = get_contours(predicted_mask)
		contour_matrix = pad_contours(contours)

		if len(flags) > 0:
			flag_matrix = np.asarray(flags[0][:, 3] == -1).reshape([1, 1, -1])
		else:
			flag_matrix = np.zeros([0])
		try:
			segmentation_results.results_receiver_queue.put((1, np.expand_dims(contour_matrix, (0, 1))), timeout=500)
			seg_flag_results.results_receiver_queue.put((1, flag_matrix), timeout=500)
		except queue.Full:
			if not segmentation_results.is_healthy():
				print('Writer thread died unexpectedly.', file=sys.stderr)
				sys.exit(1)
			print(f'WARNING: Skipping inference on frame {cur_frame}')
			continue

	segmentation_results.results_receiver_queue.put((None, None))
	seg_flag_results.results_receiver_queue.put((None, None))
	segmentation_matrix = segmentation_results.get_results()
	flag_matrix = seg_flag_results.get_results()
	write_seg_data(out_pose, segmentation_matrix, flag_matrix, 'sam2.1_hiera_large.pt', 'sam2.1_hiera_l', skip_matching=not link_ids)


def main(argv):
	parser = argparse.ArgumentParser(description='Script that infers SAM2 on a video.')
	parser.add_argument('--video', help='Input video to run SAM2 on', type=str, required=True)
	parser.add_argument('--pose', help='Input pose file for queries', type=str, required=True)
	parser.add_argument('--frame', help='Frames to add to prompt', nargs='+', default=[0])
	parser.add_argument('--out_video', help='Output video to render', default=None, type=str)
	parser.add_argument('--out_pose', help='Output pose file to write segmentation data', default=None, type=str)
	parser.add_argument('--sam_checkpoint', help='Checkpoint SAM2 model to use', default='/sam2/checkpoints/sam2.1_hiera_large.pt')
	parser.add_argument('--link_ids', help='When writing the data to a pose file, will attempt to link segmentations to mouse IDs. Requires pose data to exist in the file.', default=False, action='store_true')
	#
	args = parser.parse_args()
	prompts = Prompt.from_pose_file(args.pose, args.frame)
	sam2_predictions = predict_on_video(args.video, prompts, args.sam_checkpoint)
	if args.out_video is not None:
		render_video(sam2_predictions, args.video, args.out_video)
	if args.out_pose is not None:
		export_seg_data(sam2_predictions, args.out_pose, args.link_ids)


if __name__ == '__main__':
	main(sys.argv[1:])
