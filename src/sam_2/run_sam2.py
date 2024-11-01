"""Script largely adopted from SAM2 video example notebook: https://github.com/facebookresearch/sam2/blob/main/notebooks/video_predictor_example.ipynb."""

import os
import sys
import numpy as np
import torch
from plotting import plot_mask
import cv2
import warnings
# sam2 is not currently installable via pip, so it needs a path to the compiled git module
sam2_module_dir = '/media/bgeuther/Storage/TempStorage/cvpr_2024/sam2_code/sam2/'
sys.path.append(sam2_module_dir)
from sam2.build_sam import build_sam2_video_predictor
# if using Apple MPS, fall back to CPU for unsupported ops
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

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

# These need to be changed based on where the models are placed
sam2_checkpoint = sam2_module_dir + "../checkpoints/sam2.1_hiera_large.pt"
# For some reason, model config NEEDS to be a local path and it strips full path leading slash out
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

# Initialize the state
video_dir = '/media/bgeuther/Storage/classifiers/cvpr_2025/sam2/OFT_5_part.mp4'
# video_dir = '/media/bgeuther/Storage/classifiers/cvpr_2025/sam2/LL1-B2B+2016-02-16_BG+LL1-2_NOR_M_90000.avi'
inference_state = predictor.init_state(video_path=video_dir, offload_video_to_cpu=True)

predictor.reset_state(inference_state)
ann_frame_idx = 9  # the frame index we interact with
ann_obj_id = 1  # give a unique id to each object we interact with (it can be any integers)

# Let's add a positive click at (x, y) = (210, 350) to get started
# OFT_5.avi annotates frame 9
points = np.array([[454, 325]], dtype=np.float32)
# LL1-B2B+2016-02-16_BG+LL1-2_NOR_M_90000.avi annotates frame 0
# points = np.array([[400, 320]], dtype=np.float32)
# for labels, `1` means positive click and `0` means negative click
labels = np.array([1], np.int32)
_, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
	inference_state=inference_state,
	frame_idx=ann_frame_idx,
	obj_id=ann_obj_id,
	points=points,
	labels=labels,
)

video_segments = {}  # video_segments contains the per-frame segmentation results
# Need to propagate both directions
# Backwards in time
for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state, reverse=True):
	video_segments[out_frame_idx] = {
		out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
		for i, out_obj_id in enumerate(out_obj_ids)
	}
# Forward in time
for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state, reverse=False):
	video_segments[out_frame_idx] = {
		out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
		for i, out_obj_id in enumerate(out_obj_ids)
	}

# render the segmentation results every few frames
vis_frame_stride = 1
# plt.close("all")

in_reader = cv2.VideoCapture(video_dir)
out_writer = cv2.VideoWriter('prediction.mp4', cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (int(in_reader.get(cv2.CAP_PROP_FRAME_WIDTH)), int(in_reader.get(cv2.CAP_PROP_FRAME_HEIGHT))), True)
num_frames = int(in_reader.get(cv2.CAP_PROP_FRAME_COUNT))
# Only available for h264... which isn't in the pip version due to licensing issues
# out_writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 100.)
for out_frame_idx in range(0, num_frames, vis_frame_stride):
	_ = in_reader.set(cv2.CAP_PROP_POS_FRAMES, out_frame_idx)
	ret, frame = in_reader.read()
	if ret == 0:
		# frame failed to read
		continue
	try:
		for out_obj_id, out_mask in video_segments[out_frame_idx].items():
			frame = plot_mask(frame, out_mask, obj_id=out_obj_id)
	except KeyError:
		# no predictions made on that frame
		pass
	out_writer.write(frame)
	# cv2.imwrite('frame.png', frame)

out_writer.release()
in_reader.release()
