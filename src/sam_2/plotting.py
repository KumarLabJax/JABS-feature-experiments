"""Rendering utility functions for plotting SAM2 predictions on the image."""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import List


def get_contours(mask_img: np.ndarray, min_contour_area: float = 50.0) -> List[np.ndarray]:
	"""Creates an opencv-complaint contour list given a mask.

	Args:
		mask_img: binary image of shape [width, height]
		min_contour_area: contours below this area are discarded

	Returns:
		Tuple of (contours, heirarchy)
		contours: Opencv-complains list of contours
		heirarchy: Opencv contour heirarchy
	"""
	if np.any(mask_img):
		contours, tree = cv2.findContours(mask_img.astype(np.uint8).squeeze(0), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
		if min_contour_area > 0:
			contours_to_keep = []
			for i, contour in enumerate(contours):
				if cv2.contourArea(contour) > min_contour_area:
					contours_to_keep.append(i)
			if len(contours_to_keep) > 0:
				contours = [contours[x] for x in contours_to_keep]
				tree = tree[0, np.array(contours_to_keep), :].reshape([1, -1, 4])
			else:
				contours = []
		if len(contours) > 0:
			return contours, tree
	return [np.zeros([0, 2], dtype=np.int32)], [np.zeros([0, 4], dtype=np.int32)]


def plot_mask(img, mask, obj_id=None, random_color=False):
	"""Plots the mask on an image.

	Args:
		img: image to render the mask onto
		mask: mask to render on the image
		obj_id: object id (used for color)
		random_color: use a random color?

	Returns:
		copy of img with mask rendered on it
	"""
	# This color selection matches SAM2's selection
	# https://github.com/facebookresearch/sam2/blob/main/notebooks/video_predictor_example.ipynb
	if random_color:
		color = np.random.random(3)
	else:
		cmap = plt.get_cmap("tab10")
		cmap_idx = 0 if obj_id is None else obj_id
		color = np.array([*cmap(cmap_idx)[:3]])

	# Convert to contours for rendering
	contours, _ = get_contours(mask)
	new_frame = img.copy()
	# Color is adjusted to be opencv's BGR sorting
	_ = cv2.drawContours(new_frame, contours, -1, color[[2, 0, 1]] * 256 * 0.6, thickness=2)
	return new_frame
