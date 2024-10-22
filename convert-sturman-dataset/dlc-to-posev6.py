# Script to convert DLC csv files to posev6 h5 files
# NOTE: This is a hardcoded script that is specific to the Sturman DLC output format and their corresponding keypoint set and order. This script will not work for other DLC outputs.

# run this script using the following container for the adjust_pose_version() function: 
# /projects/kumar-lab/multimouse-pipeline/deployment-runtime-RHEL9_2024-08-20.sif
import h5py
import pandas as pd
import numpy as np
import argparse
import os,sys
from utils.writers import adjust_pose_version, write_static_object_data, write_pixel_per_cm_attr
from utils.static_objects import get_px_per_cm


def load_sturman_data(file):
    '''
    Load in Sturman dataset and return the points, likelihoods, and corner points.

    Args: file (str): Path to the Sturman DLC csv file

    Returns: points (np.ndarray): Array of shape (n_frames, n_points, 2) containing x, y coordinates for each point
            likelihood_reordered (np.ndarray): Array of shape (n_frames, n_points) containing likelihood values for each point
            points_corners (np.ndarray): Array of shape (n_frames, 4, 2) containing x, y coordinates for each corner point
    '''
    csv_file = file
    csv_data = pd.read_csv(csv_file)
    # Extract x, y, and likelihood values
    x_values = csv_data.iloc[2:, 1::3].values  # every third column starting from index 1 is x
    y_values = csv_data.iloc[2:, 2::3].values  # every third column starting from index 2 is y
    likelihoods = csv_data.iloc[2:, 3::3].values  # every third column starting from index 3 is likelihood (also known as confidence for the keypoint prediction)
    x_values_rounded = np.round(x_values.astype(float)).astype(np.uint16)
    y_values_rounded = np.round(y_values.astype(float)).astype(np.uint16)
    likelihoods_rounded = np.round(likelihoods.astype(float), decimals=6).astype(np.float32)
    indices_to_keep_kpt = [5, 8, 9, 7, 11, 12, 10, 13, 14, 15, 16, 17]
    x_values_reordered = x_values_rounded[:, indices_to_keep_kpt]
    y_values_reordered = y_values_rounded[:, indices_to_keep_kpt]
    likelihood_reordered = likelihoods_rounded[:, indices_to_keep_kpt]
    # Combine x, y into (x, y) pairs for points
    points_xy = np.stack((x_values_reordered, y_values_reordered), axis=-1)
    points = np.flip(points_xy, axis=-1)
    indices_to_keep_corners = [0, 1, 2, 3]
    x_values_corners = x_values_rounded[:, indices_to_keep_corners]
    y_values_corners = y_values_rounded[:, indices_to_keep_corners]
    likelihoods_corners = likelihoods_rounded[:, indices_to_keep_corners]
    points_corners = np.stack((x_values_corners, y_values_corners), axis=-1)
    return points, likelihood_reordered, points_corners


def data_writers_upgrade(version, pose_file, points_corners):
    '''
    Upgrade the pose file to the specified version and write the static object data and pixel per cm attribute.
    
    Args: version (int): Version to upgrade the pose file to
            pose_file (str): Path to the pose file
            points_corners (np.ndarray): Array of shape (n_frames, 4, 2) containing x, y coordinates for each corner point

    Returns: None
    '''
    adjust_pose_version(pose_file, version)
    print('upgraded', pose_file, 'to version', version)
    # predictions exist for every frame, so we can use the median of the corner points as the static object
    points_corners_median = np.nanmedian(points_corners, axis=0).astype(np.uint16)
    write_static_object_data(pose_file, points_corners_median, static_object='corners')
    print('wrote static object data for', pose_file)
    # write px_per_cm into the pose files for downstream feature calculations 
    # arena size is (45 × 45 × 40 cm [L × W × H]) according to Sturman et al
    px_per_cm = get_px_per_cm(points_corners_median, arena_size_cm = 45)
    write_pixel_per_cm_attr(pose_file, px_per_cm, source='calculated from 45cm and arena corner pixels in sturman et al OFT setup')
    print('wrote px_per_cm attribute for', pose_file)


# making csvs into v2 h5 files
input_folder = '/projects/kumar-lab/choij/cvpr_2024/sturman-OFT-DLC'
all_files = [input_folder + '/' + x for x in os.listdir(input_folder) if os.path.splitext(x)[1] == '.csv']
output_folder = '/projects/kumar-lab/choij/cvpr_2024/sturman-h5/'

for file in all_files:
    points, likelihood_reordered, points_corners = load_sturman_data(file)
    base_filename = os.path.splitext(os.path.basename(file))[0]
    # write to h5 the v2 file (TO BE CONVERTED TO V6 IN NEXT STEP)
    pose_file = output_folder + str(base_filename) + '_pose_est_v6.h5'
    with h5py.File(pose_file, 'a') as h5_file:
        h5_file.create_dataset('poseest/points', data=points)
        h5_file.create_dataset('poseest/confidence', data=likelihood_reordered)
        h5_file.close()
    # upgrading v2 to v6
    # this does not change the file name
    version = 6
    data_writers_upgrade(version, pose_file, points_corners)
