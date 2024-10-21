# Script to convert DLC csv files to posev6 h5 files
# NOTE: This is a hardcoded script that is specific to the Sturman DLC output format and their corresponding keypoint set and order. This script will not work for other DLC outputs.

# run this script using the following container for the adjust_pose_version() function: 
# /projects/kumar-lab/multimouse-pipeline/deployment-runtime-RHEL9_2024-08-20.sif
import h5py
import pandas as pd
import numpy as np
import argparse
import os,sys
from utils.writers import *

# making csvs into v2 h5 files
input_folder = '/projects/kumar-lab/choij/cvpr_2024/sturman-OFT-DLC'
all_files = [input_folder + '/' + x for x in os.listdir(input_folder) if os.path.splitext(x)[1] == '.csv']
output_folder = '/projects/kumar-lab/choij/cvpr_2024/sturman-h5/'

for file in all_files:
    csv_file = file
    csv_data = pd.read_csv(csv_file)
    # Extract x, y, and likelihood values
    x_values = csv_data.iloc[2:, 1::3].values  # every third column starting from index 1 is x
    y_values = csv_data.iloc[2:, 2::3].values  # every third column starting from index 2 is y
    likelihoods = csv_data.iloc[2:, 3::3].values  # every third column starting from index 3 is likelihood
    x_values_rounded = np.round(x_values.astype(float)).astype(np.uint16)
    y_values_rounded = np.round(y_values.astype(float)).astype(np.uint16)
    likelihoods_rounded = np.round(likelihoods.astype(float), decimals=6).astype(np.float32)
    indices_to_keep = [5, 8, 9, 7, 11, 12, 10, 13, 14, 15, 16, 17]
    x_values_reordered = x_values_rounded[:, indices_to_keep]
    y_values_reordered = y_values_rounded[:, indices_to_keep]
    likelihood_reordered = likelihoods_rounded[:, indices_to_keep]
    # Combine x, y into (x, y) pairs for points
    points = np.stack((x_values_reordered, y_values_reordered), axis=-1)
    base_filename = os.path.splitext(os.path.basename(file))[0]
    # write to h5 the v2 file
    with h5py.File(output_folder + str(base_filename) + '_pose_est_v2.h5', 'a') as h5_file:
        h5_file.create_dataset('poseest/points', data=points)
        h5_file.create_dataset('poseest/confidence', data=likelihood_reordered)

# upgrading v2 to v6
# this does not change the file name.
version = 6
v2_files = [output_folder + x for x in os.listdir(output_folder) if os.path.splitext(x)[1] == '.h5']

for v2 in v2_files:
    adjust_pose_version(v2, version)
    print(f'Upgraded {v2} to version {version}')


