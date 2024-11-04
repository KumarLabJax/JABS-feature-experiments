# Script to convert SuperAnimals output h5 files to posev6 h5 files

# run this script using the following container (originally from the runtime repository, but this one is a specialized container that adds pytables) for the adjust_pose_version() function: 
# /projects/kumar-lab/choij/cvpr_2024/superanimals/deployment-runtime-RHEL9-pytables_2024-10-25.sif
import h5py
import pandas as pd
import numpy as np
import argparse
import os,sys
import re
from utils.writers import adjust_pose_version



def create_directory_if_not_exists(directory):
    """Creates a directory if it does not exist."""
    if not os.path.exists(directory):
        os.makedirs(directory)


# Define the keypoint order to match our posev6 format order
# this also chooses which keypoints to keep since superanimals has 27 output keypoints
KEYPOINT_ORDER = [
    'nose', 'left_ear', 'right_ear', 'neck', 'left_shoulder', 'right_shoulder', 'mid_back', 'left_hip', 'right_hip', 'tail_base', 'tail3', 'tail_end'
]


def main(argv):
    parser = argparse.ArgumentParser(description='Convert SuperAnimals output h5 files to posev6 h5 files')
    parser.add_argument('--file_path', help='Path to the output h5 file', required=True)
    args = parser.parse_args()
    # Set up input and output paths
    input_file_dir = os.path.dirname(args.file_path)
    output_folder = os.path.join(input_file_dir, 'posev6')
    create_directory_if_not_exists(output_folder)
    # Parse input file name for processing
    base_filename = os.path.splitext(os.path.basename(args.file_path))[0]
    # Load data using pandas
    file = os.path.join(input_file_dir, base_filename + 'DLC_snapshot-200000.h5')
    test_h5 = pd.read_hdf(file)
    # Extract x, y coordinates in the specified keypoint order
    points = []
    likelihoods = []
    for keypoint in KEYPOINT_ORDER:
        if keypoint in test_h5['DLC_snapshot-200000']:
            kp_data = test_h5['DLC_snapshot-200000'][keypoint][['x', 'y', 'likelihood']].values
            points.append(kp_data[:, :2])         # x, y coordinates
            likelihoods.append(kp_data[:, 2:3])   # likelihood
    # Stack points and likelihoods for output
    points = np.hstack(points).reshape([-1, len(KEYPOINT_ORDER), 2]) # reshape is necessary since the hstack flattens the array
    points = np.flip(points, axis=-1) # flipping since JABS posev6 needs (y,x) order..
    likelihoods = np.hstack(likelihoods)
    # Clean up filename (removing DLC_snapshot-200000 string) to keep consistent with posev6 naming
    base_filename = re.sub("DLC_snapshot-200000", "", base_filename)
    pose_file = os.path.join(output_folder, f"{base_filename}_pose_est_v6.h5")
    # Write data to new H5 file in posev2 format
    with h5py.File(pose_file, 'a') as h5_file:
        h5_file.create_dataset('poseest/points', data=points)
        h5_file.create_dataset('poseest/confidence', data=likelihoods)
        # Add in attributes for tracking of where these pose files came from
        h5_file['poseest/points'].attrs['config'] = 'superanimal_topviewmouse'
        h5_file['poseest/points'].attrs['model'] = 'DLC_snapshot-200000'
    # This will upgrade the pose file to v2-->v6
    adjust_pose_version(pose_file, version=6)



if __name__  == '__main__':
	main(sys.argv[1:])
