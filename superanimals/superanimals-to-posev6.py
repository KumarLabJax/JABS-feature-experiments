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

def map_keypoints_to_df(keypoints):
    """
    Map the keypoints array to a DataFrame format with frame, keypoint, pos_x, pos_y, and probability.
    Args:
        keypoints (np.ndarray): Numpy array containing keypoints data.
    Returns:
        pd.DataFrame: DataFrame with columns ['frame', 'keypoint', 'pos_x', 'pos_y', 'probability'].
    """
    num_frames = keypoints.shape[0]  # Number of frames
    num_keypoints = 27  # Assuming 27 keypoints in the dataset
    keypoint_columns = ['pos_x', 'pos_y', 'probability']
    # List to hold data
    data = []
    # Iterate over frames
    for frame_idx in range(num_frames):
        # For each keypoint in the frame
        for kp_idx in range(num_keypoints):
            keypoint_name = f'keypoint_{kp_idx}'
            # Extract x, y, and likelihood for the current keypoint
            x = keypoints[frame_idx, kp_idx * 3]  # x-coordinate
            y = keypoints[frame_idx, kp_idx * 3 + 1]  # y-coordinate
            likelihood = keypoints[frame_idx, kp_idx * 3 + 2]  # likelihood
            # Add the keypoint data to the list
            data.append([frame_idx, keypoint_name, x, y, likelihood])
    # Create DataFrame
    df = pd.DataFrame(data, columns=['frame', 'keypoint', 'pos_x', 'pos_y', 'probability'])
    return df


def filter_keypoints_ofa(df, keypoints_of_interest):
    """
    Filter the DataFrame to include only keypoints that are present in the list of keypoints of interest.
    Args:
        df (pd.DataFrame): DataFrame containing keypoint data with columns 'keypoint', 'pos_x', and 'pos_y'.
        keypoints_of_interest (list or set): List or set of keypoints to keep.
    Returns:
        pd.DataFrame: Filtered DataFrame containing only the specified keypoints.
    """
    filtered_df = df[df['keypoint'].isin(keypoints_of_interest)]
    filtered_df_sorted = filtered_df.sort_values(by=['frame', 'keypoint', 'probability'], ascending=[True, True, False])
    final_filtered_df_sorted = filtered_df_sorted.drop_duplicates(subset=['frame', 'keypoint'], keep='first')
    return final_filtered_df_sorted


def rename_ofa_predictions(df, keypoint_rename_mapping):
    """
    Rename keypoints in the DataFrame according to the specified mapping.
    Args:
        df (pd.DataFrame): DataFrame containing keypoint data with columns 'keypoint', 'pos_x', and 'pos_y'.
    Returns:
        pd.DataFrame: DataFrame with keypoints renamed according to the mapping.
    """
    # Ensure 'keypoint' column is in the DataFrame
    if 'keypoint' not in df.columns:
        raise ValueError("The DataFrame must contain a 'keypoint' column.")
    # Rename the keypoints according to the mapping
    df_final = df.copy()
    df_final['keypoint'] = df['keypoint'].map(keypoint_rename_mapping).fillna(df['keypoint'])
    # Extract the numerical part of the keypoint and create a new column for sorting
    df_final['keypoint_numeric'] = df_final['keypoint'].str.extract(r'(\d+)', expand=False).astype(int)
    # Sort by 'frame' and numerical order of 'keypoint_numeric'
    df_final = df_final.sort_values(by=['frame', 'keypoint_numeric'])
    # Optionally, drop the helper 'keypoint_numeric' column
    df_final = df_final.drop(columns=['keypoint_numeric'])
    return df_final


def extract_and_combine_keypoints(df):
    """
    Extract and reorder the x, y, and likelihood values for keypoints, 
    and combine x, y into (x, y) pairs.

    Args:
        df (pd.DataFrame): DataFrame containing keypoint data with 'pos_x', 'pos_y', 'likelihood', and 'keypoint'.
        indices_to_keep_kpt (list): Indices of keypoints to keep.

    Returns:
        points (np.ndarray): Array of shape (n_frames, n_keypoints, 2) with (x, y) pairs for keypoints.
        likelihood_reordered (np.ndarray): Array of likelihoods reordered based on keypoints of interest.
    """
    # Extract x, y, and likelihood values from the DataFrame
    x_values = df.pivot(index='frame', columns='keypoint', values='pos_x').values
    y_values = df.pivot(index='frame', columns='keypoint', values='pos_y').values
    likelihoods = df.pivot(index='frame', columns='keypoint', values='probability').values
    # Round the value
    x_values_rounded = np.round(x_values.astype(float)).astype(np.uint16)
    y_values_rounded = np.round(y_values.astype(float)).astype(np.uint16)
    likelihoods_rounded = np.round(likelihoods.astype(float), decimals=6).astype(np.float32)
    # Combine x and y into (x, y) pairs for keypoints
    points_xy = np.stack((x_values_rounded, y_values_rounded), axis=-1)
    points = np.flip(points_xy, axis=-1)
    points = np.roll(points, 1, axis=-2)
    return points, likelihoods_rounded


def create_directory_if_not_exists(directory):
    """Creates a directory if it does not exist."""
    if not os.path.exists(directory):
        os.makedirs(directory)

# Keypoints of interest to filter first
KEYPOINTS_OF_INTEREST = ['keypoint_0','keypoint_1', 'keypoint_2', 'keypoint_7', 'keypoint_19', 'keypoint_22', 'keypoint_8', 'keypoint_21', 'keypoint_24', 'keypoint_13', 'keypoint_16', 'keypoint_18']

# Define the keypoint renaming mapping
# superanimals keypoint order : our keypoint order
KEYPOINT_RENAME_MAPPING = {
    'keypoint_0': 'keypoint_0',     # nose              : nose
    'keypoint_1': 'keypoint_1',     # left ear          : left ear
    'keypoint_2': 'keypoint_2',     # right ear         : right ear
    'keypoint_7': 'keypoint_3',     # neck              : base neck
    'keypoint_19': 'keypoint_4',    # left shoulder     : left front paw
    'keypoint_22': 'keypoint_5',    # right shoulder    : right front paw
    'keypoint_8': 'keypoint_6',     # mid back          : center spine
    'keypoint_21': 'keypoint_7',    # left hip          : left rear paw
    'keypoint_24': 'keypoint_8',    # right hip         : right rear paw
    'keypoint_13': 'keypoint_9',    # tail base         : base tail
    'keypoint_16': 'keypoint_10',   # tail3             : mid tail
    'keypoint_18': 'keypoint_11'    # tail5             : tip tail
}


def main(argv):
    parser = argparse.ArgumentParser(description='Convert SuperAnimals output h5 files to posev6 h5 files')
    parser.add_argument('--file_path', help='Path to the output h5 file', required=True)
    args = parser.parse_args()
    # all_files = [args.input_file + '/' + x for x in os.listdir(args.input_file) if os.path.splitext(x)[1] == '.h5']
    input_file_dir = os.path.dirname(args.file_path)
    output_folder = os.path.join(input_file_dir, 'posev6/')
    create_directory_if_not_exists(output_folder)
    # for file in all_files:
    video_file = args.file_path
    base_filename = os.path.splitext(os.path.basename(video_file))[0]
    h5_file_name = base_filename + '_pose_est_v6.h5'
    h5_file_path = os.path.join(output_folder, h5_file_name)
    file = os.path.join(input_file_dir, base_filename + 'DLC_snapshot-200000.h5')
    test_pose_file = h5py.File(file, 'r')
    keypoints = test_pose_file['df_with_missing']['block0_values'] # the actual keypoint values are in ['block0_values']. This isn't really documented anywhere online, I just looked through each of the keys to find the one that contained the keypoint values
    df = map_keypoints_to_df(keypoints)
    filtered_df = filter_keypoints_ofa(df, KEYPOINTS_OF_INTEREST)
    final_df = rename_ofa_predictions(filtered_df, KEYPOINT_RENAME_MAPPING)
    version = 6
    points, likelihood_reordered = extract_and_combine_keypoints(final_df)
    base_filename = os.path.splitext(os.path.basename(file))[0]
    base_filename = re.sub("DLC_snapshot-200000", "", base_filename)
    # write to h5 the v2 file (TO BE CONVERTED TO V6 IN NEXT STEP)
    pose_file = output_folder + str(base_filename) + '_pose_est_v6.h5'
    with h5py.File(pose_file, 'a') as h5_file:
        h5_file.create_dataset('poseest/points', data=points)
        h5_file.create_dataset('poseest/confidence', data=likelihood_reordered)
        h5_file.close()
    # upgrading v2 to v6
    # this does not change the file name
    version = 6
    adjust_pose_version(pose_file, version)


if __name__  == '__main__':
	main(sys.argv[1:])
