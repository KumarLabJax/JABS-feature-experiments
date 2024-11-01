# Script to adjust the Sturman behavior labeling into our JABS json format

import pandas as pd
import numpy as np
import os
import json
import h5py


def load_sturman_data(full_behavior_labels_path):
    '''
    Loads in Sturman dataset and returns cleaned DF grouped by video_name.

    Returns: grouped_data (pd.DataFrameGroupBy): Grouped data by 'DLCFile'
    '''
    df = pd.read_csv(full_behavior_labels_path, sep=';')
    # Clean up any rows with NaN values in the 'from' and 'to' columns
    df_cleaned = df.dropna(subset=['from', 'to'])
    
    # Group data by 'DLCFile' so each group corresponds to a unique file
    grouped_data = df_cleaned.groupby('DLCFile')
    
    return grouped_data


def time_to_frames(time_in_seconds):
    '''
    Convert time in seconds to frames (25 fps). Sturman dataset is imaged in 25 fps. Behavior labels are in seconds.

    Args: time_in_seconds (float): Time in seconds

    Returns: int: Time in frames
    '''
    time_in_frames = int(np.round(time_in_seconds * 25, 0)) # to make sure rounding works properly
    return time_in_frames


def get_total_frames(h5_file):
    '''
    Gets the total number of frames that are present in the pose file for the corresponding behavior annotations.

    Args: h5_file (str): Path to the pose file

    Returns: int: Total number of frames in the pose file
    '''
    with h5py.File(h5_file, 'r') as h5:
        num_frames = h5['poseest/points'].shape[0]
    return num_frames



def write_json(dlc_file, group, num_frames, output_dir):
    '''
    Writes the JABS json files for each video file in the grouped data.

    Args:
    - dlc_file (str): DLC file name (used to generate output JSON name)
    - group (pd.DataFrame): DataFrame containing behavior annotations for this video
    - num_frames (int): Total number of frames in the pose file
    - output_dir (str): Directory for output annotation json files
    '''
    # video file name to put into the json
    video_file = os.path.splitext(dlc_file)[0] + '.mp4'
    # behavior dictionaries for supported and unsupported rearing
    behavior_data = {"Supported": [], "Unsupported": []}
    # Filter out all other behavior labels (they include grooming and unnamed behaviors)
    filtered_group = group[group['type'].isin(['Supported', 'Unsupported'])]
    # Start off with the previous frame being 0 to get the first false bout
    previous_end_frame_supported = 0
    previous_end_frame_unsupported = 0
    # Process each of the behavior labels
    for _, row in filtered_group.iterrows():
        behavior = row['type']
        start_frame = time_to_frames(row['from'])
        end_frame = time_to_frames(row['to'])
        # Update the previous end frame to fill in false bouts since only true bouts are labeled
        if behavior == "Supported":
            previous_end_frame = previous_end_frame_supported
        else:
            previous_end_frame = previous_end_frame_unsupported
        # Add in a bout at the beginning of the video for false if the first true bout does not start at 0
        if previous_end_frame == 0 and start_frame > 0:
            false_entry = {
                "start": 0,
                "end": start_frame,
                "present": False
            }
            behavior_data[behavior].append(false_entry)
        # Add the false bout if there is a gap between the previous bout and the next
        elif previous_end_frame < start_frame:
            false_entry = {
                "start": previous_end_frame,
                "end": start_frame,
                "present": False
            }
            behavior_data[behavior].append(false_entry)
        # Adding in the true labeled bout
        true_entry = {
            "start": start_frame,
            "end": end_frame,
            "present": True
        }
        behavior_data[behavior].append(true_entry)
        # Updating previous end frame
        if behavior == "Supported":
            previous_end_frame_supported = end_frame
        else:
            previous_end_frame_unsupported = end_frame
    # Final false bout at the end of the video
    if previous_end_frame_supported < num_frames:
        false_entry = {
            "start": previous_end_frame_supported,
            "end": num_frames,
            "present": False
        }
        behavior_data["Supported"].append(false_entry)
    if previous_end_frame_unsupported < num_frames:
        false_entry = {
            "start": previous_end_frame_unsupported,
            "end": num_frames,
            "present": False
        }
        behavior_data["Unsupported"].append(false_entry)
    # JSON file structure
    json_structure = {
        "file": video_file,
        "num_frames": num_frames,
        "labels": {
            "0": behavior_data  # one for each behavior
        }
    }
    # Saving json files to output directory
    output_file = os.path.join(output_dir, f"{os.path.splitext(dlc_file)[0]}.json")
    with open(output_file, 'w') as json_file:
        json.dump(json_structure, json_file, indent=4)
    print('Saved', output_file)



# Path to Sturman full annotated behavior labels
full_behavior_labels_path = '/projects/kumar-lab/choij/cvpr_2024/AllLabDataOFT_final.csv'
grouped_data = load_sturman_data(full_behavior_labels_path)
# directory for output annotation json files
output_dir = '/projects/kumar-lab/choij/cvpr_2024/behavior-json'
os.makedirs(output_dir, exist_ok=True)
# processing each video file at a time
for dlc_file, group in grouped_data:
    # Use function for getting total number of frames in pose file
    h5_file_path = os.path.join('/projects/kumar-lab/choij/cvpr_2024/sturman-h5/', f"{os.path.splitext(dlc_file)[0]}_pose_est_v6.h5")
    num_frames = get_total_frames(h5_file_path)
    # Call write_json function to create the output json file
    write_json(dlc_file, group, num_frames, output_dir)