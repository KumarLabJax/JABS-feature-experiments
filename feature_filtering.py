"""Creates a dictionary with each keypoint as a key, and the features associated with that keypoint as the values.""" 

import pandas as pd
import re

keypoint_regex = {
    'nose': r'nose|centroid_velocity',
    'left_ear': r'left[ _]ear|centroid_velocity',
    'right_ear': r'right[ _]ear|centroid_velocity',
    'base_neck': r'base[ _]neck',
    'left_front_paw': r'left[ _]front[ _]paw|centroid_velocity',
    'right_front_paw': r'right[ _]front[ _]paw|centroid_velocity',
    'center_spine': r'center[ _]spine',
    'left_rear_paw': r'left[ _]rear[ _]paw|centroid_velocity',
    'right_rear_paw': r'right[ _]rear[ _]paw|centroid_velocity',
    'base_tail': r'base[ _]tail|centroid_velocity',
    'mid_tail': r'mid[ _]tail',
    'tip_tail': r'tip[ _]tail',
}

window_regex = r'(min|max|std_dev|mean|median)'
fft_regex = r'(fft)'
seg_regex = r'(hu[0-9]|[mn]u?[0-9]{2}|ellipse|perimeter|elongation|rectangularity|convexity|solidity|euler|hole_area|centroid_speed)'
all_keypoint_regex = '|'.join(list(keypoint_regex.values()))


def filter_feature_df(features: pd.DataFrame, subset: str, keep: bool = True) -> pd.DataFrame:
    """Filters a feature dataframe to only contain a subset of features.

    Args:
        features: input feature dataframe with the column names as keys
        subset: string of a subset to filter the feature table by
        keep: flag to keep the subset (true) or discard it (false)

    Returns:
        dataframe with only the requested columns
    """
    if subset == 'keypoints':
        regex = all_keypoint_regex
    elif subset == 'segmentation':
        regex = seg_regex
    elif subset == 'base':
        # Note that window starts at the beginning and contains a space
        regex = '^(?!' + '|'.join([window_regex, fft_regex]) + ')[a-z]'
    elif subset in keypoint_regex.keys():
        regex = keypoint_regex[subset]
    else:
        raise ValueError(f'{subset} is not a valid filter key.')

    if keep:
        select_columns = [x for x in list(features.columns) if re.search(regex, x.lower())]
    else:
        select_columns = [x for x in list(features.columns) if not re.search(regex, x.lower())]
    return features[select_columns]
