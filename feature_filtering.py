"""Creates a dictionary with each keypoint as a key, and the features associated with that keypoint as the values.""" 

import pandas as pd
import re
from typing import List, Union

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

all_keypoint_subsets = ['nose_butt', 'no_ears','no_tail','no_paws','paws_and_nose','mars_no_front_paws_no_center_spine','sun_wang_paper_mars_no_tail','moseq_no_paws_no_tail', 'no_nose_no_tail']

jabs_window_regex = r'(min|max|std_dev|mean|median)'
fft_window_regex = r'(fft)'
# Note that window feature modifiers start at the beginning
# and contains a space
base_regex = r'^(?!' + '|'.join([jabs_window_regex, fft_window_regex]) + ')[a-z]'

seg_regex = r'(hu[0-9]|[mn]u?[0-9]{2}|ellipse|perimeter|elongation|rectangularity|convexity|solidity|euler|hole_area|centroid_speed)'
all_keypoint_regex = '|'.join(list(keypoint_regex.values()))

circular_regex = r'(angle|bearing)'

nose_butt_kpts = ['nose','base_tail']
nose_butt = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in nose_butt_kpts])

no_ears_kpts = ['nose','base_neck','left_front_paw','right_front_paw','center_spine','left_rear_paw','right_rear_paw','base_tail','mid_tail','tip_tail']
no_ears = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in no_ears_kpts])

no_tail_kpts = ['nose','left_ear','right_ear','base_neck','left_front_paw','right_front_paw','center_spine','left_rear_paw','right_rear_paw','base_tail']
no_tail = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in no_tail_kpts])

no_paws_kpts = ['nose','left_ear','right_ear','base_neck','center_spine','base_tail','mid_tail','tip_tail']
no_paws = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in no_paws_kpts])

paws_and_nose_kpts = ['nose','left_front_paw','right_front_paw','center_spine','left_rear_paw','right_rear_paw']
paws_and_nose = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in paws_and_nose_kpts])

# https://elifesciences.org/articles/63720 Figure 2
mars_no_front_paws_no_center_spine_kpts = ['nose','left_ear','right_ear','base_neck','left_rear_paw','right_rear_paw','base_tail','mid_tail','tip_tail']
mars_no_front_paws_no_center_spine = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in mars_no_front_paws_no_center_spine_kpts])

# https://www.mdpi.com/2073-8994/14/5/875 Figure 2 Same as MARS subset except removes tail
sun_wang_paper_mars_no_tail_kpts = ['nose','left_ear','right_ear','base_neck','base_tail']
sun_wang_paper_mars_no_tail = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in sun_wang_paper_mars_no_tail_kpts])

# https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10055085/ Figure 1, panel A
moseq_no_paws_no_tail_kpts = ['nose','left_ear','right_ear','base_neck','center_spine','base_tail']
moseq_no_paws_no_tail = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in moseq_no_paws_no_tail_kpts])

no_nose_no_tail_kpts = ['left_ear','right_ear','base_neck','left_front_paw','right_front_paw','center_spine','left_rear_paw','right_rear_paw','base_tail']
no_nose_no_tail = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if not key in no_nose_no_tail_kpts])


def filter_feature_df(features: pd.DataFrame, base_group: str, window_group: Union[str, None] = 'jabs', keep: bool = True, remove_base: bool = False, remove_circular: bool = False) -> pd.DataFrame:
    """Filters a feature dataframe to only contain a subset of features.
    Args:
        features: input feature dataframe with the column names as keys
        base_group: string of base features to keep
        window_group: string of window features to keep (None yields only base features)
        keep: flag to keep the subset (true) or discard it (false)
        remove_base: flag to remove the base features
        remove_circular: flag to remove features that are circular. Useful for feature calculation to just drop circular features

    Returns:
        dataframe with only the requested columns
    """
    found_features = list(features.columns)
    selected_features = []
    # Add in base features to the list
    if not remove_base:
        selected_features = selected_features + filter_features(found_features, base_regex)

    # Add in window features to the list
    if window_group is None or window_group == 'base' or base_group == 'base':
        pass
    elif window_group == 'jabs':
        selected_features = selected_features + filter_features(found_features, '^' + jabs_window_regex)
    elif window_group == 'fft':
        selected_features = selected_features + filter_features(found_features, '^' + fft_window_regex)
    else:
        raise ValueError(f'{window_group} is not a valid group key.')

    # Select base groups from currently selected features
    if base_group == 'base':
        pass
    elif base_group == 'keypoints':
        selected_features = filter_features(selected_features, all_keypoint_regex)
    elif base_group == 'segmentation':
        selected_features = filter_features(selected_features, seg_regex)
    elif base_group in keypoint_regex.keys():
        selected_features = filter_features(selected_features, keypoint_regex[base_group])
    elif base_group == 'nose_butt':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, nose_butt, False)
    elif base_group == 'no_ears':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, no_ears, False)
    elif base_group == 'no_tail':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, no_tail, False)
    elif base_group == 'no_paws':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, no_paws, False)
    elif base_group == 'paws_and_nose':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, paws_and_nose, False)
    elif base_group == 'mars_no_front_paws_no_center_spine':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, mars_no_front_paws_no_center_spine, False)
    elif base_group == 'sun_wang_paper_mars_no_tail':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, sun_wang_paper_mars_no_tail, False)
    elif base_group == 'moseq_no_paws_no_tail':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, moseq_no_paws_no_tail, False)
    elif base_group == 'no_nose_no_tail':
        selected_features = filter_features(selected_features, all_keypoint_regex)
        selected_features = filter_features(selected_features, no_nose_no_tail, False)
    else:
        raise ValueError(f'{base_group} is not a valid filter key.')

    if remove_circular:
        selected_features = [x for x in selected_features if not re.search(circular_regex, x)]

    # Invert selection if requested
    if not keep:
        selected_features = [x for x in found_features if x not in selected_features]

    # Sort them to always have the same order
    selected_features = sorted(selected_features)
    return features[selected_features]


def filter_features(feature_list: List[str], regex: str, keep: str = True) -> List[str]:
    """Filters a list of features by a regex string.

    Args:
        feature_list: a list of strings for features
        regex: the regex to filter by
        keep: bool to keep (true) or remove (false) entries based on regex

    Returns:
        the filtered feature list
    """
    if keep:
        return [x for x in feature_list if re.search(regex, x.lower())]
    else:
        return [x for x in feature_list if not re.search(regex, x.lower())]
