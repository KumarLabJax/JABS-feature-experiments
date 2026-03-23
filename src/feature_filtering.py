"""Creates a dictionary with each keypoint as a key, and the features associated with that keypoint as the values.""" 

import re
from typing import List, Union

keypoint_regex = {
    'nose': r'nose|centroid_velocity|corner_distances|angular_velocity|corner_bearings',
    'left_ear': r'left[ _]ear|centroid_velocity|corner_distances|angular_velocity',
    'right_ear': r'right[ _]ear|centroid_velocity|corner_distances|angular_velocity',
    'base_neck': r'base[ _]neck|corner_bearings',
    'left_front_paw': r'left[ _]front[ _]paw|centroid_velocity|corner_distances|angular_velocity',
    'right_front_paw': r'right[ _]front[ _]paw|centroid_velocity|corner_distances|angular_velocity',
    'center_spine': r'center[ _]spine',
    'left_rear_paw': r'left[ _]rear[ _]paw|centroid_velocity|corner_distances|angular_velocity',
    'right_rear_paw': r'right[ _]rear[ _]paw|centroid_velocity|corner_distances|angular_velocity',
    'base_tail': r'base[ _]tail|centroid_velocity|corner_distances|angular_velocity',
    'mid_tail': r'mid[ _]tail',
    'tip_tail': r'tip[ _]tail',
}

corner_regex = r'corner_(distances|bearings)'

all_keypoint_subsets = {
    'nose_butt': ['nose', 'base_tail'],
    'no_ears': ['nose', 'base_neck', 'left_front_paw', 'right_front_paw', 'center_spine', 'left_rear_paw', 'right_rear_paw', 'base_tail', 'mid_tail', 'tip_tail'],
    'no_tail': ['nose', 'left_ear', 'right_ear', 'base_neck', 'left_front_paw', 'right_front_paw', 'center_spine', 'left_rear_paw', 'right_rear_paw', 'base_tail'],
    'no_paws': ['nose', 'left_ear', 'right_ear', 'base_neck', 'center_spine', 'base_tail', 'mid_tail', 'tip_tail'],
    'paws_and_nose': ['nose', 'left_front_paw', 'right_front_paw', 'center_spine', 'left_rear_paw', 'right_rear_paw'],
    # https://elifesciences.org/articles/63720 Figure 2
    'mars_no_front_paws_no_center_spine': ['nose', 'left_ear', 'right_ear', 'base_neck', 'left_rear_paw', 'right_rear_paw', 'base_tail', 'mid_tail', 'tip_tail'],
    # https://www.mdpi.com/2073-8994/14/5/875 Figure 2 Same as MARS subset except removes tail
    'sun_wang_paper_mars_no_tail': ['nose', 'left_ear', 'right_ear', 'base_neck', 'base_tail'],
    # https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10055085/ Figure 1, panel A
    'moseq_no_paws_no_tail': ['nose', 'left_ear', 'right_ear', 'base_neck', 'center_spine', 'base_tail'],
    'no_nose_no_tail': ['left_ear', 'right_ear', 'base_neck', 'left_front_paw', 'right_front_paw', 'center_spine', 'left_rear_paw', 'right_rear_paw', 'base_tail'],
}

jabs_window_regex = r'( min| max| std_dev| mean| median| kurtosis)'
fft_window_regex = r'( fft| psd)'
jabs_and_fft_window_regex = r'( min| max| std_dev| mean| median| kurtosis| fft| psd)'
jaaba_window_regex = r'( jaaba)'
# Note that window feature modifiers start at the beginning
# and contains a space
base_regex = r'/per_frame/'

seg_regex = r'(hu[0-9]|[mn]u?[0-9]{2}|ellipse|perimeter|elongation|rectangularity|convexity|solidity|euler|hole_area|centroid_speed)'
all_keypoint_regex = '|'.join(list(keypoint_regex.values()))

# Note that although angular_velocity may suggest circular, it is not.
circular_regex = r'(angle|bearing|centroid_velocity_dir|point_velocity_dirs)'

all_feature_set_keys = ['base', 'keypoints', 'segmentation'] + list(all_keypoint_subsets.keys())


def filter_feature_list(features: List, base_group: str, window_group: Union[str, None] = 'jabs', keep: bool = True, remove_base: bool = False, remove_circular: bool = False) -> List:
    """Filters a feature dataframe to only contain a subset of features.

    Args:
        features: list of features
        base_group: string of base features to keep
        window_group: string of window features to keep (None yields only base features)
        keep: flag to keep the subset (true) or discard it (false)
        remove_base: flag to remove the base features
        remove_circular: flag to remove features that are circular. Useful for feature calculation to just drop circular features

    Returns:
        list of feature subset based on the desired criteria
    """
    selected_features = []
    # Add in base features to the list
    if not remove_base:
        selected_features = selected_features + filter_features(features, base_regex)

    # Add in window features to the list
    if window_group is None or window_group == 'base' or base_group == 'base':
        pass
    elif window_group == 'jabs':
        selected_features = selected_features + filter_features(features, jabs_window_regex)
    elif window_group == 'fft':
        selected_features = selected_features + filter_features(features, fft_window_regex)
    elif window_group == 'jabs_and_fft':
        selected_features = selected_features + filter_features(features, jabs_and_fft_window_regex)
    elif window_group == 'jaaba':
        selected_features = selected_features + filter_features(features, jaaba_window_regex)
    elif window_group == 'all':
        selected_features = selected_features + filter_features(features, '/window/')
    else:
        raise ValueError(f'{window_group} is not a valid group key.')

    # Select base groups from currently selected features
    if base_group == 'base' or base_group == 'all':
        pass
    elif base_group == 'keypoints':
        selected_features = filter_features(selected_features, all_keypoint_regex)
    elif base_group == 'segmentation':
        selected_features = filter_features(selected_features, seg_regex)
    elif base_group in keypoint_regex.keys():
        selected_features = filter_features(selected_features, keypoint_regex[base_group])
    elif base_group in all_keypoint_subsets.keys():
        # Build a regex matching features that belong to keypoints NOT in this subset,
        # plus all segmentation features (subsets are keypoint-only comparisons).
        # Then: keep all keypoint features first, then remove those outside the subset.
        subset_regex = '|'.join([seg_regex] + [regex for key,regex in keypoint_regex.items() if key not in all_keypoint_subsets[base_group]])
        selected_features = filter_features(selected_features, all_keypoint_regex)  # keep all keypoint features
        selected_features = filter_features(selected_features, subset_regex, False)  # remove features not in this subset
    else:
        raise ValueError(f'{base_group} is not a valid filter key.')

    if remove_circular:
        selected_features = [x for x in selected_features if not re.search(circular_regex, x)]

    # Invert selection if requested
    if not keep:
        selected_features = [x for x in features if x not in selected_features]

    # Sort them to always have the same order
    selected_features = sorted(selected_features)
    return selected_features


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
