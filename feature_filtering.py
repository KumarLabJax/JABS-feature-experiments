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
seg_regex = r'(hu[0-9]|[mn]u?[0-9]{2}|ellipse|perimeter|elongation|rectangularity|convexity|solidity|euler|hole_area|centroid_speed)'
all_keypoint_regex = '|'.join(list(keypoint_regex.values()))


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



def filter_feature_df(features: pd.DataFrame, subset: str, keep: bool = True) -> pd.DataFrame:
    """Filters a feature dataframe to only contain a subset of features.
    Args:
        features: input feature dataframe with the column names as keys
        subset: string of a subset to filter the feature table by
        keep: flag to keep the subset (true) or discard it (false)
        keypoint_subset_list: optional list of keypoints to further subset the keypoint features
    Returns:
        dataframe with only the requested columns
    """
    if subset == 'keypoints':
        regex = all_keypoint_regex
    elif subset == 'nose_butt':
        keep = not keep
        regex = nose_butt
    elif subset == 'no_ears':
        keep = not keep
        regex = no_ears
    elif subset == 'no_tail':
        keep = not keep
        regex = no_tail
    elif subset == 'no_paws':
        keep = not keep
        regex = no_paws
    elif subset == 'paws_and_nose':
        keep = not keep
        regex = paws_and_nose
    elif subset == 'mars_no_front_paws_no_center_spine':
        keep = not keep
        regex = mars_no_front_paws_no_center_spine
    elif subset == 'sun_wang_paper_mars_no_tail':
        keep = not keep
        regex = sun_wang_paper_mars_no_tail
    elif subset == 'moseq_no_paws_no_tail':
        keep = not keep
        regex = moseq_no_paws_no_tail
    elif subset == 'no_nose_no_tail':
        keep = not keep
        regex = no_nose_no_tail
    elif subset == 'segmentation':
        regex = seg_regex
    elif subset == 'base':
        # Note that window starts at the beginning and contains a space
        regex = '^(?!' + window_regex + ')[a-z]'
    elif subset in keypoint_regex.keys():
        regex = keypoint_regex[subset]
    else:
        raise ValueError(f'{subset} is not a valid filter key.')
    if keep:
        select_columns = [x for x in list(features.columns) if re.search(regex, x.lower())]
    else:
        select_columns = [x for x in list(features.columns) if not re.search(regex, x.lower())]
    return features[select_columns]
