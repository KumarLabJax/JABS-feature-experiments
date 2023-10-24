"""Creates a dictionary with each keypoint as a key, and the features associated with that keypoint as the values.""" 

import pandas as pd
import re
from itertools import chain

df = pd.read_csv('first_20_2001_features.csv', header=0)
features = list(df)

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

window_regex = r'(min|max|std_dev|mean|median) '
seg_regex = r'(hu[0-9]|[mn]u?[0-9]{2}|ellipse|perimeter|elongation|rectangularity|convexity|solidity|euler|hole_area|centroid_speed)'

'''
keypoint_features.keys()
dict_keys(['nose', 'left_ear', 'right_ear', 'base_neck', 'left_front_paw', 'right_front_paw', 'center_spine', 'left_rear_paw', 'right_rear_paw', 'base_tail', 'mid_tail', 'tip_tail', 'segmentation'])
'''

base_features = [x for x in features if not re.search(window_regex, x)]
segmentation_features = [x for x in features if re.search(seg_regex, x)]
keypoint_features = {key: [x for x in features if re.search(val, x.lower())] for key, val in keypoint_regex.items()}
all_keypoint_features = list(set(chain.from_iterable(keypoint_features.values())))
