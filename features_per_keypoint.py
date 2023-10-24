'''
Creates a dictionary with each keypoint as a key, and the features associated with that keypoint as the values. This can be found under associations{}. Each keypoint key is a lowercase and underscored name. 

associations.keys()
dict_keys(['nose', 'left_ear', 'right_ear', 'base_neck', 'left_front_paw', 'right_front_paw', 'center_spine', 'left_rear_paw', 'right_rear_paw', 'base_tail', 'mid_tail', 'tip_tail', 'segmentation'])
'''


import numpy as np
import pandas as pd
import re

df = pd.read_csv('first_20_2001_features.csv',header=0)
features = list(df)

keypoints = ['NOSE', 'LEFT_EAR', 'RIGHT_EAR', 'BASE_NECK', 'LEFT_FRONT_PAW', 'RIGHT_FRONT_PAW', 'CENTER_SPINE', 'LEFT_REAR_PAW', 'RIGHT_REAR_PAW', 'BASE_TAIL', 'MID_TAIL', 'TIP_TAIL', 'SEGMENTATION']
feature_dict = {}
for keypoint in keypoints:
    feature_dict[keypoint] = [feature for feature in features if keypoint in feature]


lower_keypoints = ['nose', 'left ear', 'right ear', 'base neck', 'left front paw', 'right front paw', 'center spine', 'left rear paw', 'right rear paw', 'base tail', 'mid tail', 'tip tail', 'segmentation']
feature_dict_lower = {}
for keypoint in lower_keypoints:
    feature_dict_lower[keypoint] = [feature for feature in features if keypoint in feature]


feature_dict.update(feature_dict_lower)
for key, value in feature_dict_lower.items():
    if key in feature_dict:
        feature_dict[key] += value
    else:
        feature_dict[key] = value


contains_nose = feature_dict['NOSE']
contains_left_ear = feature_dict['LEFT_EAR']
associations = {
    'nose': [feature_dict['NOSE'], feature_dict['nose']],
    'left_ear': [feature_dict['LEFT_EAR'],feature_dict['left ear']],
    'right_ear': [feature_dict['RIGHT_EAR'],feature_dict['right ear']],
    'base_neck': [feature_dict['BASE_NECK'],feature_dict['base neck']],
    'left_front_paw': [feature_dict['LEFT_FRONT_PAW'],feature_dict['left front paw']],
    'right_front_paw': [feature_dict['RIGHT_FRONT_PAW'],feature_dict['right front paw']],
    'center_spine': [feature_dict['CENTER_SPINE'],feature_dict['center spine']],
    'left_rear_paw': [feature_dict['LEFT_REAR_PAW'],feature_dict['left rear paw']],
    'right_rear_paw': [feature_dict['RIGHT_REAR_PAW'],feature_dict['right rear paw']],
    'base_tail': [feature_dict['BASE_TAIL'],feature_dict['base tail']],
    'mid_tail': [feature_dict['MID_TAIL'],feature_dict['mid tail']],
    'tip_tail': [feature_dict['TIP_TAIL'],feature_dict['tip tail']],
    'segmentation': feature_dict['SEGMENTATION']
}


association_values = []
for value in associations.values():
    if isinstance(value, list):
        association_values.extend(value)
    else:
        association_values.append(value)


def flatten(lst):
    for item in lst:
        if isinstance(item, list):
            yield from flatten(item)
        else:
            yield item


association_values = list(flatten(associations.values()))
non_matching_features = [feature for feature in features if feature not in association_values]

